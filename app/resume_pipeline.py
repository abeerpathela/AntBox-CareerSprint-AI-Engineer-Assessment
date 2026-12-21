"""Per-candidate resume profile pipeline: checks, then a cached LLM extract."""
from __future__ import annotations

from typing import Any

import duckdb

from app.config import Settings, get_settings
from app.db import init_db, list_review_queue, list_shortlist_ready, upsert_profile
from app.deterministic import (
    CandidateDirectory,
    load_directory,
    read_resume,
    run_deterministic_checks,
    section_headers,
    span_is_injection,
    verify_span,
    wrap_untrusted,
)
from app.llm import (
    PROMPT_NAME,
    LLMClient,
    cache_key,
    read_cache,
    write_cache,
    _estimate_cost,
    _estimate_tokens,
)
from app.schemas import ExtractedResumeLLM, ResumeProfile, SpannedItem

FIELD_NAMES = ("skills", "projects", "internships", "links", "cgpa")


def _read_prompt_for_key(settings: Settings) -> str:
    path = settings.prompts_dir / PROMPT_NAME
    return path.read_text(encoding="utf-8")


def build_llm_user_content(candidate_id: str, resume_text: str) -> str:
    """Send the id and the wrapped resume only. Registration PII stays local."""
    return f"candidate_id: {candidate_id}\n{wrap_untrusted(resume_text)}"


def _mean(items: list[SpannedItem], empty_confidence: float) -> float:
    if not items:
        return empty_confidence
    return sum(item.confidence for item in items) / len(items)


def _ground_items(items: list[SpannedItem], source_text: str) -> list[SpannedItem]:
    kept: list[SpannedItem] = []
    for item in items:
        if span_is_injection(item.span) or span_is_injection(item.value):
            continue
        if not verify_span(item.span, source_text):
            continue
        if item.value.strip() and item.value not in item.span and not verify_span(item.value, item.span):
            # value must itself be grounded in the cited span
            if item.value not in item.span:
                continue
        kept.append(item)
    return kept


def _field_confidences(
    extracted: ExtractedResumeLLM,
    resume_text: str,
    *,
    cgpa_kept: bool,
) -> dict[str, float]:
    headers = section_headers(resume_text)
    skills_empty = 0.30 if "SKILLS" in headers else 0.25
    projects_empty = 0.35 if "PROJECTS" in headers else 0.30
    if extracted.internships:
        intern_empty = 0.40
    elif headers.intersection({"EXPERIENCE", "INTERNSHIP", "INTERNSHIPS"}):
        intern_empty = 0.45
    else:
        intern_empty = 0.86
    links_empty = 0.50
    cgpa_conf = extracted.cgpa_confidence if cgpa_kept else 0.0
    if not cgpa_kept and extracted.stated_cgpa is None:
        cgpa_conf = extracted.cgpa_confidence
    return {
        "skills": round(_mean(extracted.skills, skills_empty), 4),
        "projects": round(_mean(extracted.projects, projects_empty), 4),
        "internships": round(_mean(extracted.internships, intern_empty), 4),
        "links": round(_mean(extracted.links, links_empty), 4),
        "cgpa": round(cgpa_conf, 4),
    }


def _apply_grounding(extracted: ExtractedResumeLLM, resume_text: str) -> ExtractedResumeLLM:
    grounded = extracted.model_copy(deep=True)
    grounded.skills = _ground_items(extracted.skills, resume_text)
    grounded.projects = _ground_items(extracted.projects, resume_text)
    grounded.internships = _ground_items(extracted.internships, resume_text)
    grounded.links = _ground_items(extracted.links, resume_text)
    cgpa_ok = bool(
        grounded.stated_cgpa is not None
        and grounded.cgpa_span
        and verify_span(grounded.cgpa_span, resume_text)
        and not span_is_injection(grounded.cgpa_span)
    )
    if not cgpa_ok:
        grounded.stated_cgpa = None
        grounded.cgpa_span = None
        grounded.cgpa_confidence = 0.0 if extracted.cgpa_span else extracted.cgpa_confidence
    return grounded


def _review_decision(
    profile_flags_broken: bool,
    cgpa_mismatch: bool,
    foreign: bool,
    injection: bool,
    field_confidences: dict[str, float],
    skills: list[SpannedItem],
    threshold: float,
) -> tuple[bool, list[str], float]:
    overall = round(sum(field_confidences[name] for name in FIELD_NAMES) / len(FIELD_NAMES), 4)
    reasons: list[str] = []
    if profile_flags_broken:
        reasons.append("empty_or_broken")
    if cgpa_mismatch:
        reasons.append("cgpa_mismatch")
    if foreign:
        reasons.append("foreign_contact_or_link")
    if injection:
        reasons.append("prompt_injection")
    low = overall < threshold or (not skills and field_confidences["skills"] < 0.5)
    if low:
        reasons.append("low_confidence")
    return bool(reasons), reasons, overall


def _skipped_usage(settings: Settings, prompt_text: str, user_content: str) -> dict[str, Any]:
    saved_tokens = _estimate_tokens(prompt_text + "\n" + user_content)
    saved_cost = _estimate_cost(settings, saved_tokens, 0)
    return {
        "model": "skipped",
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": 0,
        "cost_usd": 0.0,
        "estimated_input_tokens_saved": saved_tokens,
        "cost_usd_saved": round(saved_cost, 8),
    }


def extract_profile(
    candidate_id: str,
    *,
    resume_text: str | None = None,
    candidate: dict[str, str] | None = None,
    directory: CandidateDirectory | None = None,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    persist: bool = False,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> ResumeProfile:
    settings = settings or get_settings()
    directory = directory or load_directory(settings)
    if candidate is None:
        candidate = directory.require(candidate_id)
    else:
        candidate = dict(candidate)
        candidate.setdefault("candidate_id", candidate_id)
    if resume_text is None:
        resume_text = read_resume(candidate_id, settings)
    flags = run_deterministic_checks(resume_text, candidate, directory, settings)
    client = client or LLMClient(settings)
    prompt_text = _read_prompt_for_key(settings)
    user_content = build_llm_user_content(candidate_id, resume_text)

    if flags.is_empty_or_broken:
        field_confidences = {name: 0.0 for name in FIELD_NAMES}
        needs_review, reasons, overall = _review_decision(
            True,
            flags.cgpa_mismatch,
            flags.foreign_contact_or_link,
            flags.prompt_injection_detected,
            field_confidences,
            [],
            settings.review_confidence_threshold,
        )
        profile = ResumeProfile(
            candidate_id=candidate_id,
            stated_cgpa=flags.cgpa_resume,
            field_confidences=field_confidences,
            overall_confidence=overall,
            needs_review=needs_review,
            review_reasons=reasons,
            flags=flags,
            extraction_skipped_llm=True,
            llm_usage=_skipped_usage(settings, prompt_text, user_content),
        )
        if persist and conn is not None:
            upsert_profile(conn, profile)
        return profile

    key = cache_key(prompt_text, resume_text, settings)
    cached = read_cache(candidate_id, key, settings)
    if cached is not None:
        client.cache_hits += 1
        extracted = ExtractedResumeLLM.model_validate(cached["extracted"])
        usage = dict(cached["usage"])
        usage["cache_hit"] = True
    else:
        extracted, usage = client.generate_structured(PROMPT_NAME, user_content)
        usage = dict(usage)
        usage["cache_hit"] = False
        write_cache(candidate_id, key, extracted, usage, settings)

    grounded = _apply_grounding(extracted, resume_text)
    cgpa_kept = grounded.stated_cgpa is not None and grounded.cgpa_span is not None
    field_confidences = _field_confidences(grounded, resume_text, cgpa_kept=cgpa_kept)
    needs_review, reasons, overall = _review_decision(
        flags.is_empty_or_broken,
        flags.cgpa_mismatch,
        flags.foreign_contact_or_link,
        flags.prompt_injection_detected,
        field_confidences,
        grounded.skills,
        settings.review_confidence_threshold,
    )
    profile = ResumeProfile(
        candidate_id=candidate_id,
        skills=grounded.skills,
        projects=grounded.projects,
        internships=grounded.internships,
        links=grounded.links,
        stated_cgpa=grounded.stated_cgpa,
        field_confidences=field_confidences,
        overall_confidence=overall,
        needs_review=needs_review,
        review_reasons=reasons,
        flags=flags,
        extraction_skipped_llm=False,
        llm_usage=usage,
    )
    if persist and conn is not None:
        upsert_profile(conn, profile)
    return profile


def run_all(
    *,
    settings: Settings | None = None,
    client: LLMClient | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> list[ResumeProfile]:
    settings = settings or get_settings()
    owns = conn is None
    conn = conn or init_db(settings=settings)
    if owns:
        init_db(conn, settings)
    directory = load_directory(settings)
    client = client or LLMClient(settings)
    profiles: list[ResumeProfile] = []
    for candidate_id in sorted(directory.by_id):
        profiles.append(
            extract_profile(
                candidate_id,
                directory=directory,
                client=client,
                settings=settings,
                persist=True,
                conn=conn,
            )
        )
    return profiles


__all__ = [
    "build_llm_user_content",
    "extract_profile",
    "list_review_queue",
    "list_shortlist_ready",
    "run_all",
]
