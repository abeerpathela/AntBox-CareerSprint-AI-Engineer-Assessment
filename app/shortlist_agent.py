"""Task B shortlist agent.

Order of operations (deterministic first, LLM last):
  1. Parse the requirement through the single LLM interface (mock or live).
  2. Deterministic ambiguity/contradiction guardrail -> clarification_needed.
  3. Deterministic DuckDB hard eligibility (batch / CGPA / city / available-by),
     excluding the review queue. The LLM NEVER decides eligibility.
  4. Deterministic pre-scoring: trim a large pool to the top N before ranking.
  5. LLM rank of a minimal, PII-free evidence packet.
  6. Post-LLM verification: eligibility lock + "No span, no claim", then renumber.
  7. Persist a run trace to DuckDB and logs/traces.jsonl.
"""
from __future__ import annotations

import json
import re
import time
import uuid

import duckdb

from app.config import Settings, get_settings
from app.db import (
    count_review_filtered,
    init_db,
    insert_trace,
    list_profiles,
    query_eligible_pool,
)
from app.deterministic import claim_supported, read_resume, span_is_injection, verify_span
from app.llm import LLMClient, PARSE_PROMPT, RANK_PROMPT, sanitize_for_llm
from app.requirement import CITY_ALIASES, detect_issues
from app.schemas import (
    ParsedRequirement,
    RankedCandidate,
    RunTrace,
    ShortlistResponse,
)

MAX_SHORTLIST = 10
POOL_LIMIT = 25
CAND_TAG = "untrusted_candidate_data"
CAND_CLOSE = f"</{CAND_TAG}>"


def _expand_city_aliases(cities: list[str]) -> list[str]:
    expanded: list[str] = []
    for city in cities:
        for alias in CITY_ALIASES.get(city.lower(), [city]):
            if alias not in expanded:
                expanded.append(alias)
    return expanded


def _skill_in(text: str, skill: str) -> bool:
    if not skill:
        return False
    return re.search(rf"\b{re.escape(skill)}\b", text, flags=re.IGNORECASE) is not None


def _prescore(resume_text: str, must: list[str], nice: list[str], sprint_score: int | None) -> float:
    """Cheap deterministic relevance used only to trim an oversized pool."""
    must_frac = sum(1 for s in must if _skill_in(resume_text, s)) / len(must) if must else 0.0
    nice_frac = sum(1 for s in nice if _skill_in(resume_text, s)) / len(nice) if nice else 0.0
    sprint = (sprint_score or 0) / 100.0
    return 0.55 * must_frac + 0.20 * nice_frac + 0.25 * sprint


def _escape_block(text: str) -> str:
    return text.replace(CAND_CLOSE, f"<\\/{CAND_TAG}>")


def _skills_text(profile) -> str:
    if profile is None:
        return ""
    return ", ".join(item.value for item in profile.skills if item.value)


def _candidate_block(row: dict, profile, settings: Settings) -> str:
    cid = row["candidate_id"]
    raw = read_resume(cid, settings)
    resume = _escape_block(sanitize_for_llm(raw, row.get("name") or ""))
    note = _escape_block(row.get("reviewer_note") or "")
    score = row.get("sprint_score")
    score_text = "" if score is None else str(score)
    return (
        f'<{CAND_TAG} candidate_id="{cid}">\n'
        f"<sprint_score>{score_text}</sprint_score>\n"
        f"<sprint_note>{note}</sprint_note>\n"
        f"<skills>{_escape_block(_skills_text(profile))}</skills>\n"
        f"<resume>\n{resume}\n</resume>\n"
        f"{CAND_CLOSE}\n"
    )


def _build_ranker_packet(
    parsed: ParsedRequirement,
    candidates: list[dict],
    profiles: dict,
    settings: Settings,
) -> str:
    lines = [f"REQUIREMENT_JSON: {json.dumps(parsed.model_dump())}"]
    for row in candidates:
        lines.append(_candidate_block(row, profiles.get(row["candidate_id"]), settings))
    return "\n".join(lines)


def _verify_rankings(
    raw_candidates: list[RankedCandidate],
    pool_ids: set[str],
    pool_notes: dict[str, str],
    settings: Settings,
    *,
    max_n: int = MAX_SHORTLIST,
) -> tuple[list[RankedCandidate], int]:
    """Drop ineligible ids and ungrounded claims, then renumber ranks 1..N."""
    kept: list[RankedCandidate] = []
    dropped = 0
    seen: set[str] = set()
    for candidate in raw_candidates:
        cid = candidate.candidate_id
        if cid not in pool_ids or cid in seen:
            continue
        reasons = []
        for reason in candidate.reasons:
            if reason.source == "sprint_notes":
                source_text = pool_notes.get(cid, "")
            else:
                source_text = read_resume(cid, settings)
            if span_is_injection(reason.span) or not verify_span(reason.span, source_text):
                dropped += 1
                continue
            # Second grounding level: the claim must not extrapolate beyond its span.
            # A trivial "uses X" claim is supported when X appears in the span; a
            # hallucinated claim (e.g. leadership/metrics the span never states) is
            # dropped exactly like a missing span.
            if not claim_supported(reason.claim, reason.span):
                dropped += 1
                continue
            reasons.append(reason)
        if not reasons:
            continue
        seen.add(cid)
        kept.append(
            RankedCandidate(candidate_id=cid, rank=0, score=candidate.score, reasons=reasons)
        )
        if len(kept) >= max_n:
            break
    for index, candidate in enumerate(kept, 1):
        candidate.rank = index
    return kept, dropped


def _build_trace(
    run_id: str,
    requirement_id: str | None,
    settings: Settings,
    tools: list[str],
    usages: list[dict],
    *,
    started: float,
    pool_count: int,
    review_filtered: int,
    dropped: int,
    clarification: bool,
) -> RunTrace:
    return RunTrace(
        run_id=run_id,
        requirement_id=requirement_id,
        llm_mode="mock" if settings.mock_llm else "live",
        tools_called=tools,
        total_input_tokens=sum(int(u.get("input_tokens", 0)) for u in usages),
        total_output_tokens=sum(int(u.get("output_tokens", 0)) for u in usages),
        total_latency_ms=round((time.perf_counter() - started) * 1000, 3),
        total_cost_usd=round(sum(float(u.get("cost_usd", 0.0)) for u in usages), 8),
        eligible_pool_count=pool_count,
        filtered_out_review_count=review_filtered,
        dropped_ungrounded_reasons_count=dropped,
        clarification_triggered=clarification,
    )


def _persist_trace(
    conn: duckdb.DuckDBPyConnection | None,
    trace: RunTrace,
    settings: Settings,
    persist: bool,
) -> None:
    if not persist:
        return
    if conn is not None:
        insert_trace(conn, trace)
    log_path = settings.root / "logs" / "traces.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(trace.model_dump_json() + "\n")


def run_shortlist(
    requirement_text: str,
    *,
    requirement_id: str | None = None,
    settings: Settings | None = None,
    client: LLMClient | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
    persist: bool = True,
) -> ShortlistResponse:
    settings = settings or get_settings()
    conn = conn or init_db(settings=settings)
    client = client or LLMClient(settings)
    run_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()

    # 1) Parse the requirement (single LLM interface; deterministic in mock mode).
    parsed, parse_usage = client.generate_structured(PARSE_PROMPT, requirement_text)
    tools = ["llm.parse_requirement"]
    if parsed.allowed_cities:
        parsed = parsed.model_copy(
            update={"allowed_cities": _expand_city_aliases(parsed.allowed_cities)}
        )

    # 2) Deterministic ambiguity guardrail (independent of the LLM parse).
    det_contradiction, det_reason, det_missing, det_question = detect_issues(requirement_text)
    if parsed.has_contradiction or det_contradiction:
        parsed = parsed.model_copy(
            update={
                "has_contradiction": True,
                "contradiction_reason": parsed.contradiction_reason or det_reason,
            }
        )
    if parsed.missing_critical_info or det_missing:
        parsed = parsed.model_copy(update={"missing_critical_info": True})
    if parsed.has_contradiction or parsed.missing_critical_info:
        question = (
            parsed.clarifying_question
            or det_question
            or "This requirement is contradictory or incomplete; please clarify the constraints."
        )
        trace = _build_trace(
            run_id,
            requirement_id,
            settings,
            tools + ["deterministic.guardrail"],
            [parse_usage],
            started=started,
            pool_count=0,
            review_filtered=0,
            dropped=0,
            clarification=True,
        )
        _persist_trace(conn, trace, settings, persist)
        return ShortlistResponse(
            status="clarification_needed",
            clarifying_question=question,
            parsed_requirement=parsed,
            shortlist=[],
            trace=trace,
        )

    # 3) Deterministic hard eligibility (SQL). The LLM never sees ineligible candidates.
    pool = query_eligible_pool(conn, parsed)
    tools.append("duckdb.hard_eligibility")
    review_filtered = count_review_filtered(conn, parsed)
    pool_ids = {row["candidate_id"] for row in pool}
    pool_notes = {row["candidate_id"]: (row.get("reviewer_note") or "") for row in pool}

    # 4) Deterministic pre-scoring -> trim to the top N before spending ranker tokens.
    profiles = {prof.candidate_id: prof for prof in list_profiles(conn)}
    scored: list[tuple[float, str, dict]] = []
    for row in pool:
        resume_text = read_resume(row["candidate_id"], settings)
        score = _prescore(
            resume_text, parsed.must_have_skills, parsed.nice_to_have_skills, row.get("sprint_score")
        )
        scored.append((score, row["candidate_id"], row))
    scored.sort(key=lambda item: (-item[0], item[1]))
    tools.append("deterministic.prescore")
    shortlisted_pool = [row for _, _, row in scored[:POOL_LIMIT]]

    # 5) LLM rank of the minimal, PII-free packet.
    packet = _build_ranker_packet(parsed, shortlisted_pool, profiles, settings)
    ranker_output, rank_usage = client.generate_structured(RANK_PROMPT, packet)
    tools.append("llm.shortlist_rank")

    # 6) Post-LLM verification: eligibility lock + "No span, no claim".
    shortlist, dropped = _verify_rankings(
        ranker_output.candidates, pool_ids, pool_notes, settings
    )
    tools.append("deterministic.verify_span")

    trace = _build_trace(
        run_id,
        requirement_id,
        settings,
        tools,
        [parse_usage, rank_usage],
        started=started,
        pool_count=len(pool),
        review_filtered=review_filtered,
        dropped=dropped,
        clarification=False,
    )
    _persist_trace(conn, trace, settings, persist)
    return ShortlistResponse(
        status="shortlist_ready",
        clarifying_question=None,
        parsed_requirement=parsed,
        shortlist=shortlist,
        trace=trace,
    )


__all__ = [
    "MAX_SHORTLIST",
    "POOL_LIMIT",
    "run_shortlist",
]
