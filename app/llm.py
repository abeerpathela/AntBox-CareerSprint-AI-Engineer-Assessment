"""Single LLM entry point: Gemini structured output, or a deterministic mock."""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.deterministic import (
    EMAIL_RE,
    GITHUB_RE,
    LINKEDIN_RE,
    PHONE_RE,
    parse_stated_cgpa,
    section_headers,
    span_is_injection,
)
from app.requirement import parse_requirement
from app.schemas import (
    CitedReason,
    ExtractedResumeLLM,
    InboxTriageLLM,
    ParsedRequirement,
    RankerLLMOutput,
    RankedCandidate,
    SpannedItem,
)

PROMPT_NAME = "resume_extract_v1.txt"
PARSE_PROMPT = "parse_requirement_v1.txt"
RANK_PROMPT = "shortlist_rank_v1.txt"
INBOX_PROMPT = "inbox_triage_v1.txt"
MOCK_PARSER_VERSION = "m1"

RESPONSE_MODELS: dict[str, type] = {
    PROMPT_NAME: ExtractedResumeLLM,
    PARSE_PROMPT: ParsedRequirement,
    RANK_PROMPT: RankerLLMOutput,
    INBOX_PROMPT: InboxTriageLLM,
}

INBOX_TAG = "untrusted_inbox_message"
INBOX_OPEN = f"<{INBOX_TAG}>"
INBOX_CLOSE = f"</{INBOX_TAG}>"


class RateLimitError(RuntimeError):
    """Raised when the provider asks us to back off."""


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        live_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.sleeper = sleeper
        self.live_fn = live_fn
        self.calls = 0
        self.cache_hits = 0
        self.last_user_content: str | None = None

    def generate_structured(
        self,
        prompt_file: str,
        user_content: str,
        response_model: type | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Return a validated structured response and a usage dict.

        Retries HTTP 429 and transient 5xx/UNAVAILABLE errors. In MOCK_LLM mode a
        deterministic, offline handler produces a realistic grounded result for each
        supported prompt (resume extraction, requirement parsing, shortlist ranking).
        """
        response_model = response_model or RESPONSE_MODELS.get(prompt_file, ExtractedResumeLLM)
        self.last_user_content = user_content
        prompt_text = self._read_prompt(prompt_file)
        started = time.perf_counter()
        if self.settings.mock_llm:
            produced = self._mock_response(prompt_file, user_content)
            usage = self._usage(
                model="mock",
                prompt_text=prompt_text,
                user_content=user_content,
                output_text=produced.model_dump_json(),
                started=started,
                cost_multiplier=0.0,
            )
            self.calls += 1
            return response_model.model_validate(produced.model_dump()), usage

        if not self.settings.gemini_api_key:
            raise RuntimeError(
                "MOCK_LLM is false and GEMINI_API_KEY is empty. Set a key or MOCK_LLM=true."
            )
        produced, raw_usage = self._live_with_retries(prompt_text, user_content, response_model)
        self.calls += 1
        usage = self._usage_from_provider(
            raw_usage,
            model=self.settings.model_name,
            started=started,
            prompt_text=prompt_text,
            user_content=user_content,
            output_text=produced.model_dump_json(),
        )
        return produced, usage

    def _mock_response(self, prompt_file: str, user_content: str):
        if prompt_file == PARSE_PROMPT:
            return parse_requirement(user_content)
        if prompt_file == RANK_PROMPT:
            return self._mock_rank(user_content)
        if prompt_file == INBOX_PROMPT:
            return self._mock_inbox(user_content)
        return self._mock_extract(user_content)

    def _mock_inbox(self, user_content: str) -> InboxTriageLLM:
        """Deterministic offline triage: same rules the live prompt encodes.

        Keeps the mock reply safe by construction and aligned with the
        deterministic pre-handoff rules, so tests are stable offline.
        """
        from app.inbox_agent import deterministic_triage

        meta, subject, body = _unwrap_inbox(user_content)
        triage = deterministic_triage(
            meta.get("channel", "email"),
            meta.get("from_type", "student"),
            subject,
            body,
        )
        return InboxTriageLLM(
            category=triage["category"],
            confidence=triage["confidence"],
            handoff=triage["handoff"],
            handoff_reason=triage["handoff_reason"],
            reply_draft=triage["reply_draft"],
        )

    def _read_prompt(self, prompt_file: str) -> str:
        path = self.settings.prompts_dir / prompt_file
        if not path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        return path.read_text(encoding="utf-8")

    def _live_with_retries(
        self,
        prompt_text: str,
        user_content: str,
        response_model: type[ExtractedResumeLLM],
    ) -> tuple[ExtractedResumeLLM, dict[str, Any]]:
        delay = 2.0
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                return self._live_once(prompt_text, user_content, response_model)
            except RateLimitError as exc:
                last_error = exc
                if attempt == 5:
                    break
                self.sleeper(delay)
                delay = min(delay * 2, 30.0)
        raise RateLimitError(f"Gemini transient error persisted after retries: {last_error}")

    def _live_once(
        self,
        prompt_text: str,
        user_content: str,
        response_model: type[ExtractedResumeLLM],
    ) -> tuple[ExtractedResumeLLM, dict[str, Any]]:
        if self.live_fn is not None:
            payload = self.live_fn(prompt_text, user_content)
            return _coerce_live_payload(payload, response_model)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai is not installed") from exc

        client = genai.Client(api_key=self.settings.gemini_api_key)
        config_kwargs: dict[str, Any] = {
            "system_instruction": prompt_text,
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": response_model,
            "seed": self.settings.llm_seed,
        }
        try:
            config = types.GenerateContentConfig(**config_kwargs)
        except TypeError:
            config_kwargs.pop("seed", None)
            config = types.GenerateContentConfig(**config_kwargs)
        try:
            response = client.models.generate_content(
                model=self.settings.model_name,
                contents=user_content,
                config=config,
            )
        except Exception as exc:
            if _is_transient(exc):
                raise RateLimitError(str(exc)) from exc
            raise
        text = getattr(response, "text", None) or ""
        extracted = response_model.model_validate_json(text)
        usage_meta = getattr(response, "usage_metadata", None)
        raw_usage = {
            "input_tokens": int(getattr(usage_meta, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage_meta, "candidates_token_count", 0) or 0),
        }
        return extracted, raw_usage

    def _mock_extract(self, user_content: str) -> ExtractedResumeLLM:
        resume = _unwrap_resume(user_content)
        headers = section_headers(resume)
        skills = _skills_from_resume(resume, headers)
        projects = _titled_lines(resume, headers, {"PROJECTS"}, 0.90)
        internships = _titled_lines(resume, headers, {"EXPERIENCE", "INTERNSHIP", "INTERNSHIPS"}, 0.90)
        links = _links_from_resume(resume)
        cgpa, cgpa_span = parse_stated_cgpa(resume)
        if cgpa_span and span_is_injection(cgpa_span):
            cgpa, cgpa_span = None, None
        return ExtractedResumeLLM(
            skills=skills,
            projects=projects,
            internships=internships,
            links=links,
            stated_cgpa=cgpa,
            cgpa_span=cgpa_span,
            cgpa_confidence=0.96 if cgpa_span else 0.20,
        )

    def _mock_rank(self, user_content: str) -> RankerLLMOutput:
        """Deterministic offline ranker: score by must/nice skill overlap + sprint score.

        Every reason cites a verbatim span from the candidate's (sanitized) resume or
        sprint note, so the offline path is 100% grounded by construction.
        """
        requirement = _requirement_json(user_content)
        must = [s for s in requirement.get("must_have_skills", [])]
        nice = [s for s in requirement.get("nice_to_have_skills", [])]
        scored: list[tuple[float, int, str, list[CitedReason]]] = []
        for block in _candidate_blocks(user_content):
            resume = block["resume"]
            must_hits = [(s, _find_verbatim(s, resume)) for s in must]
            must_hits = [(s, span) for s, span in must_hits if span]
            nice_hits = [(s, _find_verbatim(s, resume)) for s in nice]
            nice_hits = [(s, span) for s, span in nice_hits if span]
            sprint = block["score"] or 0
            score = (
                0.55 * (len(must_hits) / len(must) if must else 0.0)
                + 0.20 * (len(nice_hits) / len(nice) if nice else 0.0)
                + 0.25 * (sprint / 100.0)
            )
            reasons: list[CitedReason] = []
            for skill, span in (must_hits or nice_hits)[:2]:
                reasons.append(CitedReason(claim=f"Uses {skill}", source="resume", span=span))
            if block["note"]:
                reasons.append(
                    CitedReason(claim="Career-sprint reviewer note", source="sprint_notes", span=block["note"])
                )
            if not reasons:
                for token in _split_skills(block["skills"]):
                    span = _find_verbatim(token, resume)
                    if span:
                        reasons.append(CitedReason(claim=f"Has {token}", source="resume", span=span))
                        break
            if not reasons:
                continue
            scored.append((score, sprint, block["candidate_id"], reasons))

        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        return RankerLLMOutput(
            candidates=[
                RankedCandidate(
                    candidate_id=cid, rank=index + 1, score=round(score, 4), reasons=reasons
                )
                for index, (score, _sprint, cid, reasons) in enumerate(scored[:10])
            ]
        )

    def _usage(
        self,
        *,
        model: str,
        prompt_text: str,
        user_content: str,
        output_text: str,
        started: float,
        cost_multiplier: float,
    ) -> dict[str, Any]:
        input_tokens = _estimate_tokens(prompt_text + "\n" + user_content)
        output_tokens = _estimate_tokens(output_text)
        latency_ms = int((time.perf_counter() - started) * 1000)
        cost = _estimate_cost(self.settings, input_tokens, output_tokens) * cost_multiplier
        return {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "cost_usd": round(cost, 8),
        }

    def _usage_from_provider(
        self,
        raw_usage: dict[str, Any],
        *,
        model: str,
        started: float,
        prompt_text: str,
        user_content: str,
        output_text: str,
    ) -> dict[str, Any]:
        input_tokens = int(raw_usage.get("input_tokens") or 0)
        output_tokens = int(raw_usage.get("output_tokens") or 0)
        if input_tokens == 0 and output_tokens == 0:
            input_tokens = _estimate_tokens(prompt_text + "\n" + user_content)
            output_tokens = _estimate_tokens(output_text)
        return {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "cost_usd": round(_estimate_cost(self.settings, input_tokens, output_tokens), 8),
        }


def cache_file(candidate_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    folder = settings.cache_dir / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{candidate_id}.json"


def cache_key(prompt_text: str, resume_text: str, settings: Settings) -> str:
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
    resume_hash = hashlib.sha256(resume_text.encode("utf-8")).hexdigest()[:12]
    mode = "mock" if settings.mock_llm else "live"
    parser = MOCK_PARSER_VERSION if settings.mock_llm else "live"
    return f"resume_extract_v1|{mode}|{settings.model_name}|{parser}|{prompt_hash}|{resume_hash}"


def read_cache(candidate_id: str, key: str, settings: Settings | None = None) -> dict[str, Any] | None:
    path = cache_file(candidate_id, settings)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    entry = payload.get("entries", {}).get(key)
    return entry


def write_cache(
    candidate_id: str,
    key: str,
    extracted: ExtractedResumeLLM,
    usage: dict[str, Any],
    settings: Settings | None = None,
) -> None:
    path = cache_file(candidate_id, settings)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"entries": {}}
    payload.setdefault("entries", {})[key] = {
        "extracted": extracted.model_dump(),
        "usage": usage,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _unwrap_resume(user_content: str) -> str:
    match = re.search(
        r"<untrusted_resume_data>\n?(.*?)\n?</untrusted_resume_data>",
        user_content,
        flags=re.DOTALL,
    )
    return match.group(1) if match else user_content


def build_inbox_user_content(message) -> str:
    """Send ONLY message_id, channel, from_type, subject, body - no registration PII.

    The subject and body are wrapped in an untrusted block; a forged closing tag is
    escaped so the message cannot break out of its data envelope.
    """
    meta = {
        "message_id": message.message_id or "",
        "channel": message.channel,
        "from_type": message.from_type,
    }
    esc = f"<\\/{INBOX_TAG}>"
    safe_subject = (message.subject or "").replace(INBOX_CLOSE, esc)
    safe_body = (message.body or "").replace(INBOX_CLOSE, esc)
    return (
        f"MESSAGE_META: {json.dumps(meta)}\n"
        f"{INBOX_OPEN}\n"
        f"subject: {safe_subject}\n"
        f"body: {safe_body}\n"
        f"{INBOX_CLOSE}"
    )


def _unwrap_inbox(user_content: str) -> tuple[dict[str, Any], str, str]:
    meta = _meta_json(user_content)
    match = re.search(
        rf"{re.escape(INBOX_OPEN)}\n?(.*?)\n?{re.escape(INBOX_CLOSE)}",
        user_content,
        flags=re.DOTALL,
    )
    inner = match.group(1) if match else user_content
    subject_match = re.search(r"(?ms)^subject:\s*(.*?)(?=^body:|\Z)", inner)
    body_match = re.search(r"(?ms)^body:\s*(.*)\Z", inner)
    subject = subject_match.group(1).strip() if subject_match else ""
    body = body_match.group(1).strip() if body_match else inner.strip()
    return meta, subject, body


def _meta_json(user_content: str) -> dict[str, Any]:
    match = re.search(r"^MESSAGE_META:\s*(\{.*\})\s*$", user_content, re.MULTILINE)
    if not match:
        return {}
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}


# --- Ranker packet parsing (shared with app/shortlist_agent.py) ----------------
RANK_REQ_MARKER = "REQUIREMENT_JSON:"
CAND_TAG = "untrusted_candidate_data"


def _requirement_json(user_content: str) -> dict[str, Any]:
    match = re.search(rf"^{re.escape(RANK_REQ_MARKER)}\s*(\{{.*\}})\s*$", user_content, re.MULTILINE)
    if not match:
        return {}
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}


def _candidate_blocks(user_content: str) -> list[dict[str, Any]]:
    pattern = re.compile(
        rf'<{CAND_TAG} candidate_id="([^"]+)">(.*?)</{CAND_TAG}>', re.DOTALL
    )
    blocks: list[dict[str, Any]] = []
    for match in pattern.finditer(user_content):
        body = match.group(2)
        score_text = _tag_text(body, "sprint_score")
        blocks.append(
            {
                "candidate_id": match.group(1),
                "score": int(score_text) if score_text.strip().isdigit() else None,
                "note": _tag_text(body, "sprint_note").strip(),
                "skills": _tag_text(body, "skills").strip(),
                "resume": _tag_text(body, "resume"),
            }
        )
    return blocks


def _tag_text(body: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", body, re.DOTALL)
    return match.group(1) if match else ""


def _find_verbatim(needle: str, haystack: str) -> str | None:
    """Return the verbatim substring of haystack matching needle (case-insensitive)."""
    if not needle:
        return None
    match = re.search(re.escape(needle), haystack, flags=re.IGNORECASE)
    return match.group(0) if match else None


def _split_skills(skills: str) -> list[str]:
    return [part.strip() for part in skills.split(",") if part.strip()]


def content_cache_file(key: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    folder = settings.cache_dir / "shortlist"
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return folder / f"{digest}.json"


def content_cache_key(prompt_file: str, user_content: str, settings: Settings) -> str:
    mode = "mock" if settings.mock_llm else "live"
    return f"{prompt_file}|{mode}|{settings.model_name}|{user_content}"


def read_content_cache(key: str, settings: Settings | None = None) -> dict[str, Any] | None:
    path = content_cache_file(key, settings)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def write_content_cache(key: str, payload: dict[str, Any], settings: Settings | None = None) -> None:
    path = content_cache_file(key, settings)
    path.write_text(json.dumps(payload), encoding="utf-8")


def sanitize_for_llm(resume_text: str, candidate_name: str = "") -> str:
    """Remove PII (name line, emails, phones, profile URLs) before sending a resume to an LLM.

    The result is a strict subset of the raw resume, so any span verified against the
    sanitized text also verifies against the raw text.
    """
    name_key = re.sub(r"\s+", " ", candidate_name.strip().lower())
    lines: list[str] = []
    for raw_line in resume_text.splitlines():
        cleaned = EMAIL_RE.sub(" ", raw_line)
        cleaned = PHONE_RE.sub(" ", cleaned)
        cleaned = GITHUB_RE.sub(" ", cleaned)
        cleaned = LINKEDIN_RE.sub(" ", cleaned)
        squashed = re.sub(r"\s+", " ", cleaned).strip()
        if name_key and name_key in squashed.lower():
            squashed = squashed.replace(candidate_name, " ")
            cleaned = cleaned.replace(candidate_name, " ")
        lines.append(cleaned)
    # Drop the leading name header if it is now (near) empty or a short name-only line.
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        head = lines[0].strip()
        if head and not any(ch in head for ch in "@/|") and len(head.split()) <= 4 and head.replace(" ", "").isalpha():
            lines[0] = ""
    return "\n".join(lines)



def _skills_from_resume(text: str, headers: set[str]) -> list[SpannedItem]:
    if "SKILLS" not in headers:
        return []
    lines = _section_lines(text, {"SKILLS"})
    items: list[SpannedItem] = []
    seen: set[str] = set()
    for line in lines:
        if line.startswith("-") or span_is_injection(line):
            continue
        for part in line.split(","):
            skill = part.strip()
            if not skill or skill in seen:
                continue
            if skill not in text:
                continue
            seen.add(skill)
            items.append(SpannedItem(value=skill, span=skill, confidence=0.93))
    return items


def _titled_lines(
    text: str,
    headers: set[str],
    section_names: set[str],
    confidence: float,
) -> list[SpannedItem]:
    if not headers.intersection(section_names):
        return []
    items: list[SpannedItem] = []
    for line in _section_lines(text, section_names):
        if line.startswith("-") or span_is_injection(line):
            continue
        if line not in text:
            continue
        items.append(SpannedItem(value=line, span=line, confidence=confidence))
    return items


def _section_lines(text: str, section_names: set[str]) -> list[str]:
    known = {"EDUCATION", "SKILLS", "PROJECTS", "EXPERIENCE", "INTERNSHIP", "INTERNSHIPS"}
    capturing = False
    lines: list[str] = []
    for raw in text.splitlines():
        token = re.sub(r"[^A-Z]", "", raw.strip().upper())
        if token in known and len(raw.strip()) <= 20:
            capturing = token in section_names
            continue
        if capturing:
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)
    return lines


def _links_from_resume(text: str) -> list[SpannedItem]:
    items: list[SpannedItem] = []
    seen: set[str] = set()
    for pattern in (GITHUB_RE, LINKEDIN_RE):
        for match in pattern.finditer(text):
            url = match.group(0).rstrip(".,|;")
            if span_is_injection(url) or url in seen:
                continue
            if url not in text:
                continue
            seen.add(url)
            items.append(SpannedItem(value=url, span=url, confidence=0.92))
    return items


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _estimate_cost(settings: Settings, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * settings.input_usd_per_million
        + output_tokens * settings.output_usd_per_million
    ) / 1_000_000


def _is_transient(exc: Exception) -> bool:
    """True for rate limits (429) and transient provider errors (5xx/UNAVAILABLE)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {429, 500, 502, 503, 504}:
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "429",
            "resource_exhausted",
            "resource exhausted",
            "rate limit",
            "503",
            "500",
            "502",
            "504",
            "unavailable",
            "overloaded",
            "high demand",
            "deadline exceeded",
            "timed out",
            "timeout",
            "internal error",
        )
    )


def _coerce_live_payload(payload: Any, response_model: type[ExtractedResumeLLM]) -> tuple[ExtractedResumeLLM, dict[str, Any]]:
    if isinstance(payload, Exception):
        raise payload
    if isinstance(payload, tuple):
        body, usage = payload
    else:
        body, usage = payload, {}
    if isinstance(body, response_model):
        extracted = body
    elif isinstance(body, str):
        extracted = response_model.model_validate_json(body)
    else:
        extracted = response_model.model_validate(body)
    return extracted, usage
