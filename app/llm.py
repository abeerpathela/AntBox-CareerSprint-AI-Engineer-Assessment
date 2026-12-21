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
    GITHUB_RE,
    LINKEDIN_RE,
    parse_stated_cgpa,
    section_headers,
    span_is_injection,
)
from app.schemas import ExtractedResumeLLM, SpannedItem

PROMPT_NAME = "resume_extract_v1.txt"
MOCK_PARSER_VERSION = "m1"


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
        response_model: type[ExtractedResumeLLM] = ExtractedResumeLLM,
    ) -> tuple[ExtractedResumeLLM, dict[str, Any]]:
        """Return a validated extraction and a usage dict. Retries HTTP 429."""
        self.last_user_content = user_content
        prompt_text = self._read_prompt(prompt_file)
        started = time.perf_counter()
        if self.settings.mock_llm:
            extracted = self._mock_extract(user_content)
            usage = self._usage(
                model="mock",
                prompt_text=prompt_text,
                user_content=user_content,
                output_text=extracted.model_dump_json(),
                started=started,
                cost_multiplier=0.0,
            )
            self.calls += 1
            return response_model.model_validate(extracted.model_dump()), usage

        if not self.settings.gemini_api_key:
            raise RuntimeError(
                "MOCK_LLM is false and GEMINI_API_KEY is empty. Set a key or MOCK_LLM=true."
            )
        extracted, raw_usage = self._live_with_retries(prompt_text, user_content, response_model)
        self.calls += 1
        usage = self._usage_from_provider(
            raw_usage,
            model=self.settings.model_name,
            started=started,
            prompt_text=prompt_text,
            user_content=user_content,
            output_text=extracted.model_dump_json(),
        )
        return extracted, usage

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
        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                return self._live_once(prompt_text, user_content, response_model)
            except RateLimitError as exc:
                last_error = exc
                if attempt == 3:
                    break
                self.sleeper(delay)
                delay *= 2
        raise RateLimitError(f"Gemini rate limit persisted after retries: {last_error}")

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
            if _is_rate_limit(exc):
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


def _is_rate_limit(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    message = str(exc).lower()
    return "429" in message or "resource_exhausted" in message or "rate limit" in message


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
