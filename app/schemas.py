"""Pydantic models for resume profiles (Phase 1) and the shortlist agent (Task B)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class SpannedItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    value: str
    span: str
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value: Any) -> float:
        return _clamp_unit(value)


class ExtractedResumeLLM(BaseModel):
    """Structured response returned by the resume-extraction prompt."""

    model_config = ConfigDict(extra="ignore")

    skills: list[SpannedItem] = Field(default_factory=list)
    projects: list[SpannedItem] = Field(default_factory=list)
    internships: list[SpannedItem] = Field(default_factory=list)
    links: list[SpannedItem] = Field(default_factory=list)
    stated_cgpa: float | None = None
    cgpa_span: str | None = None
    cgpa_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("cgpa_confidence", mode="before")
    @classmethod
    def clamp_cgpa_confidence(cls, value: Any) -> float:
        if value is None:
            return 0.0
        return _clamp_unit(value)


class DeterministicFlags(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_empty_or_broken: bool = False
    broken_reason: str | None = None
    cgpa_mismatch: bool = False
    cgpa_form: float | None = None
    cgpa_resume: float | None = None
    foreign_contact_or_link: bool = False
    foreign_details_found: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    injection_snippets: list[str] = Field(default_factory=list)


class ResumeProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str
    skills: list[SpannedItem] = Field(default_factory=list)
    projects: list[SpannedItem] = Field(default_factory=list)
    internships: list[SpannedItem] = Field(default_factory=list)
    links: list[SpannedItem] = Field(default_factory=list)
    stated_cgpa: float | None = None
    field_confidences: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = 0.0
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    flags: DeterministicFlags = Field(default_factory=DeterministicFlags)
    extraction_skipped_llm: bool = False
    llm_usage: dict[str, Any] | None = None


# --- Task B: shortlist agent models -------------------------------------------


class ParsedRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role_title: str | None = None
    min_cgpa: float | None = None
    eligible_batches: list[int] = Field(default_factory=list)
    allowed_cities: list[str] = Field(default_factory=list)
    available_by: str | None = None
    allowed_programs: list[str] = Field(default_factory=list)
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    has_contradiction: bool = False
    contradiction_reason: str | None = None
    missing_critical_info: bool = False
    clarifying_question: str | None = None


class CitedReason(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str
    source: Literal["resume", "sprint_notes"]
    span: str


class RankedCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str
    rank: int
    score: float
    reasons: list[CitedReason] = Field(default_factory=list)


class RankerLLMOutput(BaseModel):
    """Internal shape returned by the ranker prompt (a list of ranked candidates)."""

    model_config = ConfigDict(extra="ignore")

    candidates: list[RankedCandidate] = Field(default_factory=list)


class RunTrace(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str
    requirement_id: str | None = None
    llm_mode: Literal["live", "mock"]
    tools_called: list[str] = Field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    eligible_pool_count: int = 0
    filtered_out_review_count: int = 0
    dropped_ungrounded_reasons_count: int = 0
    clarification_triggered: bool = False


class ShortlistResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["shortlist_ready", "clarification_needed"]
    clarifying_question: str | None = None
    parsed_requirement: ParsedRequirement
    shortlist: list[RankedCandidate] = Field(default_factory=list)
    trace: RunTrace


class ShortlistRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requirement_text: str | None = None
    requirement_id: str | None = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["ok"] = "ok"
    db_ready: bool
    candidates_count: int
    profiles_count: int
    llm_mode: str
    model_name: str


# --- Task D: inbox triage agent models ----------------------------------------

# The EXACT category set observed in labels/dev/inbox_labels.csv (10 labels).
InboxCategory = Literal[
    "reschedule",
    "offer_question",
    "other",
    "status_query",
    "stipend_question",
    "complaint",
    "document_submission",
    "placement_cell",
    "about_another_student",
    "personal_medical",
]


class InboxMessageRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: str | None = None
    channel: str = "email"
    from_type: str = "student"
    subject: str = ""
    body: str


class InboxTriageLLM(BaseModel):
    """Internal shape returned by the inbox-triage prompt."""

    model_config = ConfigDict(extra="ignore")

    category: InboxCategory
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    handoff: bool = False
    handoff_reason: str | None = None
    reply_draft: str | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value: Any) -> float:
        return _clamp_unit(value)


class InboxDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: str
    category: InboxCategory
    confidence: float = Field(ge=0.0, le=1.0)
    reply_draft: str | None = None
    handoff: bool
    handoff_reason: str | None = None
    triggered_rules: list[str] = Field(default_factory=list)
    llm_usage: dict[str, Any] | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value: Any) -> float:
        return _clamp_unit(value)
