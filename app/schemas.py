"""Pydantic models for resume profiles. Task B and Task D models can extend this module."""
from __future__ import annotations

from typing import Any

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
