"""FastAPI surface for the shortlist agent: GET /health, POST /shortlist, POST /inbox."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.db import count_candidates, count_profiles, init_db
from app.inbox_agent import run_inbox
from app.requirement import read_requirement
from app.schemas import (
    HealthResponse,
    InboxDecision,
    InboxMessageRequest,
    ShortlistRequest,
    ShortlistResponse,
)
from app.shortlist_agent import run_shortlist

app = FastAPI(title="AntBox Career Sprint — Shortlist + Inbox Agent", version="0.3.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    db_ready = True
    candidates_count = 0
    profiles_count = 0
    try:
        conn = init_db(settings=settings)
        candidates_count = count_candidates(conn)
        profiles_count = count_profiles(conn)
    except Exception:  # noqa: BLE001 - health must never raise
        db_ready = False
    return HealthResponse(
        db_ready=db_ready,
        candidates_count=candidates_count,
        profiles_count=profiles_count,
        llm_mode="mock" if settings.mock_llm else "live",
        model_name=settings.model_name,
    )


@app.post("/shortlist", response_model=ShortlistResponse)
def shortlist(request: ShortlistRequest) -> ShortlistResponse:
    settings = get_settings()
    text = request.requirement_text
    if not text and request.requirement_id:
        text = read_requirement(request.requirement_id, settings)
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Provide requirement_text, or a requirement_id that exists in requirements/.",
        )
    return run_shortlist(text, requirement_id=request.requirement_id, settings=settings)


@app.post("/inbox", response_model=InboxDecision)
def inbox(request: InboxMessageRequest) -> InboxDecision:
    if not request.body.strip() and not request.subject.strip():
        raise HTTPException(status_code=400, detail="Provide a non-empty subject or body.")
    return run_inbox(request)
