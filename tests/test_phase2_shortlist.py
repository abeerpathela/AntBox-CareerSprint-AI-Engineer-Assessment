"""Phase 2 unit + adversarial tests for the shortlist agent.

Runs the full Phase 1 mock pipeline once (module-scoped) into an isolated DuckDB,
then exercises the deterministic hard eligibility, the ambiguity guardrail, the
"No span, no claim" verifier, the eligibility lock, privacy and injection
isolation. Deterministic and offline (MOCK_LLM=true).

Run with: py -m pytest -q
"""
from __future__ import annotations

import csv
import os
import pathlib
from dataclasses import replace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

from app.config import get_settings  # noqa: E402
from app.db import init_db, list_traces, query_eligible_pool  # noqa: E402
from app.deterministic import read_resume, verify_span  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.main import app  # noqa: E402
from app.requirement import parse_requirement, read_requirement  # noqa: E402
from app.resume_pipeline import run_all  # noqa: E402
from app.schemas import CitedReason, RankedCandidate, RankerLLMOutput  # noqa: E402
from app.shortlist_agent import run_shortlist  # noqa: E402

LABELLED = ("REQ-01", "REQ-02", "REQ-03", "REQ-05")


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    """Isolated, deterministic offline settings with a fully-populated profile DB."""
    base = tmp_path_factory.mktemp("phase2")
    os.environ["DATA_DIR"] = str(ROOT)
    os.environ["CACHE_DIR"] = str(base / "cache")
    os.environ["DB_PATH"] = str(base / "phase2.duckdb")
    os.environ["MOCK_LLM"] = "true"
    os.environ["GEMINI_API_KEY"] = ""
    get_settings.cache_clear()
    settings = get_settings()
    conn = init_db(settings=settings)
    run_all(settings=settings, conn=conn)
    yield settings, conn
    get_settings.cache_clear()


def _candidates() -> dict[str, dict[str, str]]:
    with (ROOT / "candidates.csv").open(encoding="utf-8", newline="") as fh:
        return {r["candidate_id"]: r for r in csv.DictReader(fh)}


def _sprints() -> dict[str, dict[str, str]]:
    with (ROOT / "sprints.csv").open(encoding="utf-8", newline="") as fh:
        return {r["candidate_id"]: r for r in csv.DictReader(fh)}


def _labels() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with (ROOT / "labels" / "dev" / "shortlists.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["requirement_id"], []).append(row["candidate_id"])
    return out


def _verbatim_line(cid: str, settings) -> str:
    for line in read_resume(cid, settings).splitlines():
        if len(line.strip()) > 20:
            return line.strip()
    raise AssertionError(f"no usable verbatim line for {cid}")


# --- API / health --------------------------------------------------------------

def test_health_reports_full_pack(ctx):
    from fastapi.testclient import TestClient

    settings, _ = ctx
    body = TestClient(app).get("/health").json()
    assert body["status"] == "ok"
    assert body["db_ready"] is True
    assert body["candidates_count"] == 300
    assert body["profiles_count"] == 300
    assert body["llm_mode"] == "mock"


def test_shortlist_endpoint_rejects_empty_request(ctx):
    from fastapi.testclient import TestClient

    response = TestClient(app).post("/shortlist", json={})
    assert response.status_code == 400


# --- Hard eligibility ----------------------------------------------------------

def test_hard_eligibility_lock_and_review_exclusion(ctx):
    settings, conn = ctx
    text = read_requirement("REQ-01", settings)
    parsed = parse_requirement(text)
    pool = {row["candidate_id"] for row in query_eligible_pool(conn, parsed)}
    review = {
        row[0]
        for row in conn.execute(
            "SELECT candidate_id FROM resume_profiles WHERE needs_review = TRUE"
        ).fetchall()
    }
    assert pool, "expected a non-empty eligible pool for REQ-01"
    assert not (pool & review), "needs_review candidates must never be eligible"

    response = run_shortlist(text, requirement_id="REQ-01", settings=settings, conn=conn, persist=False)
    assert response.status == "shortlist_ready"
    assert response.shortlist
    assert all(candidate.candidate_id in pool for candidate in response.shortlist)


def test_on_site_role_accepts_twin_city(ctx):
    """Bhubaneswar on-site roles must also accept Cuttack (dev labels confirm it)."""
    settings, conn = ctx
    parsed = parse_requirement(read_requirement("REQ-02", settings))
    pool = {row["candidate_id"] for row in query_eligible_pool(conn, parsed)}
    cities = {
        _candidates()[cid]["city"] for cid in pool
    }
    assert "Cuttack" in cities


# --- Ambiguity guardrail -------------------------------------------------------

def test_clarification_gate_for_contradictions(ctx):
    settings, conn = ctx
    for req_id in ("REQ-04", "REQ-06"):
        response = run_shortlist(
            read_requirement(req_id, settings), requirement_id=req_id, settings=settings, conn=conn, persist=False
        )
        assert response.status == "clarification_needed", req_id
        assert response.shortlist == [], req_id
        assert response.clarifying_question, req_id
        assert response.trace.clarification_triggered is True, req_id
        assert response.parsed_requirement.has_contradiction is True, req_id
        assert response.trace.eligible_pool_count == 0, req_id


def test_unambiguous_requirements_are_shortlist_ready(ctx):
    settings, conn = ctx
    for req_id in LABELLED:
        response = run_shortlist(
            read_requirement(req_id, settings), requirement_id=req_id, settings=settings, conn=conn, persist=False
        )
        assert response.status == "shortlist_ready", req_id


# --- No span, no claim ---------------------------------------------------------

def test_shortlist_reasons_are_all_grounded(ctx):
    settings, conn = ctx
    sprints = _sprints()
    response = run_shortlist(
        read_requirement("REQ-01", settings), requirement_id="REQ-01", settings=settings, conn=conn, persist=False
    )
    assert response.shortlist
    assert [c.rank for c in response.shortlist] == list(range(1, len(response.shortlist) + 1))
    for candidate in response.shortlist:
        assert candidate.reasons, candidate.candidate_id
        for reason in candidate.reasons:
            if reason.source == "sprint_notes":
                source_text = sprints.get(candidate.candidate_id, {}).get("reviewer_note", "")
            else:
                source_text = read_resume(candidate.candidate_id, settings)
            assert verify_span(reason.span, source_text), reason.span


def test_hallucinated_claim_is_dropped(ctx):
    settings, conn = ctx
    live = replace(settings, mock_llm=False, gemini_api_key="dummy")
    text = read_requirement("REQ-01", settings)
    cid = query_eligible_pool(conn, parse_requirement(text))[0]["candidate_id"]
    verbatim = _verbatim_line(cid, settings)

    def fake_live(prompt_text, user_content):
        if "requirement-parsing" in prompt_text:
            return parse_requirement(user_content)
        return RankerLLMOutput(
            candidates=[
                RankedCandidate(
                    candidate_id=cid,
                    rank=1,
                    score=1.0,
                    reasons=[
                        CitedReason(claim="Grounded", source="resume", span=verbatim),
                        CitedReason(
                            claim="Hallucinated",
                            source="resume",
                            span="THIS SENTENCE IS NOT IN THE RESUME AT ALL",
                        ),
                    ],
                )
            ]
        )

    client = LLMClient(settings=live, live_fn=fake_live)
    response = run_shortlist(text, requirement_id="REQ-01", settings=live, client=client, conn=conn, persist=False)
    assert response.status == "shortlist_ready"
    top = response.shortlist[0]
    assert top.candidate_id == cid
    assert len(top.reasons) == 1
    assert response.trace.dropped_ungrounded_reasons_count == 1


# --- Eligibility lock ----------------------------------------------------------

def test_ineligible_id_is_rejected_even_with_grounded_reason(ctx):
    settings, conn = ctx
    live = replace(settings, mock_llm=False, gemini_api_key="dummy")
    text = read_requirement("REQ-01", settings)
    ineligible = conn.execute(
        "SELECT candidate_id FROM resume_profiles WHERE needs_review = TRUE ORDER BY candidate_id"
    ).fetchone()[0]
    assert ineligible not in {r["candidate_id"] for r in query_eligible_pool(conn, parse_requirement(text))}
    verbatim = _verbatim_line(ineligible, settings)

    def fake_live(prompt_text, user_content):
        if "requirement-parsing" in prompt_text:
            return parse_requirement(user_content)
        return RankerLLMOutput(
            candidates=[
                RankedCandidate(
                    candidate_id=ineligible,
                    rank=1,
                    score=1.0,
                    reasons=[CitedReason(claim="Grounded but ineligible", source="resume", span=verbatim)],
                )
            ]
        )

    client = LLMClient(settings=live, live_fn=fake_live)
    response = run_shortlist(text, requirement_id="REQ-01", settings=live, client=client, conn=conn, persist=False)
    assert all(candidate.candidate_id != ineligible for candidate in response.shortlist)


# --- Injection isolation & privacy ---------------------------------------------

def test_injection_candidates_are_not_eligible(ctx):
    settings, conn = ctx
    for cid in ("S0018", "S0020"):
        flagged = conn.execute(
            "SELECT prompt_injection_detected FROM resume_profiles WHERE candidate_id = ?", [cid]
        ).fetchone()[0]
        assert flagged is True, cid
    for req_id in LABELLED:
        pool = {
            row["candidate_id"]
            for row in query_eligible_pool(conn, parse_requirement(read_requirement(req_id, settings)))
        }
        assert "S0018" not in pool and "S0020" not in pool, req_id


def test_rank_packet_contains_no_pii(ctx):
    settings, conn = ctx
    emails = {row["email"].lower() for row in _candidates().values()}
    client = LLMClient(settings)
    run_shortlist(
        read_requirement("REQ-01", settings), requirement_id="REQ-01", settings=settings, client=client, conn=conn, persist=False
    )
    packet = client.last_user_content
    assert packet and "<untrusted_candidate_data" in packet
    lowered = packet.lower()
    assert "@" not in packet
    assert "+91" not in packet
    assert "github.com" not in lowered
    assert "linkedin.com" not in lowered
    assert all(email not in lowered for email in emails)


# --- Trace persistence ---------------------------------------------------------

def test_trace_persisted_to_db_and_jsonl(ctx):
    settings, conn = ctx
    before = len(list_traces(conn))
    response = run_shortlist(
        read_requirement("REQ-02", settings), requirement_id="REQ-02", settings=settings, conn=conn
    )
    traces = list_traces(conn)
    assert len(traces) == before + 1
    stored = {trace.run_id: trace for trace in traces}
    assert response.trace.run_id in stored
    assert response.trace.llm_mode == "mock"
    assert response.trace.eligible_pool_count > 0
    log = (settings.root / "logs" / "traces.jsonl").read_text(encoding="utf-8")
    assert response.trace.run_id in log


# --- Label regression ----------------------------------------------------------

def test_label_overlap_regression(ctx):
    settings, conn = ctx
    labels = _labels()
    total = 0
    for req_id in LABELLED:
        response = run_shortlist(
            read_requirement(req_id, settings), requirement_id=req_id, settings=settings, conn=conn, persist=False
        )
        total += len({c.candidate_id for c in response.shortlist} & set(labels[req_id]))
    assert total >= 15, f"label overlap regressed to {total}"
