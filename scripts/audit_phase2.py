"""End-to-end Phase 2 audit for the shortlist agent.

Runs the full Phase 1 mock pipeline to populate profiles, then exercises the
shortlist agent on ALL 8 requirement files in MOCK_LLM mode (through the FastAPI
surface) plus, when a real key is present, a live Gemini run on the 4 labelled
requirements. Checks the Phase 2 guarantees and prints `PHASE 2 AUDIT: PASS`.

Exit code is non-zero on any failed assertion.
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="antbox_p2_"))

from dotenv import dotenv_values  # noqa: E402

REAL_KEY = (dotenv_values(ROOT / ".env").get("GEMINI_API_KEY") or "").strip()

os.environ["DATA_DIR"] = str(ROOT)
os.environ["CACHE_DIR"] = str(TMP / "cache")
os.environ["DB_PATH"] = str(TMP / "audit_p2.duckdb")
os.environ["MOCK_LLM"] = "true"
os.environ["GEMINI_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import (  # noqa: E402
    init_db,
    list_traces,
    query_eligible_pool,
)
from app.deterministic import verify_span  # noqa: E402
from app.main import app  # noqa: E402
from app.requirement import (  # noqa: E402
    read_requirement,
)
from app.resume_pipeline import run_all  # noqa: E402
from app.shortlist_agent import run_shortlist  # noqa: E402

get_settings.cache_clear()
SETTINGS = get_settings()

REQUIREMENTS = [f"REQ-{n:02d}" for n in range(1, 9)]
LABELLED = ["REQ-01", "REQ-02", "REQ-03", "REQ-05"]

# Batch / CGPA / city / available-by read from each labelled requirement text.
LABEL_EXPECT = {
    "REQ-01": {"batches": {2028}, "min_cgpa": 7.5, "city": None, "by": "2027-01-11"},
    "REQ-02": {"batches": {2028}, "min_cgpa": 7.5, "city": {"bhubaneswar", "cuttack"}, "by": "2027-01-18"},
    "REQ-03": {"batches": {2027, 2028}, "min_cgpa": 7.0, "city": None, "by": "2027-01-18"},
    "REQ-05": {"batches": {2028}, "min_cgpa": 7.0, "city": {"bhubaneswar", "cuttack"}, "by": "2027-01-04"},
}

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def _sprints() -> dict[str, dict[str, str]]:
    with (ROOT / "sprints.csv").open(encoding="utf-8", newline="") as fh:
        return {r["candidate_id"]: r for r in csv.DictReader(fh)}


def _labels() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with (ROOT / "labels" / "dev" / "shortlists.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["requirement_id"], []).append(row["candidate_id"])
    return out


def _reason_source(cid: str, source: str, sprints: dict[str, dict[str, str]]) -> str:
    if source == "sprint_notes":
        return sprints.get(cid, {}).get("reviewer_note", "")
    return (ROOT / "resumes" / f"{cid}.txt").read_text(encoding="utf-8", errors="replace")


def prepare(conn) -> None:
    cand_n = conn.execute("SELECT count(*) FROM candidates").fetchone()[0]
    check(cand_n == 300, f"candidates rows {cand_n} != 300")
    run_all(settings=SETTINGS, conn=conn)
    prof_n = conn.execute("SELECT count(*) FROM resume_profiles").fetchone()[0]
    check(prof_n == 300, f"profiles {prof_n} != 300")


def api_checks() -> dict:
    client = TestClient(app)
    health = client.get("/health")
    check(health.status_code == 200, f"/health status {health.status_code}")
    body = health.json()
    check(body["status"] == "ok", "health status != ok")
    check(body["candidates_count"] == 300, f"health candidates {body['candidates_count']} != 300")
    check(body["profiles_count"] == 300, f"health profiles {body['profiles_count']} != 300")
    check(body["llm_mode"] == "mock", f"health llm_mode {body['llm_mode']} != mock")

    ok = client.post("/shortlist", json={"requirement_id": "REQ-01"})
    check(ok.status_code == 200, f"POST /shortlist status {ok.status_code}")
    payload = ok.json()
    check(payload["status"] == "shortlist_ready", "REQ-01 not shortlist_ready via API")
    check(1 <= len(payload["shortlist"]) <= 10, "REQ-01 shortlist size out of range")

    missing = client.post("/shortlist", json={})
    check(missing.status_code == 400, f"empty request status {missing.status_code} != 400")

    return {
        "api_health": f"{body['candidates_count']}/{body['profiles_count']}",
        "api_shortlist_reason_count": len(payload["shortlist"]),
    }


def mock_requirements() -> dict:
    conn = init_db(settings=SETTINGS)
    sprints = _sprints()
    labels = _labels()
    results = {}
    total_reasons = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0
    eligibility_violations = 0
    ungrounded = 0
    review_blocked_labels: dict[str, list[str]] = {}
    overlaps: dict[str, int] = {}

    for req_id in REQUIREMENTS:
        text = read_requirement(req_id, SETTINGS)
        check(text is not None, f"{req_id}: requirement file missing")
        if text is None:
            continue
        response = run_shortlist(text, requirement_id=req_id, settings=SETTINGS, conn=conn)
        results[req_id] = response
        total_tokens += response.trace.total_input_tokens + response.trace.total_output_tokens
        total_cost += response.trace.total_cost_usd
        total_latency += response.trace.total_latency_ms

        if response.status == "clarification_needed":
            check(
                bool(response.clarifying_question),
                f"{req_id}: clarification_needed without a question",
            )
            check(
                response.shortlist == [],
                f"{req_id}: clarification_needed must return an empty shortlist",
            )
            check(
                response.trace.clarification_triggered,
                f"{req_id}: clarification not recorded in trace",
            )
            check(
                response.parsed_requirement.has_contradiction
                or response.parsed_requirement.missing_critical_info,
                f"{req_id}: clarification without a contradiction/missing flag",
            )
            continue

        pool = {row["candidate_id"] for row in query_eligible_pool(conn, response.parsed_requirement)}
        ids = [candidate.candidate_id for candidate in response.shortlist]
        check(len(ids) == len(set(ids)), f"{req_id}: duplicate ids in shortlist")
        check(
            [candidate.rank for candidate in response.shortlist] == list(range(1, len(ids) + 1)),
            f"{req_id}: ranks are not 1..N",
        )
        for candidate in response.shortlist:
            # eligibility lock
            if candidate.candidate_id not in pool:
                eligibility_violations += 1
                check(False, f"{req_id}: {candidate.candidate_id} shortlisted but not hard-eligible")
            check(bool(candidate.reasons), f"{req_id}: {candidate.candidate_id} has no reason")
            for reason in candidate.reasons:
                total_reasons += 1
                source_text = _reason_source(candidate.candidate_id, reason.source, sprints)
                if not verify_span(reason.span, source_text):
                    ungrounded += 1
                    check(
                        False,
                        f"{req_id}: ungrounded reason span for {candidate.candidate_id}",
                    )

        # label diagnostics for the 4 labelled requirements
        if req_id in LABELLED:
            expected = LABEL_EXPECT[req_id]
            label_ids = labels.get(req_id, [])
            overlap = len(set(ids) & set(label_ids))
            blocked = [cid for cid in label_ids if cid not in pool]
            review_blocked_labels[req_id] = blocked
            overlaps[req_id] = overlap
            # every shortlisted id must satisfy the label hard criteria
            for cid in ids:
                row = conn.execute(
                    "SELECT batch, cgpa, city, available_from FROM candidates "
                    "WHERE candidate_id = ?",
                    [cid],
                ).fetchone()
                eff = conn.execute(
                    "SELECT LEAST(CAST(c.cgpa AS DOUBLE), COALESCE("
                    "TRY_CAST(json_extract_string(r.profile_json, '$.stated_cgpa') AS DOUBLE), "
                    "CAST(c.cgpa AS DOUBLE))) FROM candidates c JOIN resume_profiles r "
                    "ON r.candidate_id = c.candidate_id WHERE c.candidate_id = ?",
                    [cid],
                ).fetchone()[0]
                bad = []
                if expected["batches"] and int(row[0]) not in expected["batches"]:
                    bad.append("batch")
                if eff is not None and eff < expected["min_cgpa"]:
                    bad.append("cgpa")
                if expected["city"] and str(row[2]).lower() not in expected["city"]:
                    bad.append("city")
                if expected["by"] and str(row[3]) > expected["by"]:
                    bad.append("avail")
                if bad:
                    eligibility_violations += 1
                    check(False, f"{req_id}: {cid} violates {bad}")

    check(total_reasons > 0, "no reasons produced at all")
    check(ungrounded == 0, f"{ungrounded} ungrounded reason spans")
    check(eligibility_violations == 0, f"{eligibility_violations} eligibility violations")

    traces = list_traces(conn)
    check(len(traces) == len(REQUIREMENTS), f"{len(traces)} traces stored != {len(REQUIREMENTS)}")
    trace_log = ROOT / "logs" / "traces.jsonl"
    check(trace_log.is_file(), "logs/traces.jsonl not written")

    return {
        "results": results,
        "total_reasons": total_reasons,
        "ungrounded": ungrounded,
        "eligibility_violations": eligibility_violations,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 8),
        "total_latency_ms": round(total_latency, 3),
        "traces": len(traces),
        "review_blocked_labels": review_blocked_labels,
        "overlaps": overlaps,
    }


def live_requirements() -> dict:
    if not REAL_KEY or REAL_KEY == "your_key_here":
        return {"status": "skipped", "detail": "no real GEMINI_API_KEY in .env"}

    os.environ["GEMINI_API_KEY"] = REAL_KEY
    os.environ["MOCK_LLM"] = "false"
    get_settings.cache_clear()
    live = get_settings()
    conn = init_db(settings=live)
    sprints = _sprints()
    labels = _labels()

    ok_reqs = 0
    live_reasons = 0
    live_ungrounded = 0
    live_violations = 0
    live_tokens = 0
    live_cost = 0.0
    live_latency = 0.0
    errors: list[str] = []
    overlaps: dict[str, int] = {}

    for req_id in LABELLED:
        text = read_requirement(req_id, live)
        try:
            response = run_shortlist(text, requirement_id=req_id, settings=live, conn=conn)
        except Exception as exc:  # noqa: BLE001 - record, do not crash the audit
            errors.append(f"{req_id}: {exc!r}")
            time.sleep(2)
            continue
        live_tokens += response.trace.total_input_tokens + response.trace.total_output_tokens
        live_cost += response.trace.total_cost_usd
        live_latency += response.trace.total_latency_ms
        if response.status != "shortlist_ready":
            errors.append(f"{req_id}: status={response.status}")
            time.sleep(2)
            continue
        ok_reqs += 1
        pool = {row["candidate_id"] for row in query_eligible_pool(conn, response.parsed_requirement)}
        ids = [candidate.candidate_id for candidate in response.shortlist]
        overlaps[req_id] = len(set(ids) & set(labels.get(req_id, [])))
        for candidate in response.shortlist:
            if candidate.candidate_id not in pool:
                live_violations += 1
            for reason in candidate.reasons:
                live_reasons += 1
                source_text = _reason_source(candidate.candidate_id, reason.source, sprints)
                if not verify_span(reason.span, source_text):
                    live_ungrounded += 1
        time.sleep(2)

    os.environ["GEMINI_API_KEY"] = ""
    os.environ["MOCK_LLM"] = "true"
    get_settings.cache_clear()

    check(ok_reqs == len(LABELLED), f"live: only {ok_reqs}/{len(LABELLED)} requirements ranked")
    check(live_violations == 0, f"live: {live_violations} eligibility violations")
    check(live_ungrounded == 0, f"live: {live_ungrounded} ungrounded live spans")

    grounded_pct = (
        round(100.0 * (live_reasons - live_ungrounded) / live_reasons, 2) if live_reasons else 0.0
    )
    return {
        "status": "ran",
        "reqs_ok": f"{ok_reqs}/{len(LABELLED)}",
        "live_reasons": live_reasons,
        "groundedness_pct": grounded_pct,
        "eligibility_violations": live_violations,
        "tokens": live_tokens,
        "cost_usd": round(live_cost, 6),
        "latency_ms": round(live_latency, 1),
        "overlaps": overlaps,
        "errors": errors,
    }


def main() -> int:
    conn = init_db(settings=SETTINGS)
    print("=" * 60)
    print("PHASE 2 AUDIT - SETUP")
    print("=" * 60)
    prepare(conn)
    mock = mock_requirements()
    api = api_checks()

    print("requirement  status                 pool  review  dropped  shortlist  overlap")
    for req_id in REQUIREMENTS:
        response = mock["results"][req_id]
        overlap = mock["overlaps"].get(req_id, "")
        print(
            f"{req_id:11}  {response.status:20} "
            f"{response.trace.eligible_pool_count:5} "
            f"{response.trace.filtered_out_review_count:6} "
            f"{response.trace.dropped_ungrounded_reasons_count:7} "
            f"{len(response.shortlist):9}  {overlap}"
        )

    print("-" * 60)
    print(f"{'api_health':28} {api['api_health']}")
    print(f"{'mock_reasons':28} {mock['total_reasons']}")
    print(f"{'mock_ungrounded':28} {mock['ungrounded']}")
    print(f"{'mock_elig_violations':28} {mock['eligibility_violations']}")
    print(f"{'mock_tokens':28} {mock['total_tokens']}")
    print(f"{'mock_latency_ms':28} {mock['total_latency_ms']}")
    print(f"{'mock_cost_usd':28} {mock['total_cost_usd']}")
    print(f"{'mock_traces':28} {mock['traces']}")
    print("labelled candidates held back by needs_review:")
    for req_id, blocked in mock["review_blocked_labels"].items():
        print(f"  {req_id}: {blocked}")

    live = live_requirements()
    print("-" * 60)
    if live["status"] == "ran":
        print(f"{'live_reqs_ok':28} {live['reqs_ok']}")
        print(f"{'live_reasons':28} {live['live_reasons']}")
        print(f"{'live_groundedness_pct':28} {live['groundedness_pct']}")
        print(f"{'live_elig_violations':28} {live['eligibility_violations']}")
        print(f"{'live_tokens':28} {live['tokens']}")
        print(f"{'live_latency_ms':28} {live['latency_ms']}")
        print(f"{'live_cost_usd':28} {live['cost_usd']}")
        print(f"{'live_overlaps':28} {live['overlaps']}")
        if live["errors"]:
            print(f"{'live_errors':28} {live['errors']}")
    else:
        print(f"{'live':28} skipped ({live.get('detail', '')})")
    print("=" * 60)

    if failures:
        print("PHASE 2 AUDIT: FAIL")
        for message in failures:
            print(f"  - {message}")
        return 1
    print("PHASE 2 AUDIT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
