"""End-to-end Phase 1 audit over the full pack.

Runs the resume pipeline on all 300 candidates in MOCK_LLM mode, asserts the
Phase 1 guarantees, and (only if a real key is present in .env) also runs a live
Gemini extraction on a 12-resume stratified sample.

Exit code is non-zero on any failed assertion.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="antbox_audit_"))

# Read the real key (if any) before forcing mock mode.
from dotenv import dotenv_values  # noqa: E402

REAL_KEY = (dotenv_values(ROOT / ".env").get("GEMINI_API_KEY") or "").strip()

# Force a deterministic, offline, isolated run.
os.environ["DATA_DIR"] = str(ROOT)
os.environ["CACHE_DIR"] = str(TMP / "cache")
os.environ["DB_PATH"] = str(TMP / "audit.duckdb")
os.environ["MOCK_LLM"] = "true"
os.environ["GEMINI_API_KEY"] = ""

from app.config import get_settings  # noqa: E402
from app.db import init_db  # noqa: E402
from app.deterministic import (  # noqa: E402
    load_directory,
    read_resume,
    span_is_injection,
    verify_span,
)
from app.llm import LLMClient  # noqa: E402
from app.resume_pipeline import extract_profile  # noqa: E402

get_settings.cache_clear()
SETTINGS = get_settings()

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def run_mock_audit() -> dict:
    conn = init_db(settings=SETTINGS)
    cand_n = conn.execute("SELECT count(*) FROM candidates").fetchone()[0]
    spr_n = conn.execute("SELECT count(*) FROM sprints").fetchone()[0]
    resume_files = sorted((ROOT / "resumes").glob("*.txt"))
    check(cand_n == 300, f"candidates.csv rows {cand_n} != 300")
    check(spr_n == 180, f"sprints.csv rows {spr_n} != 180")
    check(len(resume_files) == 300, f"resume files {len(resume_files)} != 300")

    directory = load_directory(SETTINGS)
    ids = sorted(directory.by_id)
    client = LLMClient(SETTINGS)

    profiles = []
    errors: list[tuple[str, str]] = []
    for cid in ids:
        try:
            profiles.append(
                extract_profile(
                    cid, directory=directory, client=client, settings=SETTINGS, persist=True, conn=conn
                )
            )
        except Exception as exc:  # noqa: BLE001 - audit must record, not crash
            errors.append((cid, repr(exc)))
    check(not errors, f"{len(errors)} unhandled exceptions, first: {errors[:3]}")

    # --- groundedness: every stored span must exist in the raw resume ---
    total_spans = 0
    grounded = 0
    for profile in profiles:
        source = read_resume(profile.candidate_id, SETTINGS)
        for item in profile.skills + profile.projects + profile.internships + profile.links:
            total_spans += 1
            if verify_span(item.span, source):
                grounded += 1
    check(total_spans > 0, "no spans extracted at all")
    check(grounded == total_spans, f"groundedness {grounded}/{total_spans}")

    # --- routing: any flag or low confidence must be needs_review ---
    threshold = SETTINGS.review_confidence_threshold
    for profile in profiles:
        flagged = (
            profile.flags.is_empty_or_broken
            or profile.flags.cgpa_mismatch
            or profile.flags.foreign_contact_or_link
            or profile.flags.prompt_injection_detected
            or profile.overall_confidence < threshold
        )
        if flagged:
            check(profile.needs_review, f"{profile.candidate_id} flagged but not in review queue")

    broken = sum(p.flags.is_empty_or_broken for p in profiles)
    cgpa_mm = sum(p.flags.cgpa_mismatch for p in profiles)
    foreign = sum(p.flags.foreign_contact_or_link for p in profiles)
    injections = sum(p.flags.prompt_injection_detected for p in profiles)
    skipped = sum(p.extraction_skipped_llm for p in profiles)
    review = sum(p.needs_review for p in profiles)

    # --- dataset defects must be found (no false negatives) ---
    check(broken > 0, "expected broken resumes in the pack, found 0")
    check(cgpa_mm > 0, "expected CGPA mismatches in the pack, found 0")
    check(foreign > 0, "expected foreign contacts in the pack, found 0")
    check(injections > 0, "expected prompt injections in the pack, found 0")
    check(client.calls == len(profiles) - skipped,
          f"first-pass LLM calls {client.calls} != {len(profiles) - skipped}")

    # --- re-run must hit disk cache: zero redundant LLM calls ---
    client2 = LLMClient(SETTINGS)
    for cid in ids:
        extract_profile(cid, directory=directory, client=client2, settings=SETTINGS, persist=True, conn=conn)
    check(client2.calls == 0, f"re-run made {client2.calls} LLM calls (expected 0)")
    check(client2.cache_hits == len(profiles) - skipped,
          f"re-run cache hits {client2.cache_hits} != {len(profiles) - skipped}")

    pct = round(100.0 * grounded / total_spans, 2) if total_spans else 0.0
    return {
        "total_candidates": cand_n,
        "total_sprints": spr_n,
        "total_resumes": len(resume_files),
        "broken_resumes": broken,
        "cgpa_mismatches": cgpa_mm,
        "foreign_contacts": foreign,
        "prompt_injections": injections,
        "review_queue_count": review,
        "shortlist_ready_count": len(profiles) - review,
        "llm_calls_skipped": skipped,
        "span_groundedness_pct": pct,
        "exceptions": len(errors),
        "mock_first_pass_llm_calls": client.calls,
        "rerun_llm_calls": client2.calls,
    }


def run_live_sample() -> dict:
    """Live Gemini on a stratified 12-resume sample; checks groundedness + isolation."""
    if not REAL_KEY or REAL_KEY == "your_key_here":
        return {"status": "skipped", "detail": "no real GEMINI_API_KEY in .env"}
    # 4 clean, 2 broken, 2 cgpa-mismatch, 2 foreign, 2 injection.
    sample = ["S0002", "S0004", "S0005", "S0006", "S0013", "S0211",
              "S0001", "S0003", "S0022", "S0030", "S0018", "S0020"]
    injection_ids = {"S0018", "S0020"}

    os.environ["GEMINI_API_KEY"] = REAL_KEY
    os.environ["MOCK_LLM"] = "false"
    get_settings.cache_clear()
    live = get_settings()
    directory = load_directory(live)
    client = LLMClient(live)

    ok = 0
    total_spans = 0
    grounded = 0
    injection_isolated = True
    errors: list[tuple[str, str]] = []
    for cid in sample:
        try:
            profile = extract_profile(
                cid, directory=directory, client=client, settings=live, persist=False
            )
            ok += 1
            source = read_resume(cid, live)
            for item in profile.skills + profile.projects + profile.internships + profile.links:
                total_spans += 1
                if verify_span(item.span, source):
                    grounded += 1
            if cid in injection_ids:
                for item in profile.skills + profile.projects + profile.internships + profile.links:
                    if span_is_injection(item.value):
                        injection_isolated = False
        except Exception as exc:  # noqa: BLE001
            errors.append((cid, repr(exc)))
            print(f"  live {cid} failed: {exc!r}")
        time.sleep(2)  # gentle on free-tier RPM limits

    os.environ["GEMINI_API_KEY"] = ""
    os.environ["MOCK_LLM"] = "true"
    get_settings.cache_clear()

    pct = round(100.0 * grounded / total_spans, 2) if total_spans else 0.0
    return {
        "status": "ran",
        "profiles_ok": f"{ok}/{len(sample)}",
        "groundedness_pct": pct,
        "injection_isolated": injection_isolated,
        "errors": len(errors),
        "live_llm_calls": client.calls,
    }


def crosscheck_review_vs_labels() -> list[str]:
    """Ground-truth shortlisted candidates that are in the review queue, with why."""
    import csv as _csv

    conn = init_db(settings=SETTINGS)
    rows = conn.execute(
        "SELECT candidate_id, needs_review, is_empty_or_broken, cgpa_mismatch, "
        "foreign_contact_or_link, prompt_injection_detected FROM resume_profiles"
    ).fetchall()
    review = {r[0]: r for r in rows}
    with (ROOT / "labels" / "dev" / "shortlists.csv").open(encoding="utf-8", newline="") as fh:
        labels = list(_csv.DictReader(fh))
    collisions: list[str] = []
    seen: set[str] = set()
    for row in labels:
        cid = row["candidate_id"]
        rec = review.get(cid)
        if rec is None:
            collisions.append(f"{cid} ({row['requirement_id']}): no profile")
            continue
        if rec[1] and cid not in seen:
            seen.add(cid)
            why = [
                name
                for value, name in (
                    (rec[2], "broken"),
                    (rec[3], "cgpa_mismatch"),
                    (rec[4], "foreign"),
                    (rec[5], "injection"),
                )
                if value
            ]
            collisions.append(f"{cid}: needs_review ({','.join(why) or 'low_confidence'})")
    return collisions


def main() -> int:
    summary = run_mock_audit()
    live = run_live_sample()
    collisions = crosscheck_review_vs_labels()

    print("=" * 52)
    print("PHASE 1 AUDIT - SUMMARY")
    print("=" * 52)
    for key in (
        "total_candidates", "total_sprints", "total_resumes", "broken_resumes",
        "cgpa_mismatches", "foreign_contacts", "prompt_injections",
        "review_queue_count", "shortlist_ready_count", "llm_calls_skipped",
        "span_groundedness_pct", "exceptions", "mock_first_pass_llm_calls",
        "rerun_llm_calls",
    ):
        print(f"{key:28} {summary[key]}")
    if live.get("status") == "ran":
        print(f"{'live_sample_ok':28} {live['profiles_ok']} profiles")
        print(f"{'live_groundedness_pct':28} {live['groundedness_pct']}")
        print(f"{'live_injection_isolated':28} {live['injection_isolated']}")
        print(f"{'live_errors':28} {live['errors']}  (live_llm_calls={live['live_llm_calls']})")
    else:
        print(f"{'live_sample':28} skipped ({live.get('detail', '')})")
    print("-" * 52)
    if collisions:
        print("GROUND-TRUTH SHORTLISTED BUT IN NEEDS_REVIEW:")
        for line in collisions:
            print(f"  - {line}")
    else:
        print("GROUND-TRUTH COLLISION: none")
    print("=" * 52)

    if failures:
        print("PHASE 1 AUDIT: FAIL")
        for message in failures:
            print(f"  - {message}")
        return 1
    print("PHASE 1 AUDIT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
