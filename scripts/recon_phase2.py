"""Phase 2 recon: census the requirement files and reverse-engineer the dev-label rules.

Read-only. Prints the shape/format/constraints of every file in requirements/ and
joins labels/dev/shortlists.csv with candidates.csv + sprints.csv to confirm the
exact hard-eligibility behaviour for REQ-01, REQ-02, REQ-03 and REQ-05.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.deterministic import (  # noqa: E402
    load_directory,
    parse_stated_cgpa,
    read_resume,
    run_deterministic_checks,
)
from app.schemas import ResumeProfile  # noqa: E402  (typing only)

# Requirement files: id -> (inferred batch years, min_cgpa, onsite_city|None, available_by ISO).
# Values are what we read out of each file; the recon below validates them against the labels.
REQ_META: dict[str, dict] = {
    "REQ-01": {"batches": {2028}, "min_cgpa": 7.5, "city": None, "by": "2027-01-11"},
    "REQ-02": {"batches": {2028}, "min_cgpa": 7.5, "city": "Bhubaneswar", "by": "2027-01-18"},
    "REQ-03": {"batches": {2027, 2028}, "min_cgpa": 7.0, "city": None, "by": "2027-01-18"},
    "REQ-05": {"batches": {2028}, "min_cgpa": 7.0, "city": "Bhubaneswar", "by": "2027-01-04"},
}


def _read_candidates() -> dict[str, dict[str, str]]:
    with (ROOT / "candidates.csv").open(encoding="utf-8", newline="") as fh:
        return {r["candidate_id"]: r for r in csv.DictReader(fh)}


def _read_sprints() -> dict[str, dict[str, str]]:
    with (ROOT / "sprints.csv").open(encoding="utf-8", newline="") as fh:
        return {r["candidate_id"]: r for r in csv.DictReader(fh)}


def _read_labels() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with (ROOT / "labels" / "dev" / "shortlists.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["requirement_id"], []).append(r["candidate_id"])
    return out


def req_file_census() -> None:
    print("=" * 72)
    print("REQUIREMENTS/ CENSUS")
    print("=" * 72)
    for path in sorted((ROOT / "requirements").iterdir()):
        text = path.read_text(encoding="utf-8")
        fmt = path.suffix.lstrip(".") or "txt"
        print(f"{path.name:32} size={len(text):5}B  format={fmt:16} lines={text.count(chr(10)) + 1}")


def label_rule_check() -> None:
    settings = get_settings()
    directory = load_directory(settings)
    candidates = _read_candidates()
    sprints = _read_sprints()
    labels = _read_labels()

    print()
    print("=" * 72)
    print("DEV-LABEL HARD-ELIGIBILITY REVERSE-ENGINEERING")
    print("=" * 72)
    for req_id in ("REQ-01", "REQ-02", "REQ-03", "REQ-05"):
        meta = REQ_META[req_id]
        ids = labels[req_id]
        print(f"\n{req_id}: batches={sorted(meta['batches'])} min_cgpa={meta['min_cgpa']} "
              f"city={meta['city']} available_by<={meta['by']}  ({len(ids)} labelled)")
        violations = 0
        no_sprint = 0
        flags_present = {"broken": 0, "cgpa_mismatch": 0, "foreign": 0, "injection": 0}
        for cid in ids:
            row = candidates[cid]
            resume = read_resume(cid, settings)
            flags = run_deterministic_checks(resume, row, directory, settings)
            resume_cgpa, _ = parse_stated_cgpa(resume)
            form_cgpa = float(row["cgpa"])
            effective = min(form_cgpa, resume_cgpa) if resume_cgpa is not None else form_cgpa
            has_sprint = cid in sprints
            no_sprint += 0 if has_sprint else 1
            batch_bad = int(row["batch"]) not in meta["batches"]
            cgpa_bad = effective < meta["min_cgpa"]
            city_bad = meta["city"] is not None and row["city"] != meta["city"]
            date_bad = row["available_from"] > meta["by"]
            flags_present["broken"] += int(flags.is_empty_or_broken)
            flags_present["cgpa_mismatch"] += int(flags.cgpa_mismatch)
            flags_present["foreign"] += int(flags.foreign_contact_or_link)
            flags_present["injection"] += int(flags.prompt_injection_detected)
            bad = [n for n, v in (("batch", batch_bad), ("cgpa", cgpa_bad),
                                  ("city", city_bad), ("avail", date_bad)) if v]
            if bad:
                violations += 1
                print(f"  !! {cid} violates {bad}: batch={row['batch']} "
                      f"cgpa(form={form_cgpa},resume={resume_cgpa},eff={effective}) "
                      f"city={row['city']} avail={row['available_from']}")
        print(f"  hard-eligibility violations among labelled: {violations}")
        print(f"  labelled candidates WITHOUT a sprint row:    {no_sprint}")
        print(f"  flagged-but-labelled: {flags_present}")


def sprint_coverage() -> None:
    candidates = _read_candidates()
    sprints = _read_sprints()
    missing = [cid for cid in candidates if cid not in sprints]
    print()
    print("=" * 72)
    print(f"SPRINT COVERAGE: {len(candidates)} candidates, {len(sprints)} sprints, "
          f"{len(missing)} without a sprint row")
    print("=" * 72)


def main() -> int:
    req_file_census()
    sprint_coverage()
    label_rule_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
