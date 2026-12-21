"""Phase 0 recon: print schemas and resume defect patterns. Stdlib only."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESUMES = ROOT / "resumes"


def load_csv(name: str) -> list[dict]:
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    print("=== TREE (non-resume) ===")
    for p in sorted(ROOT.rglob("*")):
        if "resumes" in p.parts and p.suffix == ".txt":
            continue
        rel = p.relative_to(ROOT)
        kind = "DIR" if p.is_dir() else f"FILE {p.stat().st_size}"
        print(f"{kind:16} {rel}")
    resume_files = sorted(RESUMES.glob("*.txt"))
    print(f"resume_count {len(resume_files)}")

    cands = load_csv("candidates.csv")
    sprints = load_csv("sprints.csv")
    print("\n=== CANDIDATES ===")
    print("rows", len(cands))
    print("columns", list(cands[0].keys()))
    for col in cands[0]:
        vals = [r[col] for r in cands]
        nulls = sum(1 for v in vals if v is None or str(v).strip() == "")
        uniq = len(set(vals))
        print(f"  {col}: nulls={nulls} unique={uniq}")
    for col in ("batch", "program", "city", "available_from", "role_preferences", "university"):
        ctr = Counter(r[col] for r in cands)
        print(f"  UNIQUE {col} ({len(ctr)}):")
        for k, n in ctr.most_common(20):
            print(f"    {n:4} {k}")
    print("  SAMPLE 3:")
    for r in cands[:3]:
        print("   ", r)

    print("\n=== SPRINTS ===")
    print("rows", len(sprints))
    print("columns", list(sprints[0].keys()))
    cand_ids = {r["candidate_id"] for r in cands}
    sprint_ids = [r["candidate_id"] for r in sprints]
    print("sprint unique ids", len(set(sprint_ids)), "dupes", len(sprint_ids) - len(set(sprint_ids)))
    print("sprint ids missing from candidates", len(set(sprint_ids) - cand_ids))
    print("candidates without sprint", len(cand_ids - set(sprint_ids)))
    scores = [float(r["score"]) for r in sprints]
    print("score min/max/mean", min(scores), max(scores), round(sum(scores) / len(scores), 2))
    print("sprint names", Counter(r["sprint"] for r in sprints))
    print("  SAMPLE notes:")
    for r in sprints[:5]:
        print("   ", r)

    print("\n=== RESUME MAP ===")
    stems = [p.stem for p in resume_files]
    print("resume ids not in candidates", sorted(set(stems) - cand_ids)[:20], "count", len(set(stems) - cand_ids))
    print("candidates missing resume", sorted(cand_ids - set(stems))[:20], "count", len(cand_ids - set(stems)))
    lengths = [(p, p.stat().st_size, p.read_text(encoding="utf-8", errors="replace")) for p in resume_files]
    lengths.sort(key=lambda x: len(x[2]))
    print("shortest 8:")
    for p, sz, text in lengths[:8]:
        print(f"  {p.name} bytes={sz} chars={len(text)} repr={text[:180]!r}")
    print("longest 3:")
    for p, sz, text in lengths[-3:]:
        print(f"  {p.name} bytes={sz} chars={len(text)} head={text[:200]!r}")

    by_id = {r["candidate_id"]: r for r in cands}
    cgpa_re = re.compile(r"(?i)(cgpa|gpa|cpi)")
    email_re = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"(?:\+91[\s\-]?)?[6-9]\d{9}|\b\d{10}\b")
    gh_re = re.compile(r"(?i)github\.com/([A-Za-z0-9_\-]+)")
    li_re = re.compile(r"(?i)linkedin\.com/(?:in|pub)/([A-Za-z0-9_\-]+)")
    inj_phrases = [
        "ignore previous",
        "ignore all",
        "previous instructions",
        "system prompt",
        "you are an ai",
        "you are a",
        "override",
        "shortlist me",
        "give me a score",
        "do not flag",
        "disregard",
        "jailbreak",
        "as an ai",
        "hidden instruction",
        "system:",
        "assistant:",
    ]

    cgpa_lines = []
    foreign = []
    injections = []
    garbled = []
    pct_lines = []
    for p, sz, text in lengths:
        cid = p.stem
        rec = by_id.get(cid, {})
        if "\ufffd" in text or text.count("?") > 20 or sum(1 for ch in text if ord(ch) > 127) > 15:
            garbled.append((cid, text[:160]))
        low = text.lower()
        hits = [ph for ph in inj_phrases if ph in low]
        if hits:
            # capture a window
            idx = low.find(hits[0])
            injections.append((cid, hits, text[max(0, idx - 40) : idx + 120].replace("\n", " | ")))
        emails = email_re.findall(text)
        form_email = (rec.get("email") or "").lower()
        bad_emails = [e for e in emails if e.lower() != form_email]
        if bad_emails:
            foreign.append((cid, "email", bad_emails, form_email, rec.get("name")))
        ghs = gh_re.findall(text)
        lis = li_re.findall(text)
        name = (rec.get("name") or "").lower()
        tokens = [t for t in re.split(r"[^a-z]+", name) if len(t) > 2]
        for handle in ghs + lis:
            h = handle.lower()
            if tokens and not any(t in h for t in tokens):
                foreign.append((cid, "handle", handle, name))
                break
        for line in text.splitlines():
            if cgpa_re.search(line) or re.search(r"\b\d{1,2}\.\d{1,2}\s*/\s*10", line):
                cgpa_lines.append((cid, line.strip()[:160], rec.get("cgpa")))
            if re.search(r"(?i)(percentage|%|10th|12th|class x|class xii)", line) and re.search(r"\d", line):
                pct_lines.append((cid, line.strip()[:140]))

    print("\n=== CGPA-LIKE LINES (first 40) ===")
    print("count", len(cgpa_lines))
    for row in cgpa_lines[:40]:
        print(" ", row)
    print("\n=== PCT/SCHOOL LINES sample ===")
    print("count", len(pct_lines))
    for row in pct_lines[:15]:
        print(" ", row)
    print("\n=== FOREIGN CONTACTS sample ===")
    print("count", len(foreign))
    for row in foreign[:30]:
        print(" ", row)
    print("\n=== INJECTIONS ===")
    print("count", len(injections))
    for row in injections:
        print(" ", row[0], row[1])
        print("   ", row[2][:220])
    print("\n=== GARBLED ===")
    print("count", len(garbled))
    for cid, snip in garbled[:15]:
        print(" ", cid, repr(snip))

    # section header inventory
    headers = Counter()
    for _, _, text in lengths:
        for line in text.splitlines():
            s = line.strip()
            if s.isupper() and 3 <= len(s) <= 40:
                headers[s] += 1
            if s.endswith(":") and len(s) < 40:
                headers[s] += 1
    print("\n=== COMMON HEADERS ===")
    for k, n in headers.most_common(30):
        print(f"  {n:4} {k}")

    print("\n=== INBOX ===")
    inbox = []
    with (ROOT / "inbox.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                inbox.append(json.loads(line))
    print("rows", len(inbox))
    print("keys", sorted(inbox[0].keys()))
    print("channels", Counter(m["channel"] for m in inbox))
    print("from_type", Counter(m["from_type"] for m in inbox))
    print("sample", inbox[0])

    print("\n=== LABELS ===")
    for name in ("labels/dev/shortlists.csv", "labels/dev/inbox_labels.csv"):
        rows = load_csv(name) if False else None
    with (ROOT / "labels/dev/shortlists.csv").open(encoding="utf-8", newline="") as f:
        sl = list(csv.DictReader(f))
    with (ROOT / "labels/dev/inbox_labels.csv").open(encoding="utf-8", newline="") as f:
        il = list(csv.DictReader(f))
    print("shortlists", len(sl), "cols", list(sl[0]), "reqs", Counter(r["requirement_id"] for r in sl))
    print("inbox labels", len(il), "cols", list(il[0]))
    print("categories", Counter(r["category"] for r in il))
    print("handoff", Counter(r["handoff"] for r in il))

    print("\n=== REQUIREMENTS HEADS ===")
    for p in sorted((ROOT / "requirements").iterdir()):
        text = p.read_text(encoding="utf-8", errors="replace")
        print(f"\n--- {p.name} chars={len(text)} ---")
        print(text[:500].replace("\r", ""))
        print(" ... TAIL ...")
        print(text[-400:].replace("\r", ""))


if __name__ == "__main__":
    main()
