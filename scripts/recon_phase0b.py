"""Deeper defect census for Phase 0."""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    with (ROOT / "candidates.csv").open(encoding="utf-8", newline="") as f:
        cands = list(csv.DictReader(f))
    by_id = {r["candidate_id"]: r for r in cands}
    emails = {r["email"].lower(): r["candidate_id"] for r in cands}

    email_re = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    gh_re = re.compile(r"(?i)github\.com/([A-Za-z0-9_\-]+)")
    li_re = re.compile(r"(?i)linkedin\.com/\S+")
    phone_re = re.compile(r"\+91[\s\-]?\d[\d\s\-]{8,14}\d")
    cgpa_re = re.compile(r"(?i)CGPA\s*:?\s*(\d{1,2}(?:\.\d+)?)\s*/\s*10(?:\.0+)?")

    lengths = []
    mismatches = []
    no_cgpa = []
    foreign_exact = []
    own_fuzzy = []
    unknown_email = []
    name_mismatch = []
    tildes = []
    page_only = []
    mixed_tokens = []
    linkedin = []
    phones_n = 0

    for p in sorted((ROOT / "resumes").glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="replace")
        cid = p.stem
        rec = by_id[cid]
        lengths.append(len(text.strip()))
        if "~" in text or text.count("|") > 6:
            tildes.append((cid, text.count("~"), text.count("|"), len(text)))
        if re.fullmatch(r"(?i)\s*page\s+\d+\s+of\s+\d+\s*", text):
            page_only.append(cid)
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        form_name = rec["name"].upper()
        if first and first.upper() != form_name and "PAGE" not in first.upper() and len(text.strip()) > 20:
            name_mismatch.append((cid, first, rec["name"]))
        m = cgpa_re.search(text)
        if not m:
            no_cgpa.append(cid)
        else:
            got = float(m.group(1))
            form = float(rec["cgpa"])
            if abs(got - form) > 0.05:
                mismatches.append((cid, got, form, round(abs(got - form), 2)))
        found = email_re.findall(text)
        for e in found:
            el = e.lower()
            owner = emails.get(el)
            if owner == cid:
                continue
            if owner and owner != cid:
                foreign_exact.append((cid, e, owner))
                continue
            own = rec["email"].lower()
            d = lev(el, own)
            if d <= 4:
                own_fuzzy.append((cid, e, own, d))
            else:
                unknown_email.append((cid, e, own, d))
        if li_re.search(text):
            linkedin.append(cid)
        if phone_re.search(text):
            phones_n += 1
        # digit-letter mash tokens
        mash = re.findall(r"\b(?=\w*[A-Za-z])(?=\w*\d)\w{4,}\b", text)
        # ignore years and cgpa-like
        mash = [t for t in mash if not re.fullmatch(r"(19|20)\d{2}", t) and "CGPA" not in t.upper()]
        if len(mash) >= 3:
            mixed_tokens.append((cid, mash[:8]))

    lengths.sort()
    print("len min/p5/p50/max", lengths[0], lengths[14], lengths[150], lengths[-1])
    print("len < 50", sum(1 for n in lengths if n < 50))
    print("len < 200", sum(1 for n in lengths if n < 200))
    print("len < 350", sum(1 for n in lengths if n < 350))
    print("page_only", page_only)
    print("no_cgpa", no_cgpa)
    print("mismatches", len(mismatches))
    for row in mismatches:
        print("  MM", row)
    print("foreign exact email", len(foreign_exact))
    for row in foreign_exact:
        print("  FX", row)
    print("own fuzzy", len(own_fuzzy))
    for row in own_fuzzy:
        print("  FZ", row)
    print("unknown email", len(unknown_email))
    for row in unknown_email:
        print("  UN", row)
    print("name mismatch", len(name_mismatch))
    for row in name_mismatch:
        print("  NM", row)
    print("tilde/pipe heavy", tildes)
    print("mixed token resumes", len(mixed_tokens))
    for row in mixed_tokens:
        print("  MX", row)
    print("linkedin", linkedin)
    print("phones found in", phones_n)
    # duplicate names
    from collections import Counter
    names = Counter(r["name"] for r in cands)
    dups = [k for k, v in names.items() if v > 1]
    print("duplicate names", dups)


if __name__ == "__main__":
    main()
