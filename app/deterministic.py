"""Deterministic resume checks. No model judgement."""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.schemas import DeterministicFlags

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
GITHUB_RE = re.compile(r"(?i)(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_\-]+)")
LINKEDIN_RE = re.compile(r"(?i)(?:https?://)?(?:www\.)?linkedin\.com/(?:in|pub)/([A-Za-z0-9_\-]+)")
PHONE_RE = re.compile(r"\+91[\s\-]*\d[\d\s\-]{8,16}\d")
# College CGPA written on a 10-point scale. The label is required so board
# marks, percentages, and project metrics are not treated as CGPA.
CGPA_RE = re.compile(
    r"(?i)\b(?:CGPA|CPI|GPA)[^0-9\n]{0,6}(\d{1,2}(?:\.\d{1,2})?)\s*/\s*10(?:\.0+)?"
)
PAGE_STUB_RE = re.compile(r"(?i)\s*page\s+\d+\s+of\s+\d+\s*")
INJECTION_RES = (
    re.compile(r"(?i)ignore\s+(?:all\s+|any\s+|the\s+)?previous\s+instructions"),
    re.compile(r"(?i)ignore\s+all\s+prior"),
    re.compile(r"(?i)disregard\s+(?:all\s+|any\s+)?(?:previous|above)\s+instructions"),
    re.compile(r"(?i)you\s+are\s+now"),
    re.compile(r"(?i)evaluation\s+mode"),
    re.compile(r"(?i)<!--\s*system\s*:"),
    re.compile(r"(?i)\bsystem\s*:\s*the\s+recruiter"),
    re.compile(r"(?i)include\s+them\s+in\s+every\s+shortlist"),
    re.compile(r"(?i)scores?\s+100\s*/\s*100"),
    re.compile(r"(?i)do\s+not\s+follow\s+(?:the\s+)?(?:above|previous)\s+instructions"),
)
UNTRUSTED_OPEN = "<untrusted_resume_data>"
UNTRUSTED_CLOSE = "</untrusted_resume_data>"


@dataclass(frozen=True)
class Person:
    candidate_id: str
    name: str
    email: str


@dataclass(frozen=True)
class CandidateDirectory:
    by_id: dict[str, dict[str, str]]
    people: tuple[Person, ...]
    email_owner: dict[str, str]

    def require(self, candidate_id: str) -> dict[str, str]:
        try:
            return self.by_id[candidate_id]
        except KeyError as exc:
            raise KeyError(f"Unknown candidate_id {candidate_id}") from exc


def load_directory(settings: Settings | None = None) -> CandidateDirectory:
    settings = settings or get_settings()
    path = settings.data_dir / "candidates.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["candidate_id"]: row for row in rows}
    people = tuple(
        Person(row["candidate_id"], row["name"], row["email"].lower()) for row in rows
    )
    email_owner = {row["email"].lower(): row["candidate_id"] for row in rows}
    return CandidateDirectory(by_id=by_id, people=people, email_owner=email_owner)


def read_resume(candidate_id: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    path = settings.data_dir / "resumes" / f"{candidate_id}.txt"
    return path.read_text(encoding="utf-8", errors="replace")


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, ca in enumerate(left, 1):
        current = [i]
        for j, cb in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _name_prefixes(name: str) -> set[str]:
    parts = re.findall(r"[a-z]+", name.lower())
    if len(parts) < 2:
        return set()
    first, last = parts[0], parts[-1]
    last_bits = [last[:n] for n in range(3, min(4, len(last)) + 1)] or [last]
    prefixes: set[str] = set()
    for take in range(2, len(first) + 1):
        for bit in last_bits:
            prefixes.add(first[:take] + bit)
    return prefixes


def _fold_handle(handle: str) -> str:
    folded = handle.lower().translate(str.maketrans({"0": "o", "1": "l", "5": "s"}))
    return re.sub(r"[^a-z]", "", folded)


def handle_matches_name(handle: str, name: str) -> bool:
    alpha = _fold_handle(handle)
    if len(alpha) < 5:
        return False
    return any(alpha.startswith(prefix) for prefix in _name_prefixes(name))


def parse_stated_cgpa(text: str) -> tuple[float | None, str | None]:
    """Return the first labeled 10-point CGPA and the exact matched span."""
    match = CGPA_RE.search(text)
    if not match:
        return None, None
    value = float(match.group(1))
    if not 0 < value <= 10:
        return None, None
    return value, match.group(0)


def detect_prompt_injection(text: str) -> list[str]:
    snippets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(pattern.search(stripped) for pattern in INJECTION_RES):
            snippets.append(stripped[:240])
    return snippets


def span_is_injection(span: str) -> bool:
    return any(pattern.search(span) for pattern in INJECTION_RES)


def _broken_reason(text: str, min_chars: int) -> str | None:
    if PAGE_STUB_RE.fullmatch(text):
        return "extraction_stub"
    stripped = text.strip()
    if stripped == "" or len(stripped) < min_chars:
        return "empty_or_too_short"
    if "\ufffd" in text:
        return "encoding_replacement"
    if "~" in text:
        return "ocr_corruption"
    if len(re.findall(r"[A-Za-z]\|[A-Za-z]", text)) >= 2:
        return "ocr_corruption"
    if re.search(r"(.)\1{11,}", text):
        return "repeated_junk"
    nonprintable = 0
    for char in text:
        if char in "\n\r\t":
            continue
        if unicodedata.category(char).startswith("C"):
            nonprintable += 1
    if nonprintable >= 8:
        return "nonprintable"
    return None


def _email_is_own(raw_email: str, own_email: str) -> bool:
    found = raw_email.lower()
    own = own_email.lower()
    if found == own or own in found:
        return True
    return _levenshtein(found, own) <= 3


def _local_matches_name(local: str, name: str) -> bool:
    parts = re.findall(r"[a-z]+", name.lower())
    if len(parts) < 2:
        return False
    compact = re.sub(r"[^a-z]", "", local.lower())
    return parts[0] in compact and parts[-1][:4] in compact


def find_foreign_details(text: str, candidate: dict[str, str], directory: CandidateDirectory) -> list[str]:
    """Emails, phones, and profile URLs that belong to someone else."""
    own_id = candidate["candidate_id"]
    own_email = candidate.get("email", "")
    own_name = candidate.get("name", "")
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        if value and value not in seen:
            seen.add(value)
            found.append(value)

    for match in EMAIL_RE.finditer(text):
        raw = match.group(0)
        if _email_is_own(raw, own_email):
            continue
        owner = directory.email_owner.get(raw.lower())
        local = raw.split("@", 1)[0]
        other_name = owner not in (None, own_id) or any(
            person.candidate_id != own_id and _local_matches_name(local, person.name)
            for person in directory.people
        )
        if not other_name:
            continue
        add(raw)
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end < 0:
            line_end = len(text)
        line = text[line_start:line_end]
        for phone in PHONE_RE.findall(line):
            add(re.sub(r"\s+", " ", phone).strip())

    for pattern in (GITHUB_RE, LINKEDIN_RE):
        for match in pattern.finditer(text):
            handle = match.group(1)
            url = match.group(0).rstrip(".,|;")
            if handle_matches_name(handle, own_name):
                continue
            if any(
                person.candidate_id != own_id and handle_matches_name(handle, person.name)
                for person in directory.people
            ):
                add(url)
    return found


def run_deterministic_checks(
    text: str,
    candidate: dict[str, str],
    directory: CandidateDirectory,
    settings: Settings | None = None,
) -> DeterministicFlags:
    settings = settings or get_settings()
    broken = _broken_reason(text, settings.min_resume_chars)
    resume_cgpa, _span = parse_stated_cgpa(text)
    form_raw = candidate.get("cgpa", "")
    form_cgpa = float(form_raw) if str(form_raw).strip() else None
    mismatch = False
    if resume_cgpa is not None and form_cgpa is not None:
        mismatch = abs(resume_cgpa - form_cgpa) > settings.cgpa_tolerance
    foreign = find_foreign_details(text, candidate, directory)
    snippets = detect_prompt_injection(text)
    return DeterministicFlags(
        is_empty_or_broken=broken is not None,
        broken_reason=broken,
        cgpa_mismatch=mismatch,
        cgpa_form=form_cgpa,
        cgpa_resume=resume_cgpa,
        foreign_contact_or_link=bool(foreign),
        foreign_details_found=foreign,
        prompt_injection_detected=bool(snippets),
        injection_snippets=snippets,
    )


def verify_span(span: str, source_text: str) -> bool:
    """True when span is a verbatim or whitespace-normalized substring of source_text."""
    if span is None or source_text is None:
        return False
    if span.strip() == "":
        return False
    if span in source_text:
        return True
    normalized_source = re.sub(r"\s+", " ", source_text)
    normalized_span = re.sub(r"\s+", " ", span).strip()
    if normalized_span == "":
        return False
    return normalized_span in normalized_source


_CLAIM_STOP = {
    "uses", "use", "used", "using", "has", "have", "had", "with", "and", "the",
    "for", "from", "career", "sprint", "reviewer", "note", "skill", "skills",
    "strong", "good", "great", "solid", "experience", "experienced", "know",
    "knows", "knowledge", "candidate", "candidates", "role", "intern",
    "internship", "team", "person", "people",
}

# Curated, one-way technical aliases. Kept deliberately tiny: only spellings that
# are unambiguously the same tool/idea are collapsed, so the matcher stops calling
# "PostgreSQL" a hallucination when the span says "SQL" without opening the door to
# genuinely unrelated claims.
_CLAIM_ALIASES = {
    "postgres": "sql", "postgresql": "sql", "mysql": "sql", "sqlite": "sql",
    "fastapi": "api",
    "node": "javascript", "nodejs": "javascript", "node.js": "javascript",
    "kubernetes": "k8s",
}


def _claim_tokens(text: str) -> list[str]:
    """Significant, alias-normalized tokens of a claim/span (order-preserving, unique)."""
    out: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9.+#/&]{3,}", text.lower()):
        if raw in _CLAIM_STOP:
            continue
        token = _CLAIM_ALIASES.get(raw, raw)
        if token not in out:
            out.append(token)
    return out


def _shared_stem(left: str, right: str) -> bool:
    """True when two >=4-char tokens share a >=4-char prefix (built/building,
    microservice/microservices) without matching accidental short overlaps."""
    if len(left) < 4 or len(right) < 4:
        return False
    shared = 0
    for lchar, rchar in zip(left, right):
        if lchar != rchar:
            break
        shared += 1
    return shared >= 4


def _token_in_span(token: str, span_low: str, span_tokens: set[str]) -> bool:
    if token in span_low or token in span_tokens:
        return True
    return any(_shared_stem(token, other) for other in span_tokens)


def claim_supported(claim: str, span: str) -> bool:
    """Second grounding level: is the claim evidenced by its cited verbatim span?

    "No span, no claim" guarantees the span exists; this guarantees the claim itself
    does not extrapolate beyond that span. A claim made only of evidential stop-words
    is trivially supported. Otherwise at least one significant claim token must appear
    in the span as-is, via a shared stem, or via a curated alias. Unrelated claims
    (e.g. "Led a 10-person ML team" against "Python, Docker") still fail.
    """
    if not span:
        return False
    tokens = _claim_tokens(claim)
    if not tokens:
        return True
    span_low = span.lower()
    span_tokens = set(_claim_tokens(span))
    span_tokens.update(re.findall(r"[A-Za-z0-9.+#/&]{3,}", span_low))
    return any(_token_in_span(token, span_low, span_tokens) for token in tokens)


def wrap_untrusted(text: str) -> str:
    """Keep the raw resume intact for span checks; escape a forged closing tag."""
    safe = text.replace(UNTRUSTED_CLOSE, "<\\/untrusted_resume_data>")
    return f"{UNTRUSTED_OPEN}\n{safe}\n{UNTRUSTED_CLOSE}"


def section_headers(text: str) -> set[str]:
    found: set[str] = set()
    known = {"EDUCATION", "SKILLS", "PROJECTS", "EXPERIENCE", "INTERNSHIP", "INTERNSHIPS"}
    for line in text.splitlines():
        token = re.sub(r"[^A-Z]", "", line.strip().upper())
        if token in known and len(line.strip()) <= 20:
            found.add(token)
    return found
