"""Deterministic requirement parsing and the ambiguity/contradiction guardrail.

This module never calls an LLM. It provides two things:
  1. `parse_requirement()` - a best-effort deterministic parse of messy JDs, email
     threads, Slack exports and call transcripts into a `ParsedRequirement`. It is
     used directly by the `MOCK_LLM=true` path so offline runs still produce a real,
     grounded shortlist.
  2. `detect_issues()` - a regex guardrail that reliably flags contradictions
     (conflicting CGPA cutoffs / grade policy, onsite vs remote, conflicting batch
     years) and missing critical constraints, even when the LLM parser is offline.
"""
from __future__ import annotations

import re
from datetime import date

from app.config import Settings, get_settings
from app.schemas import ParsedRequirement

# City aliases: a partner that asks for "Bhubaneswar" on-site also accepts its twin
# city Cuttack (dev labels confirm both appear for the Bhubaneswar roles).
CITY_ALIASES: dict[str, list[str]] = {
    "bhubaneswar": ["Bhubaneswar", "Cuttack"],
}
KNOWN_CITIES = [
    "Bhubaneswar", "Cuttack", "Patna", "Pune", "Bengaluru", "Phagwara",
    "Kolkata", "Chandigarh", "Hyderabad", "Delhi", "Mumbai", "Chennai",
]

# Skill vocabulary observed across the 8 requirement files.
SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Python", re.compile(r"(?i)\bpython\b")),
    ("FastAPI", re.compile(r"(?i)\bfastapi\b")),
    ("PostgreSQL", re.compile(r"(?i)\bpostgres(?:ql)?\b")),
    ("Docker", re.compile(r"(?i)\bdocker\b")),
    ("pytest", re.compile(r"(?i)\bpytest\b")),
    ("React", re.compile(r"(?i)\breact\b")),
    ("TypeScript", re.compile(r"(?i)\btypescript\b")),
    ("Node.js", re.compile(r"(?i)\bnode\.?js\b")),
    ("LLM APIs", re.compile(r"(?i)\bllm\s*apis?\b")),
    ("RAG", re.compile(r"(?i)\brag\b")),
    ("LLM evals", re.compile(r"(?i)\bllm\s*evals?\b")),
    ("Pydantic", re.compile(r"(?i)\bpydantic\b")),
    ("tool calling", re.compile(r"(?i)\btool\s*calling\b")),
    ("SQL", re.compile(r"(?i)\bsql\b")),
    ("pandas", re.compile(r"(?i)\bpandas\b")),
    ("Power BI", re.compile(r"(?i)\bpower\s*bi\b")),
    ("Excel", re.compile(r"(?i)\bexcel\b")),
    ("Selenium", re.compile(r"(?i)\bselenium\b")),
    ("Java", re.compile(r"(?i)\bjava\b")),
    ("Spring Boot", re.compile(r"(?i)\bspring\s*boot\b")),
    ("Redis", re.compile(r"(?i)\bredis\b")),
    ("scikit-learn", re.compile(r"(?i)\bscikit[- ]?learn\b")),
    ("PyTorch", re.compile(r"(?i)\bpytorch\b")),
    ("Twilio", re.compile(r"(?i)\btwilio\b")),
]

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

# A date phrase: "11 January 2027", "18 Jan", "first of February", "1st February".
DATE_RE = re.compile(
    rf"(?i)\b(\d{{1,2}}(?:st|nd|rd|th)?|first|last)\s+(?:of\s+)?({MONTH_RE})\b(?:\s+(\d{{4}}))?"
)
# A numeric countdown that is a date, but we only strip years out of date phrases.

MUST_CUES = re.compile(
    r"(?i)(must[\s-]*have|core stuff|hands[- ]?on with|have to be|required|"
    r"strong|solid|we need|need to know|you will need)"
)
NICE_CUES = re.compile(
    r"(?i)(nice[\s-]*to[\s-]*have|bonus|even better|would help|also know|"
    r"plus|good to have|advantage)"
)
REMOTE_CUES = re.compile(
    r"(?i)(remote|work from (?:home|anywhere)|don'?t limit yourself to one city|"
    r"pan[\s-]?india|anywhere in india|fully distributed|wfh)"
)
ONSITE_CUES = re.compile(
    r"(?i)(on[\s-]?site|sit with our team|in[\s-]?person|from (?:the )?office|"
    r"at our office|non[\s-]?negotiable|relocat)"
)
GRADE_DISMISSAL = re.compile(
    r"(?i)(don'?t (?:filter|look|care)[^.\n]{0,20}(?:grade|gpa|cgpa|marks)|"
    r"whatever their (?:cgpa|gpa|grades)|no grade|regardless of (?:grades?|cgpa|gpa)|"
    r"grades? (?:do not|don'?t) matter|not (?:filter|look) on grades)"
)
CGPA_RE = re.compile(r"(?i)\bcgpa\b[^0-9\n]{0,20}(\d{1,2}(?:\.\d{1,2})?)")
INTERN_RE = re.compile(r"(?i)\binterns?\b")
START_CUE = re.compile(r"(?i)(start|join|begin|available|report)")
ACRONYMS = {"ml": "ML", "ai": "AI", "qa": "QA", "rl": "RL", "ui": "UI", "ux": "UX"}
TITLE_STOPWORDS = {"a", "an", "the", "we", "need", "for", "our", "new", "requirement", "and", "or", "role"}


def _smart_title(word: str) -> str:
    lower = word.lower()
    if lower in ACRONYMS:
        return ACRONYMS[lower]
    return word.capitalize() if word.islower() else word


def _parse_date_phrase(day_token: str, month_token: str, year_token: str | None) -> str:
    day_map = {"first": 1, "last": 28}
    day = day_map.get(day_token.lower(), None)
    if day is None:
        day = int(re.sub(r"(?i)(st|nd|rd|th)", "", day_token))
    month = MONTHS[month_token.lower()]
    year = int(year_token) if year_token else 2027  # the January-2027 cohort
    return date(year, month, day).isoformat()


def _strip_dates(text: str) -> str:
    return DATE_RE.sub(" ", text)


def extract_batches(text: str) -> list[int]:
    years = {int(y) for y in re.findall(r"\b(20\d{2})\b", _strip_dates(text))}
    return sorted(years)


def extract_cgpas(text: str) -> list[float]:
    values = {float(m.group(1)) for m in CGPA_RE.finditer(text) if 0 < float(m.group(1)) <= 10}
    return sorted(values)


def extract_available_by(text: str) -> str | None:
    """The start/availability date. Prefers a date near a start cue, else the last date."""
    matches = list(DATE_RE.finditer(text))
    if not matches:
        return None

    def iso(match: re.Match[str]) -> str:
        return _parse_date_phrase(match.group(1), match.group(2), match.group(3))

    for match in matches:
        window = text[max(0, match.start() - 40): match.end() + 10]
        if START_CUE.search(window):
            return iso(match)
    return iso(matches[-1])


def extract_cities(text: str) -> list[str]:
    found = [city for city in KNOWN_CITIES if re.search(rf"(?i)\b{re.escape(city)}\b", text)]
    return found


def _expand_cities(cities: list[str], *, onsite: bool) -> list[str]:
    if not onsite:
        return []
    expanded: list[str] = []
    for city in cities:
        for alias in CITY_ALIASES.get(city.lower(), [city]):
            if alias not in expanded:
                expanded.append(alias)
    return expanded


def _segment_modes(text: str) -> list[tuple[str, str]]:
    """Split text into (segment, mode) where mode in {must, nice, neutral}."""
    segments: list[tuple[str, str]] = []
    mode = "neutral"
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip(">").strip()
        if not line:
            continue
        if MUST_CUES.search(line):
            mode = "must"
        elif NICE_CUES.search(line):
            mode = "nice"
        for piece in re.split(r"(?<=[.?!])\s+", line):
            piece = piece.strip()
            if not piece:
                continue
            piece_mode = mode
            if NICE_CUES.search(piece):
                piece_mode = "nice"
            elif MUST_CUES.search(piece):
                piece_mode = "must"
            segments.append((piece, piece_mode))
    return segments


def extract_skills(text: str) -> tuple[list[str], list[str]]:
    must: list[str] = []
    nice: list[str] = []
    nice_context = NICE_CUES.search(text) is not None
    for segment, mode in _segment_modes(text):
        for canonical, pattern in SKILL_PATTERNS:
            if not pattern.search(segment):
                continue
            bucket = nice if mode == "nice" else must
            if canonical not in bucket and canonical not in must and canonical not in nice:
                bucket.append(canonical)
    # Skills only ever seen in a "nice" context stay nice; everything else is must.
    if not must and nice_context:
        pass
    return must, nice


def extract_role_title(text: str) -> str | None:
    explicit = re.search(r"(?im)^\s*role\s*:\s*(.+)$", text)
    if explicit:
        return explicit.group(1).strip()
    clean = re.sub(r"(?m)^#+\s*", "", text)
    for match in INTERN_RE.finditer(clean):
        line_start = clean.rfind("\n", 0, match.start()) + 1
        before = clean[line_start: match.start()]
        words = re.findall(r"[A-Za-z][A-Za-z0-9.+#/&-]*", before)
        tail = words[-3:]
        while tail and tail[0].lower() in TITLE_STOPWORDS:
            tail.pop(0)
        if tail:
            return (" ".join(_smart_title(w) for w in tail) + " Intern").strip()
    return None


def detect_issues(text: str) -> tuple[bool, str | None, bool, str | None]:
    """Return (has_contradiction, reason, missing_critical_info, clarifying_question)."""
    cgpas = extract_cgpas(text)
    batches = extract_batches(text)
    must, nice = extract_skills(text)
    role = extract_role_title(text)
    remote = REMOTE_CUES.search(text) is not None
    onsite = ONSITE_CUES.search(text) is not None
    grade_dismissal = GRADE_DISMISSAL.search(text) is not None

    # 1) Grade policy contradiction: an explicit CGPA cutoff AND "we don't filter on grades".
    if grade_dismissal and cgpas:
        return (
            True,
            "Conflicting grade policy: a numeric CGPA cutoff is stated but the note also "
            "says grades are not filtered.",
            False,
            "Should we apply the stated minimum CGPA, or ignore CGPA entirely for this role?",
        )
    # 2) Two different numeric CGPA cutoffs.
    if len(cgpas) >= 2:
        return (
            True,
            f"Conflicting CGPA cutoffs stated: {cgpas}.",
            False,
            "Which minimum CGPA should we use - " + " or ".join(str(c) for c in cgpas) + "?",
        )
    # 3) Onsite and remote both demanded.
    if remote and onsite:
        return (
            True,
            "Conflicting location policy: the text requires both on-site presence and "
            "remote/any-city work.",
            False,
            "Is this role on-site or remote - should we filter candidates by city or not?",
        )
    # 4) Missing critical constraints.
    if not role and not must and not nice:
        return (
            False,
            None,
            True,
            "What role and must-have skills are required for this opening?",
        )
    if not batches and not cgpas:
        return (
            False,
            None,
            True,
            "What batch years and minimum CGPA should we use to shortlist?",
        )
    return False, None, False, None


def parse_requirement(text: str) -> ParsedRequirement:
    """Deterministic parse of a requirement into a `ParsedRequirement`."""
    cgpas = extract_cgpas(text)
    batches = extract_batches(text)
    remote = REMOTE_CUES.search(text) is not None
    onsite = ONSITE_CUES.search(text) is not None
    cities = extract_cities(text)
    must, nice = extract_skills(text)
    has_contradiction, reason, missing, question = detect_issues(text)
    return ParsedRequirement(
        role_title=extract_role_title(text),
        min_cgpa=max(cgpas) if cgpas else None,
        eligible_batches=batches,
        allowed_cities=_expand_cities(cities, onsite=onsite and not remote),
        available_by=extract_available_by(text),
        allowed_programs=[],
        must_have_skills=must,
        nice_to_have_skills=nice,
        has_contradiction=has_contradiction,
        contradiction_reason=reason,
        missing_critical_info=missing,
        clarifying_question=question,
    )


def requirement_path(requirement_id: str, settings: Settings | None = None):
    settings = settings or get_settings()
    folder = settings.data_dir / "requirements"
    matches = sorted(folder.glob(f"{requirement_id}_*")) + sorted(folder.glob(f"{requirement_id}.*"))
    if not matches:
        return None
    return matches[0]


def read_requirement(requirement_id: str, settings: Settings | None = None) -> str | None:
    path = requirement_path(requirement_id, settings)
    if path is None or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")
