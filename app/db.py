"""DuckDB loaders for candidates, sprints, resume profiles, and shortlist traces."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

from app.config import Settings, get_settings
from app.schemas import ParsedRequirement, ResumeProfile, RunTrace

PROFILE_DDL = """
CREATE TABLE IF NOT EXISTS resume_profiles (
    candidate_id VARCHAR PRIMARY KEY,
    needs_review BOOLEAN,
    overall_confidence DOUBLE,
    is_empty_or_broken BOOLEAN,
    cgpa_mismatch BOOLEAN,
    foreign_contact_or_link BOOLEAN,
    prompt_injection_detected BOOLEAN,
    profile_json VARCHAR
)
"""

TRACE_DDL = """
CREATE TABLE IF NOT EXISTS run_traces (
    run_id VARCHAR PRIMARY KEY,
    requirement_id VARCHAR,
    llm_mode VARCHAR,
    tools_called VARCHAR,
    total_input_tokens BIGINT,
    total_output_tokens BIGINT,
    total_latency_ms DOUBLE,
    total_cost_usd DOUBLE,
    eligible_pool_count BIGINT,
    filtered_out_review_count BIGINT,
    dropped_ungrounded_reasons_count BIGINT,
    clarification_triggered BOOLEAN
)
"""


def connect(settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    settings = settings or get_settings()
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(settings.db_path))


def _replace_csv_table(conn: duckdb.DuckDBPyConnection, table: str, path: Path) -> None:
    conn.execute(
        f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv_auto(?, header=true)",
        [path.as_posix()],
    )


def init_db(conn: duckdb.DuckDBPyConnection | None = None, settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    """Load source tables idempotently. Profile rows are upserted, never duplicated."""
    settings = settings or get_settings()
    conn = conn or connect(settings)
    _replace_csv_table(conn, "candidates", settings.data_dir / "candidates.csv")
    _replace_csv_table(conn, "sprints", settings.data_dir / "sprints.csv")
    conn.execute(PROFILE_DDL)
    conn.execute(TRACE_DDL)
    return conn


def upsert_profile(conn: duckdb.DuckDBPyConnection, profile: ResumeProfile) -> None:
    flags = profile.flags
    conn.execute(
        """
        INSERT OR REPLACE INTO resume_profiles (
            candidate_id, needs_review, overall_confidence, is_empty_or_broken,
            cgpa_mismatch, foreign_contact_or_link, prompt_injection_detected, profile_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            profile.candidate_id,
            profile.needs_review,
            profile.overall_confidence,
            flags.is_empty_or_broken,
            flags.cgpa_mismatch,
            flags.foreign_contact_or_link,
            flags.prompt_injection_detected,
            profile.model_dump_json(),
        ],
    )


def list_profiles(
    conn: duckdb.DuckDBPyConnection,
    *,
    needs_review: bool | None = None,
) -> list[ResumeProfile]:
    if needs_review is None:
        rows = conn.execute(
            "SELECT profile_json FROM resume_profiles ORDER BY candidate_id"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT profile_json FROM resume_profiles WHERE needs_review = ? ORDER BY candidate_id",
            [needs_review],
        ).fetchall()
    return [ResumeProfile.model_validate(json.loads(row[0])) for row in rows]


def list_review_queue(conn: duckdb.DuckDBPyConnection) -> list[ResumeProfile]:
    return list_profiles(conn, needs_review=True)


def list_shortlist_ready(conn: duckdb.DuckDBPyConnection) -> list[ResumeProfile]:
    return list_profiles(conn, needs_review=False)


# --- Hard eligibility (deterministic SQL, NEVER decided by the LLM) ------------
# Effective CGPA is min(resume, form) as the hiring team specifies; the resume value
# is read from the stored profile JSON so no re-read of resumes is needed.
_EFF_CGPA = "LEAST(pool.form_cgpa, COALESCE(pool.resume_cgpa, pool.form_cgpa))"

_POOL_CTE = """
WITH pool AS (
    SELECT c.candidate_id AS candidate_id,
           c.name AS name,
           c.batch AS batch,
           c.city AS city,
           c.available_from AS available_from,
           c.role_preferences AS role_preferences,
           CAST(c.cgpa AS DOUBLE) AS form_cgpa,
           TRY_CAST(json_extract_string(r.profile_json, '$.stated_cgpa') AS DOUBLE) AS resume_cgpa,
           r.needs_review AS needs_review,
           s.score AS sprint_score,
           s.reviewer_note AS reviewer_note
    FROM candidates c
    JOIN resume_profiles r ON r.candidate_id = c.candidate_id
    LEFT JOIN sprints s ON s.candidate_id = c.candidate_id
)
"""


def _eligibility_where(requirement: ParsedRequirement, *, exclude_review: bool) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if exclude_review:
        clauses.append("COALESCE(pool.needs_review, FALSE) = FALSE")
    if requirement.eligible_batches:
        placeholders = ", ".join("?" for _ in requirement.eligible_batches)
        clauses.append(f"pool.batch IN ({placeholders})")
        params.extend(int(b) for b in requirement.eligible_batches)
    if requirement.min_cgpa is not None:
        clauses.append(f"{_EFF_CGPA} >= ?")
        params.append(float(requirement.min_cgpa))
    if requirement.allowed_cities:
        placeholders = ", ".join("lower(?)" for _ in requirement.allowed_cities)
        clauses.append(f"lower(pool.city) IN ({placeholders})")
        params.extend(str(c).lower() for c in requirement.allowed_cities)
    if requirement.available_by:
        clauses.append("TRY_CAST(pool.available_from AS DATE) <= TRY_CAST(? AS DATE)")
        params.append(str(requirement.available_by))
    return clauses, params


def query_eligible_pool(
    conn: duckdb.DuckDBPyConnection,
    requirement: ParsedRequirement,
) -> list[dict[str, Any]]:
    """Candidates passing batch / CGPA / city / available-by, with needs_review excluded."""
    clauses, params = _eligibility_where(requirement, exclude_review=True)
    where = " AND ".join(clauses) if clauses else "TRUE"
    sql = (
        _POOL_CTE
        + f"SELECT pool.candidate_id, pool.name, pool.sprint_score, pool.reviewer_note, "
        + f"pool.role_preferences, {_EFF_CGPA} AS eff_cgpa "
        + f"FROM pool WHERE {where} ORDER BY pool.candidate_id"
    )
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "candidate_id": row[0],
            "name": row[1],
            "sprint_score": row[2],
            "reviewer_note": row[3],
            "role_preferences": row[4],
            "eff_cgpa": row[5],
        }
        for row in rows
    ]


def count_review_filtered(
    conn: duckdb.DuckDBPyConnection,
    requirement: ParsedRequirement,
) -> int:
    """Candidates that pass the hard filters but are held back solely by needs_review."""
    honest = len(query_eligible_pool(conn, requirement))
    clauses, params = _eligibility_where(requirement, exclude_review=False)
    where = " AND ".join(clauses) if clauses else "TRUE"
    sql = _POOL_CTE + f"SELECT count(*) FROM pool WHERE {where}"
    total = conn.execute(sql, params).fetchone()[0]
    return int(total) - honest


def count_candidates(conn: duckdb.DuckDBPyConnection) -> int:
    return int(conn.execute("SELECT count(*) FROM candidates").fetchone()[0])


def count_profiles(conn: duckdb.DuckDBPyConnection) -> int:
    return int(conn.execute("SELECT count(*) FROM resume_profiles").fetchone()[0])


def insert_trace(conn: duckdb.DuckDBPyConnection, trace: RunTrace) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO run_traces (
            run_id, requirement_id, llm_mode, tools_called, total_input_tokens,
            total_output_tokens, total_latency_ms, total_cost_usd, eligible_pool_count,
            filtered_out_review_count, dropped_ungrounded_reasons_count, clarification_triggered
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            trace.run_id,
            trace.requirement_id,
            trace.llm_mode,
            json.dumps(trace.tools_called),
            trace.total_input_tokens,
            trace.total_output_tokens,
            trace.total_latency_ms,
            trace.total_cost_usd,
            trace.eligible_pool_count,
            trace.filtered_out_review_count,
            trace.dropped_ungrounded_reasons_count,
            trace.clarification_triggered,
        ],
    )


def list_traces(conn: duckdb.DuckDBPyConnection) -> list[RunTrace]:
    rows = conn.execute(
        """
        SELECT run_id, requirement_id, llm_mode, tools_called, total_input_tokens,
               total_output_tokens, total_latency_ms, total_cost_usd, eligible_pool_count,
               filtered_out_review_count, dropped_ungrounded_reasons_count, clarification_triggered
        FROM run_traces ORDER BY run_id
        """
    ).fetchall()
    return [
        RunTrace(
            run_id=row[0],
            requirement_id=row[1],
            llm_mode=row[2],
            tools_called=json.loads(row[3]) if row[3] else [],
            total_input_tokens=row[4] or 0,
            total_output_tokens=row[5] or 0,
            total_latency_ms=row[6] or 0.0,
            total_cost_usd=row[7] or 0.0,
            eligible_pool_count=row[8] or 0,
            filtered_out_review_count=row[9] or 0,
            dropped_ungrounded_reasons_count=row[10] or 0,
            clarification_triggered=bool(row[11]),
        )
        for row in rows
    ]
