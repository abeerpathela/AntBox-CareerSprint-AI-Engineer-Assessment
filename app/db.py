"""DuckDB loaders for candidates, sprints, and resume profiles."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb

from app.config import Settings, get_settings
from app.schemas import ResumeProfile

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
    owns = conn is None
    conn = conn or connect(settings)
    _replace_csv_table(conn, "candidates", settings.data_dir / "candidates.csv")
    _replace_csv_table(conn, "sprints", settings.data_dir / "sprints.csv")
    conn.execute(PROFILE_DDL)
    if owns:
        return conn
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
