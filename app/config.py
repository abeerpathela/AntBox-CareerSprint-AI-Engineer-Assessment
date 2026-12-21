"""Paths, environment, and Phase 1 thresholds."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    db_path: Path
    prompts_dir: Path
    cache_dir: Path
    gemini_api_key: str
    model_name: str
    mock_llm: bool
    min_resume_chars: int
    cgpa_tolerance: float
    review_confidence_threshold: float
    llm_seed: int
    # Published Gemini 2.5 Flash text rates used only as a cost estimate.
    input_usd_per_million: float
    output_usd_per_million: float


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(ROOT / ".env", override=False)
    data_dir = Path(os.environ.get("DATA_DIR", ROOT)).resolve()
    cache_dir = Path(os.environ.get("CACHE_DIR", data_dir / "cache")).resolve()
    return Settings(
        root=ROOT,
        data_dir=data_dir,
        db_path=Path(os.environ.get("DB_PATH", data_dir / "antbox.duckdb")).resolve(),
        prompts_dir=Path(os.environ.get("PROMPTS_DIR", ROOT / "prompts")).resolve(),
        cache_dir=cache_dir,
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
        model_name=os.environ.get("MODEL_NAME", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        mock_llm=_as_bool(os.environ.get("MOCK_LLM"), default=False),
        min_resume_chars=int(os.environ.get("MIN_RESUME_CHARS", "80")),
        cgpa_tolerance=float(os.environ.get("CGPA_TOLERANCE", "0.05")),
        review_confidence_threshold=float(os.environ.get("REVIEW_CONFIDENCE_THRESHOLD", "0.55")),
        llm_seed=int(os.environ.get("LLM_SEED", "7")),
        input_usd_per_million=float(os.environ.get("INPUT_USD_PER_MILLION", "0.15")),
        output_usd_per_million=float(os.environ.get("OUTPUT_USD_PER_MILLION", "0.60")),
    )
