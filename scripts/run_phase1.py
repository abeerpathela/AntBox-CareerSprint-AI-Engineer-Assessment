"""Run the full offline Phase 1 pipeline and print a short summary.

Uses whatever `.env` says (defaults to MOCK_LLM=true in the shipped .env).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.resume_pipeline import run_all  # noqa: E402


def main() -> None:
    settings = get_settings()
    client = LLMClient(settings)
    profiles = run_all(settings=settings, client=client)
    review = sum(p.needs_review for p in profiles)
    print(f"mode={'mock' if settings.mock_llm else 'live'} profiles={len(profiles)}")
    print(f"llm_calls={client.calls} cache_hits={client.cache_hits}")
    print(f"review_queue={review} shortlist_ready={len(profiles) - review}")


if __name__ == "__main__":
    main()
