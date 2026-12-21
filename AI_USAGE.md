# AI_USAGE

Tracks how AI assisted the build, per phase, for auditability.

## How to log an entry
Each row records the phase, what the AI produced, and how it was verified. Keep it factual.

## Log

| Phase | Component | AI assistance | Verified by |
|-------|-----------|---------------|-------------|
| 0 | Recon (`scripts/recon_phase0*.py`) | Drafted stdlib census scripts to profile the pack | Ran against the real 300-resume pack; counts match on disk |
| 1 | `app/schemas.py`, `app/config.py` | Drafted Pydantic v2 models and settings loader | `pytest -q` + import smoke test |
| 1 | `app/deterministic.py` | Drafted regex/heuristic checks (broken, CGPA, foreign, injection, span verify) | Unit tests + full audit on real defects |
| 1 | `app/llm.py` + `prompts/resume_extract_v1.txt` | Drafted swappable LLM client + deterministic mock | Offline mock run produces grounded spans |
| 1 | `app/resume_pipeline.py`, `app/db.py` | Drafted pipeline, caching, DuckDB persistence | `scripts/audit_phase1.py` 300-resume audit |

## Guardrails followed
- Prompts live in `prompts/*.txt`, never as string literals.
- Resume instructions are treated strictly as untrusted data.
- No PII (form email/name) is sent to the model.
- All LLM output is span-verified before it is stored.

## Later phases
- Task C (`EVAL_REPORT.md`) will capture 3 real failures found in traces, why they happened, the fix, and the regression eval. Filled in during a later phase.
