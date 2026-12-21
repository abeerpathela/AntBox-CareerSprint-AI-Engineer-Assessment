# AntBox Career Sprint (2028 Batch) — Shortlist Agent

First-read system for campus hiring: turns messy resumes into a trusted, typed
`ResumeProfile`, enforces hard checks deterministically, resists prompt
injection, and routes anything risky to a human review queue.

**Status: Phase 0 (Recon & Scaffolding) + Phase 1 (Task A) complete.**
Tasks B–F (shortlist agent, evals, inbox agent, eval report, live API) land in later phases.

## Layout

```
app/            config, schemas, db, deterministic checks, llm client, resume pipeline
prompts/        versioned prompt files (never inline in code)
evals/          release-gating evals (Task C — later phase)
tests/          Phase 1 unit + adversarial tests
scripts/        recon, full audit, offline runner
requirements/   partner requirements (data pack)
resumes/        300 extracted-text resumes (data pack)
candidates.csv  sprints.csv  inbox.jsonl  labels/dev/  (data pack)
```

## Setup (clean machine)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit if you want live Gemini
```

The shipped `.env` sets `MOCK_LLM=true`, so everything runs **offline with no
API key**. To use live Gemini, set `MOCK_LLM=false` and a real `GEMINI_API_KEY`.

## Run

```bash
make test     # Phase 1 unit + adversarial tests (pytest)
make audit    # full 300-resume Phase 1 audit with a summary table
make run      # run the whole offline pipeline and print queue counts
```

Windows note: `python` is `py`; run e.g. `py -m pytest -q` and
`py scripts/audit_phase1.py`.

## What Phase 1 guarantees

- Every resume becomes a `ResumeProfile` with **exact text spans** and per-field
  confidence; **no span, no claim** — ungrounded items are dropped.
- Deterministic checks (no LLM): empty/broken resume, resume-vs-form CGPA
  mismatch, foreign contacts (template leftovers), and prompt-injection.
- Broken resumes **skip the LLM** (`extraction_skipped_llm=True`) and record the
  tokens/cost saved.
- Profiles below the confidence threshold, or with any flag, go to the **review
  queue** instead of the shortlist.
- Only `candidate_id` + the `<untrusted_resume_data>`-wrapped resume is sent to
  the model — no registration PII. Responses are cached on disk so re-runs make
  **zero redundant LLM calls**.

## Config

`.env` keys: `GEMINI_API_KEY`, `MODEL_NAME`, `MOCK_LLM`, plus optional
`DATA_DIR`, `DB_PATH`, `CACHE_DIR`, `MIN_RESUME_CHARS`, `CGPA_TOLERANCE`,
`REVIEW_CONFIDENCE_THRESHOLD`, `LLM_SEED`. See `ASSUMPTIONS.md` for every
threshold and why it was chosen.
