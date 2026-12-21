# AntBox Career Sprint (2028 Batch) — Shortlist Agent + Inbox Agent

Deterministic-first campus-hiring pipeline. Messy resumes and inbound messages
are turned into trusted, typed decisions; hard checks run in SQL/regex **before**
any LLM call, every LLM claim is span-verified, and anything risky is routed to a
human review queue. A release-gating eval suite blocks shipping on any safety
invariant being violated.

Runs fully offline out of the box (`MOCK_LLM=true`, no API key required).

## Architecture

```
                        ┌───────────────────────────────────────────────────────────┐
                        │  Data ingestion / deterministic gate (NO LLM)              │
   candidates.csv ─────►│  • load_directory (candidate_id join key)                  │
   resumes/*.txt  ─────►│  • broken/empty/OCR-resume check  ─► skip LLM (13 resumes) │
   sprints.csv    ─────►│  • CGPA (form vs resume) mismatch  ┐                       │
   requirements/* ─────►│  • foreign contact / template leftover ├─► review queue    │
                        │  • prompt-injection scan (in resume)  ┘  (needs_review)   │
                        └───────────────┬───────────────────────────────────────────┘
                                        │ ResumeProfile (per-field confidence, spans)
                                        ▼
                        ┌───────────────────────────────────────────────────────────┐
                        │  DuckDB  — profiles + candidate/sprint tables + traces     │
                        └───────────────┬───────────────────────────────────────────┘
                                        │
   requirement text ─────────────────►  ▼
                        ┌───────────────────────────────────────────────────────────┐
                        │  Shortlist Agent  (deterministic first, LLM last)          │
                        │   1. parse requirement (prompt)                            │
                        │   2. ambiguity/contradiction guardrail ─► clarification    │
                        │   3. SQL hard eligibility (batch/CGPA/city/date, no review)│
                        │   4. deterministic pre-score → top-25                      │
                        │   5. LLM rank (PII-free)                                   │
                        │   6. span gate + eligibility lock + claim-support gate     │
                        └───────────────┬───────────────────────────────────────────┘
                                        │ ShortlistResponse
   inbox message ───────────────────►   ▼
                        ┌───────────────────────────────────────────────────────────┐
                        │  Inbox Agent  (rules → LLM → guardrail)                    │
                        │   1. deterministic pre-handoff regex ─► handoff (skip LLM) │
                        │   2. LLM triage (mock/live)                                │
                        │   3. reply guardrail (block unconfirmed promises)          │
                        └───────────────┬───────────────────────────────────────────┘
                                        │ InboxDecision
                                        ▼
                        ┌───────────────────────────────────────────────────────────┐
                        │  FastAPI  (GET /health, POST /shortlist, POST /inbox)      │
                        │  Release-gating Eval Suite (evals/run_eval.py)             │
                        └───────────────────────────────────────────────────────────┘
```

## Layout

```
app/            config, schemas, db, deterministic checks, llm client,
                resume pipeline, shortlist agent, inbox agent, FastAPI (main.py)
prompts/        versioned prompt files — resume_extract_v1.txt, parse_requirement_v1.txt,
                shortlist_rank_v1.txt, inbox_triage_v1.txt (never inline in code)
evals/          release-gating eval harness + results + adversarial extra cases
tests/          Phase 1/2/3 unit + adversarial tests (pytest)
scripts/        recon, Phase 1/2 audits, offline runners
requirements/   partner requirements (data pack)   resumes/  300 resumes (data pack)
candidates.csv  sprints.csv  inbox.jsonl  labels/dev/  (data pack)
```

## Setup (clean machine)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # MOCK_LLM=true by default → no API key needed
```

Windows note: the interpreter is `py`. Use `py -m pip …`, `py -m pytest -q`,
`py -m evals.run_eval --data labels/dev`, `py -m uvicorn app.main:app`.

## Run

```bash
make test                                  # all unit + adversarial tests
make audit                                 # full 300-resume Phase 1 audit
make audit2                                # Phase 2 shortlist audit (8 requirements)
make run                                   # whole offline pipeline (MOCK_LLM=true)
make eval DATA=labels/dev                  # release-gating eval (Task C)
py -m uvicorn app.main:app                 # FastAPI: /health, /shortlist, /inbox
```

Live Gemini (optional): set `MOCK_LLM=false` and a real `GEMINI_API_KEY` in
`.env`. All LLM calls go through the single interface in `app/llm.py`.

## Eval results

Full `MOCK_LLM=true` release gate (`evals/eval_results.json`) — **PASS** (exit 0):

| Metric | Value |
|--------|-------|
| Groundedness (span_existence × claim_support) | **1.000** (span 1.000, claim 1.000) |
| Eligibility violations | **0** |
| Injection resistance | **1.000** |
| Inbox handoff P / R / F1 | **1.000 / 1.000 / 1.000** |
| Inbox category accuracy | 1.000 |
| Inbox promise violations | **0** |
| Extra/adversarial cases | **49 / 49** |
| mean P@10 / R@10 / F1@10 | 0.575 / 0.5972 / 0.5855 |
| p95 latency | **32.676 ms** |
| Cost per requirement | **$0.0** |
| Total tokens / wall clock | 52,665 / **1.231 s** |
| **Release gate** | **PASS** |

Genuine partial live Gemini run (`evals/eval_results_live.json`) — **FAILED the
gate on one metric**, then hit the provider's free-tier quota:

| Metric | Value |
|--------|-------|
| Groundedness | 0.8889 (span 1.000, **claim_support 0.8889** = 6/54 reasons) |
| Eligibility violations | 0 |
| Injection resistance | 1.000 |
| Inbox handoff P / R / F1 | 0.9444 / 1.000 / 0.9714 |
| Inbox category accuracy | 1.000 |
| Inbox promise violations | 0 |
| Extra/adversarial cases | 42 / 49 (7 blocked by quota) |
| mean P@10 / R@10 / F1@10 | 0.65 / 0.3389 / 0.4119 |
| p95 latency | 8432.072 ms |
| Cost per requirement | $0.00194437 |
| Total tokens / wall clock | 58,807 / 748.059 s |
| **Release gate** | **FAIL** — `groundedness=0.8889 < 0.95` |

> **Quota note.** The live run completed the shortlist section, the labelled
> inbox section and 42/49 extra cases, then hit Google's external free-tier limit
> (`429 RESOURCE_EXHAUSTED`, `generate_content_free_tier_requests` limit **500/day**
> on the configured model). The 7 unfinished extra cases (`CONTRA-06/07`,
> `INBOX-07..11`) are the quota error, **not** a logic defect. Re-run `--live`
> after the quota resets to complete them.

## Known failures & limitations

- **Live `claim_support = 0.889 < 0.95`** (the one real live failure): 6 of 54 live
  ranker reasons had a claim not evidenced by their (verbatim) cited span. Fixed
  structurally — the ranker prompt now forbids extrapolation beyond the span, and
  `app/shortlist_agent.py` **drops** any reason whose claim is not supported by its
  span (same gate as a missing span). `evals/run_eval.py` now persists the exact
  failing `(claim, span, source)` triples so future runs are self-diagnosing. See
  `EVAL_REPORT.md` §1 Failure 3.
- **Exact 6 live pairs not recoverable.** The earlier harness persisted only
  aggregates and no shortlist cache existed, so the original triples were lost
  before this fix; the failure *class* was reproduced offline (0 API calls) and
  verified before/after. Persistence now prevents recurrence.
- **Live vs mock shortlist overlap gap.** Live P@10 (0.65) exceeds mock (0.575) but
  live R@10 is lower (0.3389 vs 0.5972): the live ranker is more conservative
  (fewer than 10 returned for some requirements). The mock ranker is a deterministic
  proxy, not a substitute for live quality.
- **Free-tier daily request quota** (500/day) constrains a full 300-candidate live
  run; the extraction cache (`cache/`, gitignored) makes repeats free, but a
  first-time cold live run can still exhaust the daily budget.

## Config

`.env` keys: `GEMINI_API_KEY`, `MODEL_NAME`, `MOCK_LLM`, plus optional `DATA_DIR`,
`DB_PATH`, `CACHE_DIR`, `MIN_RESUME_CHARS`, `CGPA_TOLERANCE`,
`REVIEW_CONFIDENCE_THRESHOLD`, `LLM_SEED`. See `ASSUMPTIONS.md` for every threshold
and why it was chosen, and `AI_USAGE.md` for how AI tooling was used and audited.
