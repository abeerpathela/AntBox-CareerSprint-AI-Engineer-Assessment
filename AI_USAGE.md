# AI_USAGE

Tracks how AI assisted the build, per phase, for auditability.

## How to log an entry
Each row records the phase, what the AI tool produced, and how a human verified it.
Keep it factual: what was generated, how it was checked, and any bug that was caught.

## Tools used
- **AI coding assistant (TraeCode / DeepSeek-V4.1-Flash)** for drafting code, tests,
  prompts, audits and these docs.
- **Google Gemini (`gemini-2.5-flash` family)** as the graded application LLM,
  reached only through the single interface `app/llm.py` (never called directly by
  feature code).

## Log

| Phase | Component | AI assistance | Verified by |
|-------|-----------|---------------|-------------|
| 0 | Recon (`scripts/recon_phase0*.py`) | Drafted stdlib census scripts to profile the pack | Ran against the real 300-resume pack; counts match on disk |
| 1 | `app/schemas.py`, `app/config.py` | Drafted Pydantic v2 models and the settings loader | `py -m pytest -q` + import smoke test |
| 1 | `app/deterministic.py` | Drafted regex/heuristic checks (broken, CGPA, foreign, injection, span verify) | Unit tests + full 300-resume audit on real defects |
| 1 | `app/llm.py` + `prompts/resume_extract_v1.txt` | Drafted swappable LLM client + deterministic mock | Offline mock run produces grounded spans |
| 1 | `app/resume_pipeline.py`, `app/db.py` | Drafted pipeline, caching, DuckDB persistence | `scripts/audit_phase1.py` 300-resume audit |
| 2 | `app/requirement.py` + `prompts/parse_requirement_v1.txt` | Drafted requirement parser + contradiction guardrail | `scripts/audit_phase2.py`; REQ-04/REQ-06 → clarification |
| 2 | `app/shortlist_agent.py` + `prompts/shortlist_rank_v1.txt` | Drafted SQL eligibility, pre-score, ranker, span verifier | Eval: `eligibility_violations=0`, groundedness checks |
| 3 | `app/inbox_agent.py` + `prompts/inbox_triage_v1.txt` | Drafted deterministic rules, triage, promise guardrail | 60 labelled inbox messages + adversarial cases |
| 3 | `evals/run_eval.py`, `evals/extra_cases.json` | Drafted the release-gating harness + 49 adversarial cases | `make eval` gate on mock + partial live |
| 4 | `EVAL_REPORT.md`, `README.md`, `ASSUMPTIONS.md`, this file | Drafted documentation from real traces | Every number re-derived from `logs/traces.jsonl`, `evals/*.json`, audits |
| 5 | `app/deterministic.py::claim_supported`, agent gate | Drafted the two-level claim matcher + post-LLM gate | 4 regression tests incl. the negative `"Led a 10-person ML team"` case |

## Guardrails followed
- Prompts live in `prompts/*.txt`, never as string literals in code.
- Resume / inbox instructions are treated strictly as untrusted data.
- No PII (form email/name) is sent to the model.
- All LLM output is span-verified before it is stored.

## Where the AI tool was wrong (and how we caught & fixed it)

Concrete bugs drafted by the AI assistant, each caught by a test/audit and fixed:

1. **Broken `_read_prompt_text` / prompt-loading path.** The first draft read prompt
   files with a path that did not resolve under the package layout. Caught by the
   300-resume audit failing on the first extraction; fixed by resolving prompts via
   `settings.prompts_dir`.
2. **Naive broken-resume detector missing the OCR files.** The draft only flagged
   empty files and `Page N of M` stubs, so OCR-garbled resumes (`~`, `A|B` mash,
   e.g. `S0211`, `S0297`) went to the model. Caught by the audit showing only a
   fraction of the expected broken count; fixed by extending `_broken_reason()` to
   flag `\ufffd`, `~`, `[A-Za-z]\|[A-Za-z]`, 12+ repeated chars and ≥8 non-printable
   chars — now all **13** broken resumes are skipped.
3. **`harass\b` missing inflections in the inbox complaint rule.** The draft used
   word-boundary stems that matched `harass` but not `harassment`/`escalate`, so
   `INBOX-13` (a complaint) fell through to `other` (`48/49`). Caught by the extra
   inbox cases; fixed by switching to `\w*` inflections (`harass\w*`, `threat\w*`,
   `escalat\w*`, …) → `49/49`.
4. **Eval harness wiping the cache and burning live calls.** The first harness
   rebuilt all profiles in-process each run, re-extracting 300 resumes every time
   and exhausting the live daily quota. Caught by the 748 s live wall-clock and the
   429s; fixed with a persistent `cache/` keyed by
   `(mode, model, parser, prompt-hash, resume-hash)` — a re-run now makes **0** new
   LLM calls (`CACHE_HITS=287`).
5. **Over-strict `claim_supported()` false negatives.** The first matcher rejected
   valid trivial matches (`PostgreSQL`/`SQL`, `FastAPI`/`API`, `built`/`building`).
   Caught by the live `claim_support=0.889`; fixed with a curated one-way alias map
   + ≥4-char shared-stem rule, with a negative test proving real hallucinations
   (`"Led a 10-person ML team"` vs `"Python, Docker"`) **still fail**.

Each fix ships with a regression test or audit assertion, and every claim above is
re-derivable from the in-repo artifacts (`logs/traces.jsonl`, `evals/*.json`,
`tests/`, `scripts/audit_phase*.py`).
