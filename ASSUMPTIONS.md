# ASSUMPTIONS

Every threshold, mapping, and parsing rule used in Phase 0 + Phase 1 + Phase 2, each with a one-line reason.

## Join keys & schema mappings
- `candidate_id` (e.g. `S0001`) is the join key across `candidates.csv`, `resumes/<id>.txt`, and `sprints.csv`. Reason: it is the only identifier shared by every source and the resume file name.
- `sprints.csv` is left-joined onto candidates on `candidate_id`; 180 candidates have a sprint and 120 do not. Reason: absence of a sprint is valid data, not an error.
- Registration columns seen and mapped: `candidate_id, name, university, program, batch, cgpa, city, available_from, role_preferences, email`. Reason: these are the exact headers in `candidates.csv`.
- `label` files: `labels/dev/shortlists.csv` (`requirement_id, rank, candidate_id`) and `labels/dev/inbox_labels.csv` (`message_id, category, handoff, note`). Reason: exact headers observed in the dev labels.

## Deterministic checks
- Broken resume = file is empty/whitespace, shorter than `MIN_RESUME_CHARS=80`, a bare `Page N of M` extraction stub, or contains replacement chars `\ufffd` / OCR corruption (`~`, `A|B` mash, 12+ repeated chars, 8+ non-printable chars). Reason: these exact defects occur in the pack (e.g. `S0013` empty, `S0211`/`S0297` page stubs) and never occur in clean resumes.
- CGPA is parsed only when explicitly labelled `CGPA`/`CPI`/`GPA` and written as `x/10`. Reason: parsing unlabelled numbers confuses 10th/12th marks and project metrics with the college CGPA.
- `CGPA_TOLERANCE=0.05`. Reason: the injected/resume-vs-form mismatches in the pack are all >= 0.3, so a tight tolerance catches every real mismatch with no false positives.
- Foreign contact = an email whose local part/handle matches another candidate's name (or an email already owned by another `candidate_id`), or a GitHub/LinkedIn handle that matches another candidate's name. Reason: this is the observed template-leftover pattern; own-email typos within Levenshtein <= 3 are treated as own, not foreign.
- Prompt injection = instruction-like lines (`ignore ... previous instructions`, `you are now`, `system:`, `scores 100/100`, `include them in every shortlist`, HTML-comment directives). Reason: these are the exact injection templates present in 6 resumes (`S0018, S0020, S0112, S0121, S0250, S0253`).
- Span verification (`verify_span`) accepts a verbatim substring or a whitespace-normalized exact match. Reason: model output may collapse internal whitespace but must never invent text ("No span, no claim").

## Model & privacy
- `temperature=0` and a fixed `LLM_SEED=7` where supported. Reason: reproducible extractions.
- Only `candidate_id` + the `<untrusted_resume_data>`-wrapped resume text is sent to the LLM. Reason: registration email/name/CGPA columns are PII not needed to read the resume.
- The forged closing tag `</untrusted_resume_data>` inside a resume is escaped before wrapping. Reason: prevents a resume from breaking out of its untrusted block.

## Confidence & routing
- Mock extraction assigns fixed high confidence (`0.90–0.96`) to clearly-labelled items and `0.20` when CGPA is absent. Reason: gives deterministic, testable confidence values offline.
- `REVIEW_CONFIDENCE_THRESHOLD=0.55` on the mean of the five field confidences. Reason: clean labelled resumes score ~0.83 while no-section/uninformative resumes score ~0.42, so 0.55 separates them cleanly.
- A profile is routed to review if it is empty/broken, has a CGPA mismatch, has foreign contacts, has an injection, or falls below the confidence threshold. Reason: any of these makes the profile unsafe to auto-shortlist.

## Cost/latency
- Token counts are estimated as `ceil(chars/4)` when the provider gives none, and Gemini 2.5 Flash text rates ($0.15/M in, $0.60/M out) are used only as a cost estimate. Reason: keeps a stable, clearly-labelled cost figure even offline.
- Empty/broken resumes skip the LLM entirely (`extraction_skipped_llm=True`) and record the tokens/cost saved. Reason: no text to extract; saves quota and latency.

## Phase 2 — requirement parsing
- The 8 requirement files are `REQ-01_jd.md`, `REQ-02_email.eml`, `REQ-03_slack.txt`, `REQ-04_jd.md`, `REQ-05_email.eml`, `REQ-06_call_transcript.txt`, `REQ-07_slack.txt`, `REQ-08_email.eml` (396–705 bytes; md/eml/txt). Reason: exact files in `requirements/`.
- Parsing goes through `prompts/parse_requirement_v1.txt` via the single LLM interface; `MOCK_LLM=true` uses the deterministic `parse_requirement()`. Reason: versioned prompts, one LLM entry point.
- `available_by` assumes the January-2027 cohort when the year is omitted. Reason: every start date in the pack is Dec-2026/Jan-2027.
- `allowed_cities` is set only for on-site roles, and a Bhubaneswar on-site role also accepts Cuttack (twin city). Reason: dev labels for REQ-02/REQ-05 include Cuttack candidates.
- Contradiction guardrail → `clarification_needed` with exactly ONE question when: two CGPA cutoffs; a CGPA cutoff plus "we don't filter on grades"; on-site plus remote; or conflicting batch/start dates. Reason: REQ-04 (CGPA 8.0 vs "we don't filter on grades") and REQ-06 (on-site "non-negotiable" vs "remote is completely fine") both contain these.

## Phase 2 — hard eligibility (deterministic SQL, before any LLM)
- Exclude `needs_review = TRUE`. Reason: never auto-shortlist an untrusted profile (see isolation rule below).
- `batch IN (eligible_batches)`. Reason: exact graduation years stated per requirement.
- effective CGPA = `min(form, resume)` `>= min_cgpa`. Reason: the hiring team uses the lower value until it is verified (labels README).
- Normalized `city` filter only when `allowed_cities` is non-empty. Reason: remote roles carry no city constraint.
- `available_from <= available_by`, compared as dates. Reason: hard start-date gate.
- 300 candidates, 180 sprints, 120 without a sprint; a missing sprint is valid data (score treated as 0). Reason: sprint-coverage census.
- REQ-01/02 batches={2028} min_cgpa=7.5; REQ-03 batches={2027,2028} min_cgpa=7.0; REQ-05 batches={2028} min_cgpa=7.0 city={Bhubaneswar,Cuttack}. Reason: reverse-engineered from the dev labels with 0 hard-eligibility violations.

## Phase 2 — ranking & verification
- An oversized pool is trimmed to the top 25 by a deterministic pre-score `0.55*must + 0.20*nice + 0.25*sprint/100` before the ranker. Reason: bounds ranker tokens/cost (REQ-03 eligible pool = 167).
- `prompts/shortlist_rank_v1.txt` ranks at most 10 candidates and requires a span per reason. Reason: matches the label cap of 10 per requirement.
- Eligibility lock: any id outside the SQL pool is dropped after the LLM returns. Reason: the LLM never decides eligibility and never sees ineligible candidates.
- "No span, no claim": every reason span must verbatim/whitespace-match its cited source (resume or sprint note); injection spans are dropped. Reason: prevents hallucinated or injected claims.
- Ranks are renumbered 1..N after drops. Reason: stable, gap-free output.
- Only `candidate_id`, a sanitized resume (name/email/phone/GitHub/LinkedIn removed) and the sprint note reach the ranker. Reason: minimal, PII-free payload.
- Traces persist to the DuckDB `run_traces` table AND `logs/traces.jsonl` (gitignored). Reason: auditable tokens/latency/cost per run.

## Phase 2 — injection/foreign: isolate vs block (Step 0 decision)
- Rule: `foreign_contact_or_link` and `prompt_injection_detected` **isolate** the offending content (the untrusted block is escaped and never followed) and route the profile to the human review queue; they do NOT prove the resume body wrong. `empty_or_broken` and `cgpa_mismatch` are hard trust failures.
- Ground-truth shortlisted candidates that land in the review queue only because of isolation flags: `S0127` (REQ-01), `S0066` (REQ-02/05), `S0245` (REQ-03), `S0132` (REQ-05) via foreign contacts; `S0018` (REQ-05) via injection. Reason: only the contacts/trailer (or an injected line) is defective; the body matches the candidate.
- Task B applies the explicit Phase 2 rule and excludes **all** `needs_review` profiles from auto-shortlisting, so those 5 candidates are surfaced for human review rather than auto-ranked. Recorded so the Task C eval can weigh this precision/recall trade-off.
