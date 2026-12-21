# ASSUMPTIONS

Every threshold, mapping, and parsing rule used in Phase 0 + Phase 1, each with a one-line reason.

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
