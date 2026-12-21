# AntBox Career Sprint — Shortlist + Inbox Agent
# Phase 0 + Phase 1 + Phase 2 + Phase 3. The interpreter is auto-detected; on
# Windows `py` is preferred, then `python3`, then `python`.

PY ?= $(shell command -v py 2>/dev/null || command -v python3 2>/dev/null || echo python)
DATA ?= labels/dev

.PHONY: help install test audit run audit2 eval clean

help:
	@echo "make install   - install pinned dependencies"
	@echo "make test      - run the unit + adversarial tests (Phase 1 + Phase 2 + Phase 3)"
	@echo "make audit     - run the full 300-resume Phase 1 audit"
	@echo "make audit2    - run the Phase 2 shortlist agent audit (all 8 requirements)"
	@echo "make run       - run the full offline pipeline (MOCK_LLM=true)"
	@echo "make eval DATA=labels/dev - release-gating evals (Task C)"

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

audit:
	$(PY) scripts/audit_phase1.py

audit2:
	$(PY) scripts/audit_phase2.py

run:
	$(PY) scripts/run_phase1.py

# Release-gating eval suite (Task C). Respects MOCK_LLM; pass `--live` via EVAL_ARGS.
eval:
	$(PY) -m evals.run_eval --data $(DATA) $(EVAL_ARGS)

clean:
	$(PY) -c "import shutil,glob,os; [shutil.rmtree(p,ignore_errors=True) for p in ['cache','.pytest_cache']]; [os.remove(f) for f in glob.glob('*.duckdb')+glob.glob('*.duckdb.wal') if os.path.exists(f)]"
