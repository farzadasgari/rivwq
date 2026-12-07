PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
YEARS_OPTION := $(if $(YEARS),--years $(YEARS),)
CURRENT_GEE_RUN = $(shell $(PY) pipeline/current_run.py gee)
GEE_READ_RUN = $(or $(RUN_ID),$(CURRENT_GEE_RUN))
MATCH_GEE_RUN = $(or $(GEE_RUN_ID),$(CURRENT_GEE_RUN))

.PHONY: scout width-cloud gate-c sites download-iv qc-iv qc-rules harden-manifest site-rules-iv gee-pilot gee-full gee-start gee-stop gee-status gee-checks roi-connectivity roi-flags roi-plan check test lint nocomments all step-01 step-02 step-03 step-04 step-05 step-06 step-07 step-08 step-09

check: lint test nocomments

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

nocomments:
	$(PY) tools/check_no_comments.py

step-01:
	$(PY) pipeline/01_fetch_usgs.py

step-02:
	$(PY) pipeline/02_extract_gee.py

step-03:
	$(PY) pipeline/03_build_table.py

step-04:
	$(PY) pipeline/04_audit_sample.py

step-05:
	$(PY) pipeline/05_run_validation.py

step-06:
	$(PY) pipeline/06_final_models.py

step-07:
	$(PY) pipeline/07_explain.py

step-08:
	$(PY) pipeline/08_regimes_uncertainty.py

step-09:
	$(PY) pipeline/09_figures_tables.py

all: step-01 step-02 step-03 step-04 step-05 step-06 step-07 step-08 step-09

scout:
	$(PY) pipeline/scout_stations.py

width-cloud:
	$(PY) pipeline/width_cloud.py

gate-c:
	$(PY) pipeline/gate_c.py

sites:
	$(PY) pipeline/freeze_sites.py
	$(PY) pipeline/freeze_sites.py --check-only

download-iv:
	$(PY) pipeline/download_usgs_iv.py

qc-iv:
	$(PY) pipeline/qc_usgs_iv.py --run-id $(RUN_ID)

qc-rules:
	$(PY) pipeline/qc_rule_counts.py --run-id $(RUN_ID)

harden-manifest:
	$(PY) pipeline/harden_manifest.py --run-id $(RUN_ID)

site-rules-iv:
	$(PY) pipeline/site_rules_iv.py

gee-pilot:
	$(PY) pipeline/02_extract_gee.py --mode pilot

gee-full:
	$(PY) pipeline/02_extract_gee.py --mode full --run-id $(RUN_ID) $(YEARS_OPTION)

gee-checks:
	$(PY) pipeline/gee_checks.py --run-id $(GEE_READ_RUN) --out $(OUT)

gee-start:
	mkdir -p data/interim/gee_logs
	nohup $(PY) pipeline/02_extract_gee.py --mode full --run-id $(RUN_ID) $(YEARS_OPTION) >> data/interim/gee_logs/$(RUN_ID).log 2>&1 & echo $$! > data/interim/gee_logs/$(RUN_ID).pid

gee-stop:
	kill -TERM $$(cat data/interim/gee_logs/$(RUN_ID).pid)

gee-status:
	$(PY) pipeline/gee_status.py --run-id $(GEE_READ_RUN) $(YEARS_OPTION)

roi-connectivity:
	$(PY) pipeline/roi_connectivity_survey.py --report-dir $(OUT)

roi-flags:
	$(PY) pipeline/roi_flags.py
	$(PY) pipeline/roi_flags.py --check-only

roi-plan:
	$(PY) pipeline/roi_plan.py

.PHONY: match
match:
	$(PY) pipeline/build_matched_table.py --gee-run-id $(MATCH_GEE_RUN)

.PHONY: match-audits
match-audits:
	$(PY) pipeline/matching_audits.py

.PHONY: gate-a
gate-a:
	$(PY) pipeline/gate_a_report.py --gee-run-id $(MATCH_GEE_RUN) $(if $(PREFIX),--prefix $(PREFIX),)

.PHONY: verify-gee
verify-gee:
	$(PY) pipeline/verify_gee.py --run-id $(GEE_READ_RUN) $(if $(COMPARE_RUN_ID),--compare-run-id $(COMPARE_RUN_ID),)

.PHONY: match-full
match-full:
	$(PY) pipeline/build_primary_tables.py --gee-run-id $(MATCH_GEE_RUN) $(if $(OUT_DIR),--out-dir $(OUT_DIR),)

.PHONY: full-reports
full-reports:
	$(PY) pipeline/full_run_reports.py --gee-run-id $(MATCH_GEE_RUN) $(if $(REPORT_DIR),--report-dir $(REPORT_DIR),)

.PHONY: overpass-tables
overpass-tables:
	$(PY) pipeline/build_overpass_tables.py --gee-run-id $(MATCH_GEE_RUN) $(if $(OUT_DIR),--out-dir $(OUT_DIR),)

.PHONY: overpass-reports
overpass-reports:
	$(PY) pipeline/overpass_reports.py --gee-run-id $(MATCH_GEE_RUN) $(if $(OVERPASS_DIR),--overpass-dir $(OVERPASS_DIR),) $(if $(REPORT_DIR),--report-dir $(REPORT_DIR),)

.PHONY: gate-table-audit
gate-table-audit:
	$(PY) pipeline/gate_table_audit.py

.PHONY: covariates-overpass
covariates-overpass:
	$(PY) pipeline/covariates_overpass.py $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(REPORT_DIR),--report-dir $(REPORT_DIR),)

.PHONY: validation-splits
validation-splits:
	$(PY) pipeline/validation_splits.py --out-dir $(OUT_DIR)

.PHONY: validation-features
validation-features:
	$(PY) pipeline/validation_features.py --splits-dir $(SPLITS_DIR) --out-dir $(OUT_DIR)

.PHONY: validation-budget-bench
validation-budget-bench:
	$(PY) pipeline/validation_budget.py --out-dir $(OUT_DIR) $(if $(QUICK),--quick,) $(if $(DRY_RUN),--dry-run,)

.PHONY: validation-budget-price
validation-budget-price:
	$(PY) pipeline/validation_budget_price.py --bench-dir $(BENCH_DIR) --splits-dir $(SPLITS_DIR) --features-dir $(FEATURES_DIR) --out-dir $(OUT_DIR)

.PHONY: validation-runner
validation-runner:
	$(PY) pipeline/validation_runner.py --$(MODE) --out-dir $(OUT_DIR) $(if $(SPLITS_DIR),--splits-dir $(SPLITS_DIR),) $(if $(JOB),--job $(JOB),) $(if $(RUN_ID),--run-id $(RUN_ID),) $(if $(RESUME),--resume,) $(if $(LEARNER),--learner $(LEARNER),) $(if $(TARGET),--target $(TARGET),) $(if $(WORKERS),--workers $(WORKERS),) $(if $(STOP_FACTOR),--stop-factor $(STOP_FACTOR),)

.PHONY: validation-runner-convergence
validation-runner-convergence:
	$(PY) pipeline/validation_runner.py --convergence-report $(RUN_DIR) --out-dir $(OUT_DIR)

.PHONY: gate-b-scoring
gate-b-scoring:
	$(PY) pipeline/gate_b_scoring.py --run-dir $(RUN_DIR) --splits-dir $(SPLITS_DIR) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(CONFIG_DIR),--config-dir $(CONFIG_DIR),) $(if $(RUN_REAL),--run-real,) $(if $(CHECK_ONLY),--check-only,)

.PHONY: ladder-rung
ladder-rung:
	$(PY) pipeline/ladder_rung.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(MODELS_RUN_DIR),--models-run-dir $(MODELS_RUN_DIR),) $(if $(SPLITS_DIR),--splits-dir $(SPLITS_DIR),) $(if $(RUN_REAL),--run-real,) $(if $(RESUME),--resume,) $(foreach w,$(WORKERS),--workers $(w))

.PHONY: ladder-scoring
ladder-scoring:
	$(PY) pipeline/ladder_scoring.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(MODELS_RUN_DIR),--models-run-dir $(MODELS_RUN_DIR),) $(if $(RUNG_RUN_DIR),--rung-run-dir $(RUNG_RUN_DIR),) $(if $(SPLITS_DIR),--splits-dir $(SPLITS_DIR),) $(if $(RUN_REAL),--run-real,)

.PHONY: sensitivity-scoring
sensitivity-scoring:
	$(PY) pipeline/sensitivity_scoring.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(MODELS_RUN_DIR),--models-run-dir $(MODELS_RUN_DIR),) $(if $(SPLITS_DIR),--splits-dir $(SPLITS_DIR),) $(if $(RUN_REAL),--run-real,)

.PHONY: rating-baseline
rating-baseline:
	$(PY) pipeline/rating_baseline.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(RATING_MODE),--mode $(RATING_MODE),) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(SPLITS_DIR),--splits-dir $(SPLITS_DIR),) $(if $(RUN_REAL),--run-real,)

.PHONY: out-of-time
out-of-time:
	$(PY) pipeline/out_of_time.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RESUME),--resume,) $(if $(WORKERS),--workers $(WORKERS),) $(if $(RUN_REAL),--run-real,)

.PHONY: out-of-time-scoring
out-of-time-scoring:
	$(PY) pipeline/out_of_time_scoring.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(REHEARSAL),--rehearsal,) $(if $(RUN_DIR),--run-dir $(RUN_DIR),) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RUN_REAL),--run-real,)

.PHONY: extension
extension:
	$(PY) pipeline/extension.py --$(if $(CHECK_ONLY),check-only,$(MODE)) $(if $(PACKAGE),--package $(PACKAGE),) $(if $(MACHINE),--machine $(MACHINE),) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RESUME),--resume,) $(if $(WORKERS),--workers $(WORKERS),) $(if $(E4_SHA256),--e4-sha256 $(E4_SHA256),) $(if $(RUN_REAL),--run-real,)

.PHONY: figures
figures:
	$(PY) pipeline/figures.py $(if $(FIGURE),--figure $(FIGURE),--all) $(if $(CHECK_ONLY),--check-only,) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RUN_REAL),--run-real,) $(if $(ALLOW_DIRTY),--allow-dirty,)

.PHONY: tables
tables:
	$(PY) pipeline/tables.py $(if $(TABLE),--table $(TABLE),--all) $(if $(CHECK_ONLY),--check-only,) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RUN_REAL),--run-real,) $(if $(ALLOW_DIRTY),--allow-dirty,)

.PHONY: supp-tables
supp-tables:
	$(PY) pipeline/supp_tables.py $(if $(TABLE),--table $(TABLE),--all) $(if $(CHECK_ONLY),--check-only,) $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(RUN_REAL),--run-real,) $(if $(ALLOW_DIRTY),--allow-dirty,)
