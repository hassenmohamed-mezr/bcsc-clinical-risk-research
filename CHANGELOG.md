# Changelog

## 2.2.0 — 2026-12-12 · v2 becomes the default

- `BCSC_MODEL_VERSION` now defaults to `v2`; `v1` remains available for rollback.
- HIMDAL sample patient: 0.007211 (was 0.006983 with v1).
- New fixture `tests/fixtures/golden_cases_v2.json` locks the default outputs;
  `tests/conftest.py` keeps the v1 locks running under v1.

## 2.1.0 — 2026-12-12 · Model family v2

v1 stays the default and is unchanged (all v1 tests pass).

- `BCSC_MODEL_VERSION=v2` serves LR + HistGradientBoosting from `models/v2/`,
  selected by log-loss on per-exam cross-validation over train_full.
- Test split, read once after v2 was frozen: ROC-AUC 0.6454 vs 0.6435
  (+0.0019, 95% CI +0.0007 to +0.0031), log-loss 0.029795 vs 0.029814,
  calibration unchanged; v2 ahead in every subgroup checked.
- New: `bcsc_risk.data.thinning` (per-exam folds), `bcsc_risk.training.v2`,
  `bcsc_risk.inference.v2` (SHA-256-checked loading),
  `bcsc_risk.evaluation.compare_versions`, `tests/test_v2.py`.
- The relative risk score uses v2 parameters when v2 is active.

## 2.0.0 — 2026-12-12 · Package restructure

Predictions are identical to 1.1.0 (checked on 600 random patients, the encoded
matrices and the CV folds). The HTTP contract is unchanged.

- Code moved into the `bcsc_risk` package; `SUPMT.py` and `api/risk_api.py`
  remain as compatibility entry points.
- Old models load through import aliases (`bcsc_risk/_legacy.py`).
- New tests: 200-patient regression lock. `tests_extra/` merged into `tests/`.
- Documentation replaced by README plus four focused documents.
- Removed duplicate copies of the raw data and old narrative reports.
- Refitting the risk score in tests no longer rewrites its parameter file.

## 1.1.0 — 2026-12-12 · Safe fixes

- Age 55 or older is always coded postmenopausal (BCSC definition).
- Responses add `model_version` and `warnings`.
- Artifact metadata uses repository-relative paths; test-case path is configurable.
- Contract tests for the HTTP service.

## 1.0.0 — 2026-11-04

- Four calibrated models; served risk = LR + GB average; HTTP service for HIMDAL.
