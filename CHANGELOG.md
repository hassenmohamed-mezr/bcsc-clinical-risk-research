# Changelog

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
