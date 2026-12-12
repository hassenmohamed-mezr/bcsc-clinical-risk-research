# Development

## Setup

```bash
python -m venv .venv && . .venv/bin/activate     # Python 3.12+; HIMDAL uses 3.14
pip install -e ".[api,train,dev]"
pytest                                            # about 30 s
```

Versions are pinned on purpose: the artifacts are scikit-learn 1.9.1 pickles, and
another version logs a warning and may not load.

## Pipeline

Run from the repository root, in this order. Each step reads the previous
step's files and never touches the test split, except the last one.

| Step | Command | Writes |
|---|---|---|
| 1. Convert raw file | `python -m bcsc_risk.data.convert data/01_raw/risk.txt data/01_raw/risk.csv` | `data/01_raw/risk.csv` |
| 2. Drop excluded columns | `notebooks/03_preprocessing/drop.ipynb` | `data/02_interim/risk_filtered.csv` |
| 3. Original split | `python -m bcsc_risk.data.split_original` | `train_full.csv`, `test.csv` |
| 4. Validation split | `python -m bcsc_risk.data.split_validation` | `train.csv`, `val.csv` |
| 5. Fit encoders | `python -m bcsc_risk.features.fit` | `models/preprocessing/` |
| 6. Train and calibrate | `python -m bcsc_risk.training.train [--models mlp]` | `models/trained/`, `outputs/training/` |
| 7. Thresholds | `python -m bcsc_risk.training.thresholds` | `outputs/training/metrics/` |
| 8. Uncertainty, weights | `python -m bcsc_risk.evaluation.uncertainty` then `…ensemble_weights` | `outputs/evaluation/` |
| 9. Score bands | `python -m bcsc_risk.evaluation.risk_bands` | `outputs/risk_score/` |

Steps 5 and 6 overwrite the served artifacts. Do them on a branch, bump
`MODEL_VERSION` in `bcsc_risk/inference/settings.py`, and regenerate the test
fixtures only after deciding the new outputs are intended.

Checks that do not write anything: `python -m bcsc_risk.data.load`,
`python -m bcsc_risk.training.cv --with-train`, `python -m bcsc_risk.inference.predictor`.

## Artifacts

`models/trained/<model>_metadata.json` stores, with paths relative to the
repository root, the encoder each model needs and the SHA-256 of both files.
The predictor refuses to start if a hash does not match.

The pickles were written when the code lived in `src/`.
`bcsc_risk/_legacy.py` maps those module paths to the new ones at import time,
so the files load unchanged. Artifacts trained from now on record the new paths;
once every artifact is retrained, the legacy map can go.

## Tests

| File | Protects |
|---|---|
| `test_contract.py` | HTTP keys, types, 422 cases, ten golden predictions |
| `test_regression.py` | exact outputs, warnings and scores for 200 random patients |
| `test_menopause_rule.py` | the age ≥ 55 rule and the warnings |
| `test_preprocessing.py`, `test_training_*.py` | mapping, encoders, weighted CV, training configuration |
| `test_risk_score.py`, `test_structured.py`, `test_sanity.py` | score wrapper and monotonic behaviour |
| `test_barlow_modified.py` | the replication experiment never reads the test split |

Five tests need `tests/fixtures/BCSC_SUPMT_60_test_cases.json` (or the
`BCSC_CASES_PATH` variable) and are skipped without it. `scripts/run_case_suite.py`
runs the same 60 cases and writes a CSV report.

## Rules

- `count` is a weight, never a feature, and goes to every `fit` and every metric.
- Fit anything learned (encoders, scalers, calibrators) on `train` only.
- The test split is spent. New model choices are made with cross-validation.
- The HTTP response may gain keys, never lose or rename them.

## HIMDAL integration

HIMDAL pins this repository as the `components/clinical` submodule, installs
`requirements.txt` plus FastAPI into its own environment, and starts
`uvicorn api.risk_api:app` on port 8001. Its launcher hashes `requirements.txt`,
so editing that file rebuilds the environment on every HIMDAL machine; API-only
dependencies belong in `requirements-api.txt`. Before updating the pin, run
`python scripts/smoke_test.py` in HIMDAL against the running system.

## Next (Phase 3)

1. Per-exam train/validation split and folds (binomial thinning of `count`).
2. Model selection by log-loss; HistGradientBoosting with weight-aware leaf sizes
   in place of GB, RF and MLP.
3. Retrain, compare by cross-validation, release as `artifacts v2` behind
   `MODEL_VERSION`, keep v1 available for rollback.
