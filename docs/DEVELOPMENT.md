# Development

## Setup

```bash
python -m venv .venv && . .venv/bin/activate     # Python 3.12+; HIMDAL uses 3.14
pip install -e ".[api,train,dev]"
pytest                                            # about 30 s; use pytest, not unittest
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

v2 replaces steps 4–9 with two commands (about 25 minutes on two cores):

| Step | Command | Writes |
|---|---|---|
| v2 build | `python -m bcsc_risk.training.v2` then `python -c "from bcsc_risk.training.v2 import write_score_parameters; write_score_parameters()"` | `models/v2/`, `outputs/v2/cv_search.csv`, `oof_predictions.csv` |
| v1 vs v2 on test | `python -m bcsc_risk.evaluation.compare_versions` | `outputs/v2/test_*.csv` |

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
| `test_v2.py` | per-exam folds, v2 artifact hashes, the v2 default and its ten golden outputs |

`tests/conftest.py` runs the suite with `BCSC_MODEL_VERSION=v1`, because most
tests lock the v1 artifacts; `test_v2.py` starts its own processes for v2.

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

## Model family in HIMDAL

v2 is the default; HIMDAL needs no setting. HIMDAL's smoke-test baseline for the
sample patient is 0.007211 (v2; v1 gives 0.006983).

Rollback to v1: set `BCSC_MODEL_VERSION=v1` in the environment that runs
`start.bat` (PowerShell: `$env:BCSC_MODEL_VERSION = "v1"`; permanently:
`setx BCSC_MODEL_VERSION v1` and open a new terminal), restart, and re-record the
baseline with `py scripts\smoke_test.py --record`. HIMDAL's launcher passes the
shell environment, not its `.env`, to the clinical service.

## Next

- Retire MLP and random forest from the response once every client ignores them,
  then drop `bcsc_risk/_legacy.py` with the v1 artifacts.
- Combine the clinical risk with the mammography score; that, not more tuning,
  is where accuracy can still move.
