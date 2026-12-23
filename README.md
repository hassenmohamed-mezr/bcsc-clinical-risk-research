# BCSC Clinical Risk

One-year breast-cancer risk from routine clinical risk factors, trained on the
[Breast Cancer Surveillance Consortium (BCSC) risk-factor dataset](https://www.bcsc-research.org/datasets/rfdataset/dataset),
served over HTTP as the clinical tool of [Heimdall](https://github.com/hassenmohamed-mezr/heimdall_it_all).

> **Research prototype.** Not a medical device, not clinically validated, and not
> a substitute for clinical judgement. Use synthetic or de-identified data only.

## At a glance

| | |
|---|---|
| Input | 11 clinical fields (age, BMI, parity, menopause, HRT, family history, breast density, prior procedure, last mammogram) |
| Output | Probability of a breast-cancer diagnosis within one year of a screening mammogram |
| Model | Average of a calibrated logistic regression and a calibrated gradient-boosting model |
| Versions | v2 (default) and v1 (`BCSC_MODEL_VERSION=v1`, rollback), same response shape |
| Held-out test (597,859 exams) | ROC-AUC v1 **0.644**, v2 **0.645**; calibration slope 0.97, observed/expected 0.98–0.99 |
| Reference | Barlow et al. 2006 reported c-statistics of 0.631 (pre-) and 0.624 (postmenopausal) on the same data |

Discrimination is modest by nature: ten coarse risk factors rank women only
weakly, while the probabilities are well calibrated. See [docs/MODEL.md](docs/MODEL.md).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-api.txt                  # pinned; the models are scikit-learn 1.9.1 pickles
uvicorn api.risk_api:app --host 127.0.0.1 --port 8001
```

```bash
curl -X POST http://127.0.0.1:8001/api/risk/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 55, "bmi": 27.5, "is_postmenopausal": true, "breast_density": "heterogeneously dense"}'
```

```json
{"logistic_regression": 0.0070, "gradient_boosting": 0.0057, "mlp": 0.0050, "random_forest": 0.0053,
 "weighted_average": 0.0064, "model_version": "bcsc-v2-lr-hgb-2026-12-12",
 "warnings": [{"code": "many_unknown_fields", "message": "7 of 11 inputs are unknown; the estimate leans on age."}]}
```

From Python:

```python
from bcsc_risk.inference.predictor import predict_patient

result = predict_patient({"age": 62, "breast_density": "extremely dense"}, verbose=False)
print(f"{result['weighted_average']:.2%}")   # 0.65%
```

Every field except `age` may be omitted or `null` (unknown). The full contract,
the accepted values and the warning codes are in [docs/API.md](docs/API.md).

## How it works

```
11 human fields ──► features.mapping ──► BCSC codes ──► features.encoders ──► calibrated models ──► weighted average
 (validated)         (age ≥ 55 → postmenopausal)        (one-hot / ordinal)    (LR, GB; MLP, RF weight 0)
```

1. **Mapping** turns human answers into BCSC category codes, rejects invalid
   combinations and reports how inputs were interpreted (`warnings`).
2. **Encoding** applies encoders fitted on the training split only.
3. **Prediction** runs four sigmoid-calibrated models; the served risk is the
   weighted average set in `bcsc_risk/inference/settings.py`. By default the two
   served models are v2 from `models/v2/` (per-exam cross-validation,
   HistGradientBoosting); `BCSC_MODEL_VERSION=v1` restores v1. See [docs/MODEL.md](docs/MODEL.md).

## Repository layout

```
bcsc_risk/            the package
  data/               raw → CSV conversion, train/val/test splits, split loader
  features/           human-input mapping, encoders, encoder fitting
  training/           v1 training (config, weighted CV, thresholds) and v2.py
  evaluation/         bootstrap CIs, ensemble weights, score bands, v1 vs v2
  inference/          predictor, settings, relative risk score, structured output
  serving/            FastAPI service
models/               v1 artifacts (trained/, preprocessing/, risk_score/) and v2/, each with SHA-256
data/                 BCSC splits (raw file not redistributed, see docs/DATA.md)
outputs/              metrics, predictions and plots produced by the pipeline
experiments/          Barlow 2006 two-model replication
apps/                 Tkinter desktop GUIs
scripts/              case-suite and input-scan harnesses
tests/                unit, contract, behaviour-lock and regression tests
api/risk_api.py, SUPMT.py   compatibility entry points (used by Heimdall)
```

## Documentation

| Document | Covers |
|---|---|
| [docs/DATA.md](docs/DATA.md) | Dataset, variables and codes, splits, known caveats |
| [docs/MODEL.md](docs/MODEL.md) | Training, calibration, results, limitations (model card) |
| [docs/API.md](docs/API.md) | HTTP and Python contract, input values, warnings, errors |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Setup, pipeline commands, tests, artifacts, conventions |
| [CHANGELOG.md](CHANGELOG.md) | What changed between versions |

## Testing

```bash
pip install -e ".[api,dev]"
pytest
```

The suite pins the API contract, ten golden predictions and 200 regression
patients, so any refactor that changes an output fails.

## Credits and licence

Data: Breast Cancer Surveillance Consortium; cite Barlow WE et al.,
*J Natl Cancer Inst* 2006;98(17):1204–14 and acknowledge the BCSC funding source
as their terms require. Code: Apache-2.0 (see [LICENSE](LICENSE)).
