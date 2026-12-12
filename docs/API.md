# API

## HTTP

Start: `uvicorn api.risk_api:app --host 127.0.0.1 --port 8001` (HIMDAL runs exactly this).
Set `BCSC_MODEL_VERSION=v2` in the environment first to serve the v2 models
(see [MODEL.md](MODEL.md)); unset or `v1` serves v1. The response shape is the same.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | `{"ok": true}` once every artifact has loaded and passed its hash check |
| POST | `/api/risk/predict` | patient JSON | prediction JSON, or 422 / 500 |

### Request

Only `age` is required. Any other field may be omitted or `null` (unknown).
Fields not listed here are rejected.

| Field | Type | Accepted values |
|---|---|---|
| `age` | integer | 35–84 |
| `bmi` | number | ≥ 10 |
| `has_given_birth` | boolean | |
| `age_at_first_birth` | number | > 0 and ≤ `age`; only when `has_given_birth` is true |
| `is_postmenopausal` | boolean | ignored (treated as true) from age 55 |
| `menopause_type` | string | `natural`, `surgical`; only when `is_postmenopausal` is true |
| `currently_on_hrt` | boolean | only when `is_postmenopausal` is true |
| `first_degree_relatives_with_breast_cancer` | string | `0`, `1`, `2+` |
| `breast_density` | string | `almost entirely fat`, `scattered fibroglandular`, `heterogeneously dense`, `extremely dense` |
| `prior_breast_procedure` | boolean | |
| `last_mammogram_result` | string | `negative`, `false positive` |

### Response

| Key | Type | Meaning |
|---|---|---|
| `weighted_average` | float 0–1 | the served one-year risk (LR + GB average) |
| `logistic_regression`, `gradient_boosting` | float 0–1 | the two served models |
| `mlp`, `random_forest` | float 0–1 | weight 0; kept for compatibility, do not display |
| `model_version` | string | artifact set: `bcsc-v1-lr-gb-2026-11-04` or `bcsc-v2-lr-hgb-2026-12-12` |
| `warnings` | list of `{code, message}` | how the inputs were read; never blocks a result |

**Compatibility rule:** keys are only ever added, never removed or renamed.
`tests/test_contract.py` enforces this together with ten golden predictions.

### Warnings

| Code | When |
|---|---|
| `menopause_overridden_by_age` | age ≥ 55 with `is_postmenopausal: false` (BCSC codes 55+ as postmenopausal) |
| `menopause_inferred_from_age` | age ≥ 55 with menopausal status unknown |
| `out_of_training_distribution` | postmenopausal under 45: absent from the data, the result is an extrapolation |
| `many_unknown_fields` | 5 or more of the 11 inputs unknown |

### Errors

| Status | Cause | Body |
|---|---|---|
| 422 | invalid value, contradictory fields, unknown field | `{"detail": "<field>: <reason>"}` |
| 500 | an artifact failed to load or predict | `{"detail": "<reason>"}` |

## Python

```python
from bcsc_risk.inference.predictor import predict_patient, SUPMTError
from bcsc_risk.features.mapping import InputMappingError

result = predict_patient(patient_dict, verbose=False)   # same dict and keys as the HTTP API
```

`predict_patient` also accepts `first_degree_relatives_with_breast_cancer` as an
integer. `verbose=True` (the default) prints the probabilities for console use.
Related helpers: `bcsc_risk.inference.score.predict_risk_score` (0–100 relative
score and band) and `bcsc_risk.inference.structured.predict_patient_structured`
(relative risk against the training prevalence).

`import SUPMT` remains an alias of `bcsc_risk.inference.predictor`.
