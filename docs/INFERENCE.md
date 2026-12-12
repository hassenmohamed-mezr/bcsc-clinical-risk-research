# Inference

## Entry Point

- `SUPMT.py`
- Configuration: `SUPMT_CONFIG.py`

## Artifact Loading

`SUPMT.py` loads once and caches:

- `RawInputMapper` from `models/preprocessing/raw_input_mapping.json`
- per-model preprocessing pipelines from metadata `encoder_artifact`
- calibrated model artifacts from `models/trained/logistic_regression_calibrated.joblib` (and corresponding artifacts for the other models)

It validates feature order, artifact hashes, and encoder family compatibility.

Evidence: `SUPMT.py::_load_system`.

## Input Schema

Human input fields:

- `age`
- `bmi`
- `has_given_birth`
- `age_at_first_birth`
- `is_postmenopausal`
- `menopause_type`
- `currently_on_hrt`
- `first_degree_relatives_with_breast_cancer`
- `breast_density`
- `prior_breast_procedure`
- `last_mammogram_result`

Missing fields are normalized to `None`.

Evidence: `SUPMT.py::_normalize_patient`, `src/preprocessing/raw_input_mapping.py`.

## Validation

Validation is implemented in `human_to_interface_record()` and rejects:

- out-of-range age
- non-integer age
- BMI below 10
- unsupported strings
- contradictory birth fields
- invalid conditional menopause fields
- invalid boolean fields

Menopausal status follows the BCSC codebook (`menopaus` 1 = "postmenopausal or
age >= 55"): for age 55 or older the record is always coded postmenopausal,
whatever `is_postmenopausal` says. The training data has no other code at those
ages.

`input_warnings()` returns non-blocking notes for a valid record:
`menopause_overridden_by_age`, `menopause_inferred_from_age`,
`out_of_training_distribution` (postmenopausal under 45, absent from the data)
and `many_unknown_fields` (5 or more of the 11 inputs unknown).

Evidence: `src/preprocessing/raw_input_mapping.py`.

## Mapping and Preprocessing

1. Human fields → interface codes
2. `RawInputMapper.transform_frame()` → BCSC codes
3. Per-model `ColumnTransformer.transform()` → encoded matrix

Encoders are loaded, not refitted.

## Model Predictions

Each calibrated model returns `predict_proba`; the positive class (`cancer=1`) probability is extracted with `positive_class_probability()`.

## Aggregation

`SUPMT_CONFIG.MODEL_WEIGHTS` is the single source of truth. The current runtime weights are `logistic_regression=1.0`, `gradient_boosting=1.0`, `mlp=0.0`, and `random_forest=0.0`.

```python
weighted_average = sum(predictions[name] * MODEL_WEIGHTS[name]) / sum(MODEL_WEIGHTS.values())
```

Weights are validated for finiteness, non-negativity, and positive sum.

## Final Output

`predict_patient(patient, *, verbose=True)` returns:

| Key | Type | Notes |
|---|---|---|
| `logistic_regression`, `gradient_boosting`, `mlp`, `random_forest` | float 0..1 | per-model probability |
| `weighted_average` | float 0..1 | `MODEL_WEIGHTS` average (LR and GB today) |
| `model_version` | str | `SUPMT_CONFIG.MODEL_VERSION` |
| `warnings` | list of `{code, message}` | see Validation |

The first five keys are a contract with HIMDAL (`tests/test_contract.py`); keys
may be added, never removed. With `verbose=True` (default, for the CLI) it also
prints:

```text
Logistic Regression: XX.XX%
Gradient Boosting: XX.XX%
MLP: XX.XX%
Random Forest: XX.XX%

Weighted Average: XX.XX%
```

No diagnosis, risk category, or treatment recommendation is produced.

## Error Handling

- Missing/invalid artifacts raise `SUPMTError`.
- Invalid patient input raises `InputMappingError`.
- Preprocessing/prediction failures are wrapped in `SUPMTError`.
- No silent fallback to dummy predictions.

## Runtime Requirements

- Python 3.15.0 (observed)
- scikit-learn 1.9.1
- NumPy 2.5.4
- pandas 3.1.0
- joblib 1.6.0

## Known Limitations

- Single-patient inference is the intended use case.
- No service/API wrapper.
- Artifact loading assumes repository-relative paths.
- `surgmeno`/`hrt` code 9 remains combined Unknown/NA.