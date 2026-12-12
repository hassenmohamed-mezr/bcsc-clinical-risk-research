# Model card

**Intended use:** show a doctor, next to the inputs, a research estimate of
one-year breast-cancer risk after a screening mammogram. **Not for** diagnosis,
triage, screening decisions or patient care.

## What is served

`weighted_average = (LR + GB) / 2`, set by `MODEL_WEIGHTS` in
`bcsc_risk/inference/settings.py`. The MLP and random forest are still computed
and returned for compatibility, with weight 0; HIMDAL does not display them.

| Model | Encoder | Selected parameters |
|---|---|---|
| Logistic regression (L2) | one-hot (43 columns) | C = 0.1 |
| Gradient boosting (scikit-learn) | ordinal + one-hot (26) | 200 trees, depth 2, learning rate 0.1 |
| MLP (weight 0) | one-hot, standardised | one hidden layer of 32, alpha 0.001 |
| Random forest (weight 0) | ordinal + one-hot | 300 trees, depth 16, min leaf 10 rows |

Training: five-fold weighted cross-validation on `train`, hyperparameters chosen
by weighted PR-AUC, then sigmoid (Platt) calibration on out-of-fold predictions
of the training split (`ensemble=False`). Validation was used to compare models
and to choose the LR + GB weights; the test split once, at the end.

## Results

Weighted ROC-AUC (weights = `count`):

| Model | Train | Validation | Test |
|---|---:|---:|---:|
| **LR + GB (served)** | 0.644 | 0.627 | **0.644** |
| Gradient boosting | 0.648 | 0.627 | 0.645 |
| Logistic regression | 0.637 | 0.624 | 0.640 |
| Random forest | 0.747 | 0.508 | 0.622 |
| MLP | 0.628 | 0.594 | 0.613 |
| Barlow two-model replication (`experiments/`) | — | 0.623 | 0.636 |

On test the served model has calibration slope 0.97, observed/expected 0.99 and
a Brier skill score of 0.0013: predicted probabilities are right on average,
but they separate women only weakly (age group alone reaches about 0.59 on validation).

Random forest and MLP are weak for a technical reason: `min_samples_leaf`, the
bootstrap and mini-batches count aggregated rows, not exams, and one row can hold
7,295 exams. Validation also penalises them (see [DATA.md](DATA.md#known-caveat-the-validation-split)).

A per-exam re-evaluation found the ceiling of these ten features close to 0.64:
a regularised HistGradientBoosting reached 0.646 on test (CI overlapping the
served model), interactions added 0.001, and race/ethnicity added nothing.
Higher accuracy needs new information, most directly the mammography model's
score.

## Relative risk score

`bcsc_risk.inference.score` adds a 0–100 rank of the LR probability against the
validation population (log-normal CDF, parameters in
`models/risk_score/lr_score_params.json`). It is a rank, not a probability.

| Band | Score | Share of exams | Observed rate | × average |
|---|---|---:|---:|---:|
| very low | < 25 | 27.5% | 0.25% | 0.52 |
| average | 25–60 | 29.9% | 0.42% | 0.87 |
| above average | 60–85 | 26.6% | 0.58% | 1.18 |
| high | ≥ 85 | 16.0% | 0.87% | 1.77 |

## Limitations

- Trained and tested on one US consortium; no external validation.
- Not a lifetime-risk model; one-year horizon after a screening exam only.
- Thresholds at 0.5 are meaningless at 0.49% prevalence; use the probability or the score.
- No subgroup fairness audit; race and ethnicity were excluded.
- Combinations absent from the data (postmenopausal under 45) are extrapolations
  and return the `out_of_training_distribution` warning.
