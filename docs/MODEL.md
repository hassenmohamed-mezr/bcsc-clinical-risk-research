# Model card

**Intended use:** show a doctor, next to the inputs, a research estimate of
one-year breast-cancer risk after a screening mammogram. **Not for** diagnosis,
triage, screening decisions or patient care.

## What is served

`weighted_average = (LR + GB) / 2`, set by `MODEL_WEIGHTS` in
`bcsc_risk/inference/settings.py`. Two model families exist; the environment
variable `BCSC_MODEL_VERSION` chooses which one fills `logistic_regression`,
`gradient_boosting` and `weighted_average`:

| Family | Default | Models | Selected by |
|---|---|---|---|
| **v1** `bcsc-v1-lr-gb-2026-11-04` | yes | LR + scikit-learn GradientBoosting, calibrated | row-level CV, PR-AUC |
| **v2** `bcsc-v2-lr-hgb-2026-12-12` | `BCSC_MODEL_VERSION=v2` | LR + HistGradientBoosting, Platt-calibrated | per-exam CV, log-loss |

The MLP and random forest always come from v1, with weight 0, and are returned
only for compatibility; HIMDAL does not display them.

## v2 (recommended)

Built by `python -m bcsc_risk.training.v2` on `train_full` (1,795,139 exams,
8,767 cancers) with five folds that split exams, not aggregated rows.

| Model | Parameters | CV ROC-AUC | CV log-loss |
|---|---|---:|---:|
| Logistic regression, one-hot | C = 1 | 0.6335 | 0.030312 |
| HistGradientBoosting, categorical | lr 0.03, 600 iterations, 6 leaves, ≥ 5,000 exams per leaf | 0.6401 | 0.030257 |
| **Served average** | | **0.6390** | 0.030267 |

Gradient boosting alone scores marginally better in CV (difference below the
fold-to-fold spread); the average is kept so the served definition matches v1.
Each model is calibrated by a logistic map fitted on its out-of-fold
predictions (slope ≈ 0.97). Full grid: `outputs/v2/cv_search.csv`.

On the test split, read once after v2 was frozen:

| | v1 | v2 |
|---|---:|---:|
| ROC-AUC | 0.6435 | **0.6454** |
| Log-loss | 0.029814 | **0.029795** |
| Calibration slope | 0.969 | 0.970 |
| Observed / expected | 0.987 | 0.982 |

The AUC gain is small but consistent: +0.0019 (95% bootstrap CI +0.0007 to
+0.0031), and v2 is ahead in every subgroup checked (pre/postmenopausal, three
age bands, dense breasts; `outputs/v2/test_comparison.csv`).

## v1 (default)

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

With these ten features the ceiling is close to 0.64-0.65: v2 adds 0.002,
pairwise interactions added 0.001 in CV, and race/ethnicity added nothing.
Higher accuracy needs new information, most directly the mammography model's
score.

## Relative risk score

`bcsc_risk.inference.score` adds a 0–100 rank of the LR probability against a
reference population (log-normal CDF). v1 uses the validation split
(`models/risk_score/lr_score_params.json`); v2 uses the out-of-fold predictions
on train_full (`models/v2/lr_score_params.json`). It is a rank, not a probability.
The band table below is v1.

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
