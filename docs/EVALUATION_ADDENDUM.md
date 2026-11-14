# Evaluation Addendum

## Corrected Validation Numbers
Validation metrics were corrected to distinguish Training CV from Validation. Source: `outputs/training/metrics/model_comparison.csv`.

Training CV (mean ± std):
- Gradient Boosting: PR-AUC 0.008291 ± 0.000335, ROC-AUC 0.631928 ± 0.003919
- Logistic Regression: PR-AUC 0.008290 ± 0.000372, ROC-AUC 0.630843 ± 0.006087
- MLP: PR-AUC 0.006814 ± 0.000443, ROC-AUC 0.592117 ± 0.015102
- Random Forest: PR-AUC 0.005412 ± 0.000145, ROC-AUC 0.512952 ± 0.009502

Validation:
- Gradient Boosting: PR-AUC 0.007846, ROC-AUC 0.626944, Brier 0.004855, BSS 0.000976
- Logistic Regression: PR-AUC 0.007885, ROC-AUC 0.624226, Brier 0.004855, BSS 0.000972
- MLP: PR-AUC 0.006935, ROC-AUC 0.594442, Brier 0.004861, BSS -0.000253
- Random Forest: PR-AUC 0.005265, ROC-AUC 0.507778, Brier 0.004860, BSS 0.000004

Weighted prevalence is about 0.49%; PR-AUC must be read against that baseline. Recall at threshold 0.5 is 0 by construction at this prevalence.

## Bootstrap and Calibration
- Outputs: `outputs/evaluation/metrics/bootstrap_ci.csv`, `paired_bootstrap_ci.csv`, `bss_baselines.csv`.
- Paired bootstrap vs all4: deployed (LR+GB) ROC-AUC CI entirely above 0; PR-AUC CI includes 0. lr_gb_mlp ROC-AUC CI entirely above 0 and PR-AUC CI entirely above 0. lr_only CIs include 0.
- BSS computed against both train prevalence (0.488378%) and validation prevalence; values are nearly identical.

## Decile and Lift
- `outputs/evaluation/metrics/decile_table.csv` and plots under `outputs/evaluation/plots/`.
- Calibration-by-decile and lift charts generated for LR, GB, and the deployed candidate (`deployed`, currently identical to `lr_gb`).

## Baseline Note
- Bootstrap resampling unit is the aggregated validation row carrying its `count` weight.
- No row expansion was used.

## Ensemble Findings
- Adopted runtime ensemble: the `lr_gb` weight pattern (analysis label `deployed`) — `SUPMT_CONFIG.MODEL_WEIGHTS = {logistic_regression: 1.0, gradient_boosting: 1.0, mlp: 0.0, random_forest: 0.0}`.
- The weights are adopted, not a proposal. `SUPMT_CONFIG.MODEL_WEIGHTS` is the single source of truth.
- See `outputs/evaluation/reports/proposed_model_weights.md` for the historical recommendation record.

## Input Scan and Monotonic Findings
- `tests_extra/run_input_scan.py` generates `outputs/evaluation/reports/input_scan.csv` (5000 seeded valid patients).
- Monotonic report: `outputs/evaluation/reports/monotonic_report.csv`.
- Sanity tests passed (4/4).

## Why Discrimination Is Weak (Diagnostic)
- Weighted ROC-AUC is 0.6266; unweighted row-level ROC-AUC is 0.5302. The gap is driven by the case-cohort/frequency-weight design: cases are almost all individual records (mean `count` 1.29; 84.0% have `count=1`; maximum 16), while controls include aggregated covariate-pattern rows (mean `count` 9.82; maximum 3064; about half have `count=1`).
- `-log(count)` alone has weighted ROC-AUC 0.9485, so the weight separates cases from controls by construction. Within count strata the model is near chance: `count==1` 0.5081; `count 2-4` 0.4681; `count 5-49` 0.4400. The overall weighted AUC is therefore largely between-stratum/ecological, not individual-level discrimination.
- The model is essentially an age model: age group alone has weighted ROC-AUC 0.5942; the full ensemble reaches 0.6266. Gradient boosting assigns about 48% of its importance to age group. Code-9 ("unknown") indicators absorb 26.6% of the logistic-regression coefficient mass, mostly negative, which reflects a data artifact rather than clinical signal.
- Calibration is good (ECE10 0.000357, slope 0.9722, intercept -0.0233) but the Brier skill score is only 0.001006. The model predicts the base rate well and ranks individuals weakly.
- Effective information is limited: 1,315 weighted cancers, Kish effective n about 965; the top 1% of rows carry 38.9% of the weight. Weighted metrics are therefore unstable (ROC-AUC bootstrap width 0.0516) and model complexity is constrained.
- This is consistent with the moderate discrimination reported for BCSC-type clinical risk models. The limitation is the feature set and the task, not a calibration or pipeline defect.

## Limitations
- Validation data was reused for ensemble comparison.
- Test split is consumed and cannot be used for further decisions.
- Reference ranges are approximate, not ground truth.
- No clinical accuracy or calibration claims are established.