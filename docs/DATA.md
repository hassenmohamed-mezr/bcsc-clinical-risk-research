# Data

## Source

The BCSC Risk Factor dataset (Barlow 2006): 2,392,998 screening mammograms with
11,638 breast cancers (invasive or DCIS) diagnosed within one year of the exam.
It is static and aggregated: each row is one combination of risk factors and
outcome, and `count` is the number of exams with that combination.

Download it from the [BCSC website](https://www.bcsc-research.org/datasets/rfdataset/dataset)
and accept their terms. The raw file is not in this repository: place `risk.txt`
in `data/01_raw/` and run `python -m bcsc_risk.data.convert data/01_raw/risk.txt data/01_raw/risk.csv`.

## Variables

| Column | Meaning | Codes (9 = unknown) | Used |
|---|---|---|---|
| `agegrp` | Age group | 1 = 35–39 … 10 = 80–84 | feature |
| `menopaus` | Menopausal status | 0 pre, 1 post **or age ≥ 55** | feature |
| `density` | BI-RADS density | 1 fatty … 4 extremely dense | feature |
| `bmi` | Body-mass index | 1 <25, 2 25–29.9, 3 30–34.9, 4 ≥35 | feature |
| `agefirst` | Age at first birth | 0 <30, 1 ≥30, 2 nulliparous | feature |
| `nrelbc` | First-degree relatives with breast cancer | 0, 1, 2 = two or more | feature |
| `brstproc` | Prior breast procedure | 0 no, 1 yes | feature |
| `lastmamm` | Last mammogram result | 0 negative, 1 false positive | feature |
| `surgmeno` | Surgical menopause | 0 natural, 1 surgical; 9 = unknown **or not menopausal** | feature |
| `hrt` | Current hormone therapy | 0 no, 1 yes; 9 = unknown **or not menopausal** | feature |
| `race`, `Hispanic` | Race, ethnicity | — | dropped (did not improve the model) |
| `invasive` | Invasive cancer | — | dropped (part of the outcome) |
| `cancer` | Diagnosis within one year | 0/1 | target |
| `training` | Barlow's 75/25 split flag | 1 train, 0 test | split only |
| `count` | Exams in the row | ≥ 1 | sample weight |

Code 9 stays its own category; nothing is imputed. Every exam aged 55 or older
is coded postmenopausal, which the inference mapping enforces.

## Pipeline and splits

```
risk.txt ─convert─► risk.csv ─drop race/Hispanic/invasive─► risk_filtered.csv
   ─split_original (training flag)─► train_full.csv + test.csv
   ─split_validation (85/15 by weight, stratified)─► train.csv + val.csv
```

| Split | Rows | Exams (weight) | Cancers | Rate |
|---|---:|---:|---:|---:|
| train | 152,149 | 1,525,868 | 7,452 | 0.488% |
| val | 28,316 | 269,271 | 1,315 | 0.488% |
| test (Barlow hold-out) | 100,195 | 597,859 | 2,871 | 0.480% |

`count` is passed as `sample_weight` to every fit and every metric. Encoders are
fitted on `train` only. The test split was evaluated once, after the models were
frozen; it must not be used for further decisions.

## Known caveat: the validation split

`split_validation` and the cross-validation folds assign whole aggregated rows,
and positive and negative rows separately. The negatives of one risk pattern can
land in train while its cancers land in validation: 32.7% of validation cancers
sit in patterns with no validation negatives, against about 8% for a per-exam
split. This penalises models that learn pattern-level rates (random forest scores
0.51 on validation and 0.62 on test) and biases tuning towards simple models.

v1 was built on these splits. v2 does not use `train.csv`/`val.csv`: it splits
the exams of `train_full.csv` into folds with a multinomial draw per row
(`bcsc_risk.data.thinning.per_exam_folds`), which matches a random per-exam split.
