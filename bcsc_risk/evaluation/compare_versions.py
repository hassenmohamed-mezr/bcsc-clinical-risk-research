"""Compare the served v1 and v2 models on the held-out test split.

The test split was already looked at during v1 development, so these numbers are
a confirmation, not a selection criterion: v2 was chosen by cross-validation on
train_full before this script was run.

Writes ``outputs/v2/test_comparison.csv`` (overall and by subgroup) and
``outputs/v2/test_calibration_deciles.csv``.

    python -m bcsc_risk.evaluation.compare_versions
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bcsc_risk.data.load import FEATURES, PROJECT_ROOT, TARGET, WEIGHT, load_split
from bcsc_risk.features.encoders import load_pipeline, transform_features
from bcsc_risk.inference import v2
from bcsc_risk.inference.settings import V2_DIR
from bcsc_risk.training.artifacts import load_model_artifact
from bcsc_risk.training.v2 import weighted_scores

OUT = PROJECT_ROOT / "outputs" / "v2"
V1_MODELS = {"logistic_regression": "onehot", "gradient_boosting": "ordinal_tree"}


def v1_served(X: pd.DataFrame) -> np.ndarray:
    probs = []
    for key, family in V1_MODELS.items():
        model = load_model_artifact(PROJECT_ROOT / "models" / "trained" / f"{key}_calibrated.joblib")
        encoder = load_pipeline(PROJECT_ROOT / "models" / "preprocessing" / f"{family}_pipeline.joblib")
        probs.append(model.predict_proba(transform_features(encoder, X))[:, 1])
    return np.mean(probs, axis=0)


def v2_served(X: pd.DataFrame) -> np.ndarray:
    system = v2.load(V2_DIR)
    return np.mean([system["models"][k].predict_proba(X[FEATURES])[:, 1] for k in v2.V2_KEYS], axis=0)


def bootstrap_auc_diff(y, a, b, w, n=200, seed=0):
    """95% CI of AUC(v2) - AUC(v1), resampling exams (rows expanded by count)."""
    from sklearn.metrics import roc_auc_score

    idx = np.repeat(np.arange(len(y)), w.astype(np.int64))
    ye, ae, be = y[idx], a[idx], b[idx]
    pos, neg = np.flatnonzero(ye == 1), np.flatnonzero(ye == 0)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        diffs.append(roc_auc_score(ye[i], be[i]) - roc_auc_score(ye[i], ae[i]))
    return np.percentile(diffs, [2.5, 97.5])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, w = load_split("test")
    y, w = y.to_numpy(), w.to_numpy(float)
    p1, p2 = v1_served(X), v2_served(X)

    groups = {
        "all": np.ones(len(X), bool),
        "premenopausal": (X["menopaus"] == 0).to_numpy(),
        "postmenopausal": (X["menopaus"] == 1).to_numpy(),
        "age 35-49": (X["agegrp"] <= 3).to_numpy(),
        "age 50-64": X["agegrp"].between(4, 6).to_numpy(),
        "age 65-84": (X["agegrp"] >= 7).to_numpy(),
        "dense breasts (3-4)": X["density"].isin([3, 4]).to_numpy(),
    }
    rows = []
    for name, m in groups.items():
        for version, p in (("v1", p1), ("v2", p2)):
            rows.append({"group": name, "version": version, "exams": int(w[m].sum()),
                         "cancers": int(w[m & (y == 1)].sum()), **weighted_scores(y[m], p[m], w[m])})
    table = pd.DataFrame(rows)
    lo, hi = bootstrap_auc_diff(y, p1, p2, w)
    table.attrs["auc_diff_ci"] = (lo, hi)
    table.to_csv(OUT / "test_comparison.csv", index=False)

    deciles = []
    for version, p in (("v1", p1), ("v2", p2)):
        order = np.argsort(p)
        cum = np.cumsum(w[order]) / w.sum()
        bins = np.minimum((cum * 10).astype(int), 9)
        for d in range(10):
            idx = order[bins == d]
            deciles.append({"version": version, "decile": d + 1,
                            "mean_predicted": float(np.average(p[idx], weights=w[idx])),
                            "observed_rate": float(np.average(y[idx], weights=w[idx]))})
    pd.DataFrame(deciles).to_csv(OUT / "test_calibration_deciles.csv", index=False)

    print(table[table["group"] == "all"].to_string(index=False))
    print(f"AUC difference v2 - v1, 95% bootstrap CI: [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
