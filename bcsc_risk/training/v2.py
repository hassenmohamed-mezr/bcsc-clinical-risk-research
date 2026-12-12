"""Model family v2: per-exam cross-validation, log-loss selection, Platt calibration.

Differences from v1 (``bcsc_risk.training.train``):

* folds split exams, not aggregated rows (:mod:`bcsc_risk.data.thinning`), on
  ``train_full`` (train + the old validation split, whose row-level split is biased);
* candidates are ranked by weighted log-loss, the right score for a probability;
* gradient boosting is ``HistGradientBoostingClassifier`` on native categorical
  codes, fitted on one row per exam so ``min_samples_leaf`` counts exams;
* each model is calibrated with a Platt (logistic) map fitted on its
  out-of-fold predictions.

Inputs are BCSC codes in ``FEATURES`` order, as produced by
``RawInputMapper.transform_frame``. No encoder artifact is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from bcsc_risk.config import RANDOM_STATE
from bcsc_risk.data.load import FEATURES, PROJECT_ROOT, TARGET, WEIGHT
from bcsc_risk.data.thinning import aggregate, expand, per_exam_folds
from bcsc_risk.inference.calibrated import PlattCalibrated, logit as _logit

TRAIN_FULL = PROJECT_ROOT / "data" / "04_splits" / "train_full.csv"
ARTIFACT_DIR = PROJECT_ROOT / "models" / "v2"
REPORT_DIR = PROJECT_ROOT / "outputs" / "v2"
N_FOLDS = 5

LR_GRID: tuple[float, ...] = (0.01, 0.1, 1.0)
HGB_GRID: tuple[dict[str, Any], ...] = (
    {"learning_rate": 0.03, "max_iter": 400, "max_leaf_nodes": 8, "min_samples_leaf": 5000},
    {"learning_rate": 0.03, "max_iter": 400, "max_leaf_nodes": 8, "min_samples_leaf": 10000},
    {"learning_rate": 0.03, "max_iter": 600, "max_leaf_nodes": 6, "min_samples_leaf": 5000},
    {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 8, "min_samples_leaf": 5000},
    {"learning_rate": 0.03, "max_iter": 400, "max_leaf_nodes": 15, "min_samples_leaf": 5000},
    {"learning_rate": 0.02, "max_iter": 800, "max_leaf_nodes": 8, "min_samples_leaf": 5000},
)


# ---- models -------------------------------------------------------------------
def fit_lr(train: pd.DataFrame, C: float) -> Any:
    agg = aggregate(train)
    model = make_pipeline(
        OneHotEncoder(handle_unknown="ignore", sparse_output=True),
        LogisticRegression(C=C, max_iter=5000),
    )
    model.fit(agg[FEATURES], agg[TARGET], logisticregression__sample_weight=agg[WEIGHT])
    return model


def fit_hgb(train: pd.DataFrame, params: dict[str, Any]) -> Any:
    X, y = expand(train)
    model = HistGradientBoostingClassifier(
        categorical_features=[True] * len(FEATURES),
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_STATE,
        **params,
    )
    model.fit(X, y)
    return model


def fit_base(name: str, train: pd.DataFrame, params: dict[str, Any]) -> Any:
    return fit_lr(train, **params) if name == "lr" else fit_hgb(train, params)


def fit_platt(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    cal = LogisticRegression(C=1e6, max_iter=1000)
    cal.fit(_logit(p).reshape(-1, 1), y, sample_weight=w)
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


# ---- metrics ------------------------------------------------------------------
def weighted_scores(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict[str, float]:
    prevalence = float(np.average(y, weights=w))
    base_ll = log_loss(y, np.full_like(p, prevalence), sample_weight=w)
    ll = log_loss(y, p, sample_weight=w)
    a, b = fit_platt(p, y, w)
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
        "log_loss": float(ll),
        "log_loss_skill": float(1 - ll / base_ll),
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "calibration_slope": a,
        "observed_over_expected": float(np.average(y, weights=w) / np.average(p, weights=w)),
    }


# ---- cross-validation ---------------------------------------------------------
def out_of_fold(name: str, params: dict[str, Any], folds: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold raw probabilities on the aggregated per-fold rows."""
    pieces = []
    for k in range(N_FOLDS):
        train = folds[folds["fold"] != k]
        test = aggregate(folds[folds["fold"] == k])
        model = PlattCalibrated(name, fit_base(name, train, params))
        pieces.append(test.assign(fold=k, p=model.raw_proba(test)))
    return pd.concat(pieces, ignore_index=True)


def candidates() -> list[tuple[str, dict[str, Any]]]:
    return [("lr", {"C": c}) for c in LR_GRID] + [("hgb", dict(p)) for p in HGB_GRID]


def search(folds: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, oof = [], {}
    for i, (name, params) in enumerate(candidates()):
        start = time.perf_counter()
        pred = out_of_fold(name, params, folds)
        y, p, w = pred[TARGET].to_numpy(), pred["p"].to_numpy(), pred[WEIGHT].to_numpy(float)
        scores = weighted_scores(y, p, w)
        fold_auc = [roc_auc_score(g[TARGET], g["p"], sample_weight=g[WEIGHT]) for _, g in pred.groupby("fold")]
        rows.append({"candidate": i, "model": name, "params": json.dumps(params, sort_keys=True), **scores,
                     "roc_auc_fold_sd": float(np.std(fold_auc)), "seconds": round(time.perf_counter() - start, 1)})
        oof[f"{name}:{i}"] = pred
        log(f"{name} {params} -> log_loss {scores['log_loss']:.6f} auc {scores['roc_auc']:.4f}")
    return pd.DataFrame(rows), oof


# ---- final artifacts ----------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(seed: int = RANDOM_STATE, log=print) -> dict[str, Any]:
    """Search, pick the best LR and HGB by log-loss, fit on all of train_full, save."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(TRAIN_FULL)
    folds = per_exam_folds(data, N_FOLDS, seed)
    table, oof = search(folds, log)
    table.to_csv(REPORT_DIR / "cv_search.csv", index=False)

    manifest: dict[str, Any] = {
        "model_version": f"bcsc-v2-lr-hgb-{datetime.now(timezone.utc):%Y-%m-%d}",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_data": "data/04_splits/train_full.csv (Barlow training rows; test split not used)",
        "cv": f"{N_FOLDS} per-exam folds, seed {seed}, selection by weighted log-loss",
        "features": list(FEATURES),
        "models": {},
    }
    oof_served = {}
    for name, key in (("lr", "logistic_regression"), ("hgb", "gradient_boosting")):
        best = table[table["model"] == name].sort_values("log_loss").iloc[0]
        params = json.loads(best["params"])
        pred = oof[f"{name}:{int(best['candidate'])}"]
        a, b = fit_platt(pred["p"].to_numpy(), pred[TARGET].to_numpy(), pred[WEIGHT].to_numpy(float))
        model = PlattCalibrated(name, fit_base(name, data, params), a, b, params)
        path = ARTIFACT_DIR / f"{key}.joblib"
        joblib.dump(model, path)
        z = a * _logit(pred["p"].to_numpy()) + b
        oof_served[key] = 1 / (1 + np.exp(-z))
        manifest["models"][key] = {
            "file": path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256(path),
            "estimator": "LogisticRegression (one-hot)" if name == "lr" else "HistGradientBoostingClassifier (categorical)",
            "params": params,
            "platt": {"a": a, "b": b},
            "cv": {k: float(best[k]) for k in ("roc_auc", "log_loss", "log_loss_skill", "brier")},
        }
        log(f"saved {path.name}: {params}, platt a={a:.4f} b={b:.4f}")

    if not _same_rows(oof):
        raise RuntimeError("out-of-fold frames are not aligned")
    ref = next(iter(oof.values()))
    ensemble = (oof_served["logistic_regression"] + oof_served["gradient_boosting"]) / 2
    manifest["served"] = {
        "weighted_average": "mean of logistic_regression and gradient_boosting",
        "cv": weighted_scores(ref[TARGET].to_numpy(), ensemble, ref[WEIGHT].to_numpy(float)),
    }
    pd.DataFrame({
        "fold": ref["fold"], TARGET: ref[TARGET], WEIGHT: ref[WEIGHT],
        **{k: v for k, v in oof_served.items()}, "weighted_average": ensemble,
    }).to_csv(REPORT_DIR / "oof_predictions.csv", index=False)
    (ARTIFACT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _same_rows(oof: dict[str, pd.DataFrame]) -> bool:
    frames = list(oof.values())
    key = frames[0][FEATURES + [TARGET, "fold"]]
    return all(f[FEATURES + [TARGET, "fold"]].equals(key) for f in frames[1:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    manifest = build(args.seed)
    print(json.dumps(manifest["served"], indent=2))


if __name__ == "__main__":
    main()


def write_score_parameters(oof_csv: Path = REPORT_DIR / "oof_predictions.csv") -> dict[str, Any]:
    """Fit the 0–100 relative-score parameters for v2 from out-of-fold predictions.

    Same definition as v1 (log-normal CDF of the LR probability, weighted by
    exams), but the reference population is the out-of-fold predictions over all
    of train_full instead of the old validation split.
    """
    from bcsc_risk.inference.risk_score import (
        V2_PARAMS_JSON,
        _weighted_median,
        _weighted_percentile,
        probability_to_score,
    )

    df = pd.read_csv(oof_csv)
    w = df[WEIGHT].to_numpy(float)

    def lognormal(p: np.ndarray) -> dict[str, float]:
        logp = np.log(np.clip(p, 1e-12, 1 - 1e-12))
        mu = float(np.average(logp, weights=w))
        return {"mu": mu, "sigma": float(np.sqrt(np.average((logp - mu) ** 2, weights=w)))}

    lr, gb = df["logistic_regression"].to_numpy(), df["gradient_boosting"].to_numpy()
    lr_params, gb_params = lognormal(lr), lognormal(gb)
    gap = np.abs(
        np.array([probability_to_score(p, lr_params) for p in lr])
        - np.array([probability_to_score(p, gb_params) for p in gb])
    )
    params = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "function": "log-normal CDF of LR probability",
        "source_csv": Path(oof_csv).resolve().relative_to(PROJECT_ROOT).as_posix(),
        "population": "train_full, out-of-fold predictions (5 per-exam folds), count-weighted",
        "n_rows": int(len(df)),
        "weight_sum": float(w.sum()),
        "weighted_prevalence": float(np.average(df[TARGET], weights=w)),
        "weighted_median_probability": float(_weighted_median(lr, w)),
        "logistic_regression": lr_params,
        "gradient_boosting": gb_params,
        "gb_gap_threshold": float(_weighted_percentile(gap, w, 0.95)),
    }
    V2_PARAMS_JSON.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return params
