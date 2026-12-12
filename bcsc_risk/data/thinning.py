"""Per-exam splits of the aggregated BCSC data.

Each row of the dataset stands for ``count`` identical exams. Splitting whole
rows (as ``split_validation`` and the v1 CV folds do) moves all exams of one
risk pattern and outcome together, so a pattern's cancers and its healthy exams
can end up on different sides. Here every exam is assigned independently:
a row's ``count`` is divided between folds with a multinomial draw, which is
exactly what a random split of the expanded data would produce, without
expanding it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bcsc_risk.data.load import FEATURES, TARGET, WEIGHT


def per_exam_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Return ``df`` repeated per fold with the row's exams split between folds.

    The result has the columns of ``df`` plus ``fold`` (0..n_folds-1); ``count``
    holds the exams of that row assigned to that fold, and rows with zero exams
    are dropped. Summed over folds, every row keeps its original ``count``.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    counts = df[WEIGHT].to_numpy(dtype=np.int64)
    if (counts <= 0).any():
        raise ValueError(f"'{WEIGHT}' must be strictly positive")
    rng = np.random.default_rng(seed)
    split = rng.multinomial(counts, np.full(n_folds, 1.0 / n_folds))  # rows x folds
    parts = []
    for fold in range(n_folds):
        keep = split[:, fold] > 0
        part = df.loc[keep].copy()
        part[WEIGHT] = split[keep, fold]
        part["fold"] = fold
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    assert int(out[WEIGHT].sum()) == int(counts.sum())
    return out


def aggregate(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Merge rows with the same features and outcome, summing ``count``."""
    features = list(features or FEATURES)
    return df.groupby(features + [TARGET], as_index=False, observed=True)[WEIGHT].sum()


def expand(df: pd.DataFrame, features: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One row per exam (int8 features, target), for learners whose leaf sizes count rows."""
    features = list(features or FEATURES)
    idx = np.repeat(np.arange(len(df)), df[WEIGHT].to_numpy(dtype=np.int64))
    X = df[features].to_numpy(dtype=np.int8)[idx]
    y = df[TARGET].to_numpy(dtype=np.int8)[idx]
    return X, y
