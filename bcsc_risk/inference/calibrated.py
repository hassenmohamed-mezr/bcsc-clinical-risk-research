"""Calibrated v2 model wrapper (kept in its own module so pickles record a stable path)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bcsc_risk.data.load import FEATURES

EPS = 1e-9


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrated:
    """A fitted base model plus ``sigmoid(a * logit(p) + b)``; scikit-learn style API.

    ``name`` is ``"lr"`` (one-hot logistic regression pipeline, takes a frame) or
    ``"hgb"`` (HistGradientBoosting on categorical codes, takes an int8 array).
    Inputs are BCSC codes in ``FEATURES`` order.
    """

    name: str
    base: Any
    a: float = 1.0
    b: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    classes_: np.ndarray = field(default_factory=lambda: np.array([0, 1]))

    def raw_proba(self, codes: pd.DataFrame) -> np.ndarray:
        X = codes[FEATURES]
        if self.name == "hgb":
            X = X.to_numpy(dtype=np.int8)
        return self.base.predict_proba(X)[:, 1]

    def predict_proba(self, codes: pd.DataFrame) -> np.ndarray:
        z = self.a * logit(self.raw_proba(codes)) + self.b
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - p, p])
