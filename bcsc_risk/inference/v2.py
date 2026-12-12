"""Loading and prediction for the v2 model family (see ``bcsc_risk.training.v2``).

``models/v2/manifest.json`` lists each model file with its SHA-256; a mismatch
stops loading. The v2 models take BCSC codes directly, so they share the input
mapping with v1 but need no encoder artifact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

V2_KEYS = ("logistic_regression", "gradient_boosting")


class V2Error(RuntimeError):
    """The v2 artifacts are missing, altered or unusable."""


def load(v2_dir: Path) -> dict[str, Any]:
    manifest_path = Path(v2_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise V2Error(f"missing v2 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(v2_dir).resolve().parents[1]
    models = {}
    for key in V2_KEYS:
        entry = manifest["models"][key]
        path = root / entry["file"]
        if not path.is_file():
            raise V2Error(f"{key}: missing v2 artifact {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise V2Error(f"{key}: SHA-256 mismatch for {path.name}")
        models[key] = joblib.load(path)
    return {"version": manifest["model_version"], "manifest": manifest, "models": models}


def predict(v2: dict[str, Any], codes: pd.DataFrame) -> dict[str, float]:
    """Calibrated probabilities for one patient given as a one-row frame of BCSC codes."""
    out = {}
    for key in V2_KEYS:
        p = v2["models"][key].predict_proba(codes)[:, 1]
        if p.shape != (1,) or not np.isfinite(p[0]) or not 0 <= p[0] <= 1:
            raise V2Error(f"{key}: invalid v2 prediction {p!r}")
        out[key] = float(p[0])
    return out
