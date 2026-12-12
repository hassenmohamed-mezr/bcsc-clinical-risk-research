"""Configuration for the final BCSC inference system (SUPMT).

This file is intentionally separate from bcsc_risk/training/config.py.  It contains
only runtime/inference settings and must not be used for training or tuning.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Which model family serves logistic_regression / gradient_boosting / weighted_average.
#   v1: the original calibrated models in models/trained (default).
#   v2: per-exam CV, log-loss selection, LR + HistGradientBoosting in models/v2.
# Set BCSC_MODEL_VERSION=v2 before starting the process to switch; unset to roll back.
# MLP and random forest always come from v1 (weight 0, kept for the response contract).
MODEL_FAMILY = os.environ.get("BCSC_MODEL_VERSION", "v1").strip().lower()
if MODEL_FAMILY not in ("v1", "v2"):
    raise ValueError(f"BCSC_MODEL_VERSION must be 'v1' or 'v2', got {MODEL_FAMILY!r}")

# Version string of the v1 artifact set; v2 reads its own from models/v2/manifest.json.
MODEL_VERSION = "bcsc-v1-lr-gb-2026-11-04"
V2_DIR = PROJECT_ROOT / "models" / "v2"

# Artifact locations.
MODEL_DIR = PROJECT_ROOT / "models" / "trained"
PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"

# Independent model weights.  Edit these values here only; do not edit predictor.py.
# All weights must be finite, non-negative, and not all zero.
MODEL_WEIGHTS = {
    "logistic_regression": 1.0,
    "gradient_boosting": 1.0,
    "mlp": 0.0,
    "random_forest": 0.0,
}

# Expected library version recorded in the saved training metadata.
# A mismatch produces a warning, not a silent failure.
EXPECTED_SKLEARN_VERSION = "1.9.1"

# Model artifact file names (verified against models/trained).
MODEL_FILES = {
    "logistic_regression": "logistic_regression_calibrated.joblib",
    "gradient_boosting": "gradient_boosting_calibrated.joblib",
    "mlp": "mlp_calibrated.joblib",
    "random_forest": "random_forest_calibrated.joblib",
}

MODEL_METADATA_FILES = {
    "logistic_regression": "logistic_regression_metadata.json",
    "gradient_boosting": "gradient_boosting_metadata.json",
    "mlp": "mlp_metadata.json",
    "random_forest": "random_forest_metadata.json",
}