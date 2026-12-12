"""Compatibility entry point used by HIMDAL: ``uvicorn api.risk_api:app``.

The service lives in :mod:`bcsc_risk.serving.api`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bcsc_risk.serving.api import app  # noqa: E402,F401
