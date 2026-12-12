"""Compatibility entry point: ``import SUPMT`` and ``python SUPMT.py`` keep working.

The inference code lives in :mod:`bcsc_risk.inference.predictor`; this module is
that same module object, so ``SUPMT.predict_patient``, ``SUPMT.get_system``,
``SUPMT.SUPMTError`` and the rest behave exactly as before.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bcsc_risk.inference import predictor as _predictor  # noqa: E402

if __name__ == "__main__":
    _predictor.main()
else:
    sys.modules[__name__] = _predictor
