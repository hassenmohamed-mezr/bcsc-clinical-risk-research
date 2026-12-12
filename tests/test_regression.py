"""Behaviour lock: 200 random valid patients must give exactly the recorded outputs.

The fixture was captured from the code before it was moved into the
``bcsc_risk`` package. A failure means a refactor changed a prediction, a
warning or the relative risk score.

Numbers are compared with a relative tolerance of 1e-6, not exactly: the fixture
was recorded on Linux, and the MLP's matrix products differ in the last digits
between BLAS builds (about 4e-7 relative on Windows). Any real change in
behaviour is many orders of magnitude larger.
"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from bcsc_risk.inference.predictor import predict_patient
from bcsc_risk.inference.score import predict_risk_score

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "regression_cases.json"
KEYS = ("logistic_regression", "gradient_boosting", "mlp", "random_forest", "weighted_average")


class TestRegression(unittest.TestCase):
    def test_outputs_unchanged(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        rel_tol = data["rel_tolerance"]
        for i, case in enumerate(data["cases"]):
            with self.subTest(case=i):
                result = predict_patient(case["patient"], verbose=False)
                for key in KEYS:
                    expected = case["expected"][key]
                    self.assertTrue(
                        math.isclose(result[key], expected, rel_tol=rel_tol, abs_tol=1e-15),
                        f"{key}: {result[key]!r} != {expected!r} (rel_tol {rel_tol})",
                    )
                self.assertEqual([w["code"] for w in result["warnings"]], case["warnings"])
                self.assertAlmostEqual(predict_risk_score(case["patient"])["risk_score"], case["risk_score"], delta=1e-9)


if __name__ == "__main__":
    unittest.main()
