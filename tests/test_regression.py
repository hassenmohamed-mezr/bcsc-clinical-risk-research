"""Behaviour lock: 200 random valid patients must give exactly the recorded outputs.

The fixture was captured from the code before it was moved into the
``bcsc_risk`` package. A failure means a refactor changed a prediction, a
warning or the relative risk score.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bcsc_risk.inference.predictor import predict_patient
from bcsc_risk.inference.score import predict_risk_score

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "regression_cases.json"
KEYS = ("logistic_regression", "gradient_boosting", "mlp", "random_forest", "weighted_average")


class TestRegression(unittest.TestCase):
    def test_outputs_unchanged(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        tol = data["tolerance"]
        for i, case in enumerate(data["cases"]):
            with self.subTest(case=i):
                result = predict_patient(case["patient"], verbose=False)
                for key in KEYS:
                    self.assertAlmostEqual(result[key], case["expected"][key], delta=tol)
                self.assertEqual([w["code"] for w in result["warnings"]], case["warnings"])
                self.assertAlmostEqual(predict_risk_score(case["patient"])["risk_score"], case["risk_score"], delta=1e-9)


if __name__ == "__main__":
    unittest.main()
