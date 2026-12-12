"""Contract tests that protect HIMDAL while this repository is refactored.

HIMDAL's backend calls ``POST /api/risk/predict`` and reads the keys
``logistic_regression``, ``gradient_boosting``, ``mlp``, ``random_forest`` and
``weighted_average``. These tests pin:

* the response keys and their types (new keys may be added, none removed);
* the numbers for ten golden patients captured before the refactor
  (``tests/fixtures/golden_cases.json``), to 1e-9;
* the 422 status for invalid input.

The golden patients avoid the two input combinations whose handling changed on
purpose in Phase 1 (age >= 55 with is_postmenopausal false/unknown); those are
covered by ``test_menopause_rule.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path

import SUPMT

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_cases.json"
CONTRACT_KEYS = ("logistic_regression", "gradient_boosting", "mlp", "random_forest", "weighted_average")

try:  # the API layer is optional for the pure-model tests
    from fastapi.testclient import TestClient

    from api.risk_api import app

    HAVE_API = True
except Exception:  # noqa: BLE001 - fastapi/httpx not installed
    HAVE_API = False


def _golden():
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


class TestGoldenPredictions(unittest.TestCase):
    def test_golden_cases_unchanged(self):
        golden = _golden()
        tol = golden["tolerance"]
        for case in golden["cases"]:
            with self.subTest(case=case["id"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = SUPMT.predict_patient(case["patient"])
                for key in CONTRACT_KEYS:
                    self.assertAlmostEqual(result[key], case["expected"][key], delta=tol)

    def test_verbose_false_prints_nothing(self):
        case = _golden()["cases"][0]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            SUPMT.predict_patient(case["patient"], verbose=False)
        self.assertEqual(buffer.getvalue(), "")

    def test_additive_keys(self):
        case = _golden()["cases"][0]
        result = SUPMT.predict_patient(case["patient"], verbose=False)
        self.assertTrue(set(CONTRACT_KEYS) <= set(result))
        self.assertIsInstance(result["model_version"], str)
        self.assertIsInstance(result["warnings"], list)


@unittest.skipUnless(HAVE_API, "fastapi/httpx not installed")
class TestApiContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()  # run the lifespan (artifact loading)

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json(), {"ok": True})

    def test_response_keys_and_values(self):
        for case in _golden()["cases"]:
            with self.subTest(case=case["id"]):
                response = self.client.post("/api/risk/predict", json=case["patient"])
                self.assertEqual(response.status_code, 200)
                body = response.json()
                for key in CONTRACT_KEYS:
                    self.assertIsInstance(body[key], float)
                    self.assertAlmostEqual(body[key], case["expected"][key], delta=1e-9)

    def test_invalid_inputs_are_422(self):
        base = {"age": 50}
        bad = [
            {"age": 30},
            {"age": 50, "breast_density": "very dense"},
            {"age": 50, "is_postmenopausal": False, "menopause_type": "natural"},
            {"age": 50, "has_given_birth": False, "age_at_first_birth": 25},
            {**base, "unknown_field": 1},
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/api/risk/predict", json=payload).status_code, 422)


if __name__ == "__main__":
    unittest.main()
