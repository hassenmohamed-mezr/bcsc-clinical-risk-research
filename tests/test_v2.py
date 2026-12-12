"""Model family v2: per-exam folds, artifact integrity, serving switch."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bcsc_risk.data.load import FEATURES, TARGET, WEIGHT
from bcsc_risk.data.thinning import aggregate, expand, per_exam_folds
from bcsc_risk.inference import v2

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "models" / "v2"
GOLDEN = json.loads((ROOT / "tests" / "fixtures" / "golden_cases.json").read_text(encoding="utf-8"))


def _toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f: rng.integers(0, 3, 300) for f in FEATURES})
    df[TARGET] = rng.integers(0, 2, 300)
    df[WEIGHT] = rng.integers(1, 500, 300)
    return df


class TestThinning(unittest.TestCase):
    def test_counts_are_preserved_per_row(self):
        df = _toy()
        folds = per_exam_folds(df, 5, seed=1)
        self.assertGreater(len(folds), len(df))  # most rows are spread over several folds
        self.assertEqual(int(folds[WEIGHT].sum()), int(df[WEIGHT].sum()))
        back = aggregate(folds)
        self.assertEqual(int(back[WEIGHT].sum()), int(df[WEIGHT].sum()))

    def test_each_fold_gets_about_a_fifth_of_every_pattern(self):
        df = _toy()
        folds = per_exam_folds(df, 5, seed=2)
        shares = folds.groupby("fold")[WEIGHT].sum() / df[WEIGHT].sum()
        self.assertTrue(((shares > 0.18) & (shares < 0.22)).all())

    def test_seed_is_deterministic(self):
        df = _toy()
        pd.testing.assert_frame_equal(per_exam_folds(df, 5, 3), per_exam_folds(df, 5, 3))

    def test_expand_repeats_rows(self):
        df = _toy().head(3)
        X, y = expand(df)
        self.assertEqual(len(X), int(df[WEIGHT].sum()))
        self.assertEqual(X.dtype, np.int8)


@unittest.skipUnless((V2_DIR / "manifest.json").is_file(), "v2 artifacts not built")
class TestV2Artifacts(unittest.TestCase):
    def test_loads_and_predicts_probabilities(self):
        system = v2.load(V2_DIR)
        self.assertTrue(system["version"].startswith("bcsc-v2"))
        codes = pd.read_csv(ROOT / "data" / "04_splits" / "val.csv").head(1)[FEATURES]
        out = v2.predict(system, codes)
        self.assertEqual(set(out), set(v2.V2_KEYS))
        self.assertTrue(all(0 < p < 1 for p in out.values()))

    def test_tampered_artifact_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "models" / "v2"
            shutil.copytree(V2_DIR, copy)
            manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
            target = Path(tmp) / manifest["models"]["logistic_regression"]["file"]
            target.write_bytes(target.read_bytes() + b"x")
            with self.assertRaises(v2.V2Error):
                v2.load(copy)

    def test_service_switch(self):
        """With BCSC_MODEL_VERSION=v2 the contract keys stay; MLP and RF stay v1."""
        script = (
            "import json, sys\n"
            "from bcsc_risk.inference.predictor import predict_patient\n"
            "cases = json.load(open(sys.argv[1], encoding='utf-8'))['cases']\n"
            "print(json.dumps([predict_patient(c['patient'], verbose=False) for c in cases]))\n"
        )
        env = {**os.environ, "BCSC_MODEL_VERSION": "v2"}
        golden_path = ROOT / "tests" / "fixtures" / "golden_cases.json"
        result = subprocess.run([sys.executable, "-c", script, str(golden_path)], cwd=ROOT, env=env,
                                capture_output=True, text=True, check=True)
        outputs = json.loads(result.stdout)
        for case, out in zip(GOLDEN["cases"], outputs):
            self.assertTrue(out["model_version"].startswith("bcsc-v2"))
            for key in ("mlp", "random_forest"):
                self.assertAlmostEqual(out[key], case["expected"][key], places=9)
            self.assertAlmostEqual(
                out["weighted_average"], (out["logistic_regression"] + out["gradient_boosting"]) / 2, places=12
            )


    def test_default_is_v2_and_matches_golden(self):
        """With BCSC_MODEL_VERSION unset the service runs v2 and reproduces its golden outputs."""
        golden_path = ROOT / "tests" / "fixtures" / "golden_cases_v2.json"
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        script = (
            "import json, sys\n"
            "from bcsc_risk.inference.predictor import predict_patient\n"
            "cases = json.load(open(sys.argv[1], encoding='utf-8'))['cases']\n"
            "print(json.dumps([predict_patient(c['patient'], verbose=False) for c in cases]))\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "BCSC_MODEL_VERSION"}
        result = subprocess.run([sys.executable, "-c", script, str(golden_path)], cwd=ROOT, env=env,
                                capture_output=True, text=True, check=True)
        for case, out in zip(golden["cases"], json.loads(result.stdout)):
            self.assertEqual(out["model_version"], case["expected"]["model_version"])
            for key in ("logistic_regression", "gradient_boosting", "mlp", "random_forest", "weighted_average"):
                self.assertTrue(math.isclose(out[key], case["expected"][key], rel_tol=golden["rel_tolerance"]),
                                f"{case['id']} {key}: {out[key]} != {case['expected'][key]}")


if __name__ == "__main__":
    unittest.main()
