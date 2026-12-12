"""Pin the model family for the suite.

Most tests lock the v1 artifacts (golden cases, 200-patient regression, score
parameters), so the suite runs with BCSC_MODEL_VERSION=v1 whatever the shell
says. tests/test_v2.py starts its own processes with v2 to cover the default.
"""
import os

os.environ["BCSC_MODEL_VERSION"] = "v1"
