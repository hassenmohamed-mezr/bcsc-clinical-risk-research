"""Single place that locates the 60-case SUPMT test file.

Search order:
1. the ``BCSC_CASES_PATH`` environment variable;
2. ``tests/fixtures/BCSC_SUPMT_60_test_cases.json`` (the intended home);
3. ``BCSC_SUPMT_60_test_cases.json`` in the project root (legacy location);
4. ``~/Downloads/BCSC_SUPMT_60_test_cases.json`` (legacy, any user name).

Returns the first existing path, or the fixture path when none exists so that
callers can test ``is_file()`` and skip cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_FILE_NAME = "BCSC_SUPMT_60_test_cases.json"
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / CASES_FILE_NAME


def cases_path() -> Path:
    env = os.environ.get("BCSC_CASES_PATH")
    candidates = [Path(env)] if env else []
    candidates += [
        FIXTURE_PATH,
        PROJECT_ROOT / CASES_FILE_NAME,
        Path.home() / "Downloads" / CASES_FILE_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return FIXTURE_PATH
