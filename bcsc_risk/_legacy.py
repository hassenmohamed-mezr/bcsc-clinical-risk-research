"""Import aliases for model artifacts pickled before the package rename.

The joblib files in ``models/`` were saved when the code lived in ``src/``; a
pickle stores the module path of every custom class it holds
(``src.preprocessing.pipeline.OrdinalWithUnknown``,
``src.training.pipeline.SampleWeightPipeline``,
``src.training.cv.WeightedStratifiedKFold``). This finder resolves those old
paths to the new modules on demand, so the artifacts load unchanged and their
SHA-256 hashes stay valid. Artifacts saved from now on record the new paths.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import types

LEGACY_MODULES: dict[str, str] = {
    "src.preprocessing.pipeline": "bcsc_risk.features.encoders",
    "src.preprocessing.raw_input_mapping": "bcsc_risk.features.mapping",
    "src.training.pipeline": "bcsc_risk.training.artifacts",
    "src.training.cv": "bcsc_risk.training.cv",
    "src.training.config": "bcsc_risk.training.config",
    "src.data.load_splits": "bcsc_risk.data.load",
    "src.config": "bcsc_risk.config",
}
_PARENTS = {name.rsplit(".", i)[0] for name in LEGACY_MODULES for i in range(1, name.count(".") + 1)}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str | None):
        self.target = target

    def create_module(self, spec):
        if self.target is None:
            module = types.ModuleType(spec.name)
            module.__path__ = []  # a package placeholder: src, src.training, ...
            return module
        return importlib.import_module(self.target)

    def exec_module(self, module):
        return None


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in LEGACY_MODULES:
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader(LEGACY_MODULES[fullname]))
        if fullname in _PARENTS:
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader(None), is_package=True)
        return None


def install() -> None:
    """Register the finder once (appended: a real ``src`` package would still win)."""
    if not any(isinstance(f, _LegacyFinder) for f in sys.meta_path):
        sys.meta_path.append(_LegacyFinder())
