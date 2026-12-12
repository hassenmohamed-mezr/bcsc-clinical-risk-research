from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contextlib
import io
import tkinter as tk

from bcsc_risk.inference import predictor as SUPMT
from bcsc_risk.inference.predictor import SUPMTError
from risk_gui import RiskApp
from bcsc_risk.features.mapping import InputMappingError


class ModelProbabilitiesApp(RiskApp):
    def __init__(self, root: tk.Tk) -> None:
        super().__init__(root)
        self.root.title("BCSC Model Probabilities")

    def _submit(self) -> None:
        self.result.configure(text="")
        self.error.configure(text="")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                output = SUPMT.predict_patient(self._patient())
        except (InputMappingError, SUPMTError, ValueError, TypeError, OSError) as exc:
            self.error.configure(text=str(exc))
            return

        self.result.configure(
            text=(
                f"Logistic Regression: {output['logistic_regression'] * 100:.2f}%\n"
                f"Gradient Boosting: {output['gradient_boosting'] * 100:.2f}%\n"
                f"MLP: {output['mlp'] * 100:.2f}%\n"
                f"Random Forest: {output['random_forest'] * 100:.2f}%\n"
                f"Weighted Average: {output['weighted_average'] * 100:.2f}%"
            )
        )


def main() -> None:
    root = tk.Tk()
    ModelProbabilitiesApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
