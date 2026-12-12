"""HTTP wrapper around bcsc_risk.inference.predictor, used by the HIMDAL backend.

Run from the repository root:
    uvicorn api.risk_api:app --host 127.0.0.1 --port 8001

POST /api/risk/predict   JSON with the 11 human-readable fields (any of them may be null)
                         -> {"logistic_regression", "gradient_boosting", "mlp", "random_forest", "weighted_average"}  (probabilities 0..1)
                            + "model_version" (str) and "warnings" (list of {"code", "message"}): additive keys
                         weighted_average = SUPMT_CONFIG.MODEL_WEIGHTS (currently LR and GB only)
GET  /api/health
Validation errors from the tool come back as HTTP 422 with the tool's own message.
"""
from __future__ import annotations

import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bcsc_risk.inference import predictor as SUPMT  # noqa: E402
from bcsc_risk.features.mapping import InputMappingError  # noqa: E402

LOCK = threading.Lock()


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: float | None = None
    bmi: float | None = None
    has_given_birth: bool | None = None
    age_at_first_birth: float | None = None
    is_postmenopausal: bool | None = None
    menopause_type: str | None = None
    currently_on_hrt: bool | None = None
    first_degree_relatives_with_breast_cancer: str | None = None
    breast_density: str | None = None
    prior_breast_procedure: bool | None = None
    last_mammogram_result: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    SUPMT.get_system()                   # load and verify all artifacts once (raises SUPMTError if something is missing)
    print("clinical risk service ready")
    yield


app = FastAPI(title="HIMDAL clinical risk", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/risk/predict")
def predict(patient: Patient):
    try:
        with LOCK:
            return SUPMT.predict_patient(patient.model_dump(), verbose=False)
    except InputMappingError as e:
        raise HTTPException(422, str(e)) from e
    except SUPMT.SUPMTError as e:
        raise HTTPException(500, str(e)) from e
