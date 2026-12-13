"""FastAPI service: POST an engine's recent cycles, get its predicted RUL.

    MODEL_PATH=models/FD001_gbm.joblib uvicorn rul.api:app --reload
"""

from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__, baseline
from .data import SENSOR_COLS, SETTING_COLS

app = FastAPI(title="Turbofan RUL API", version=__version__)


class Cycle(BaseModel):
    cycle: int = Field(ge=1)
    settings: list[float] = Field(min_length=3, max_length=3)
    sensors: list[float] = Field(min_length=21, max_length=21)


class PredictRequest(BaseModel):
    unit: int = 1
    cycles: list[Cycle] = Field(min_length=1)


class PredictResponse(BaseModel):
    unit: int
    predicted_rul: float
    model: str


@lru_cache
def get_bundle():
    path = os.getenv("MODEL_PATH", "models/FD001_gbm.joblib")
    if not os.path.exists(path):
        raise HTTPException(503, f"Model not found at {path}. Run training first.")
    return baseline.load(path)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    bundle = get_bundle()
    rows = [
        {"unit": req.unit, "cycle": c.cycle, **dict(zip(SETTING_COLS, c.settings)), **dict(zip(SENSOR_COLS, c.sensors))}
        for c in req.cycles
    ]
    pred = baseline.predict_last(bundle, pd.DataFrame(rows))
    return PredictResponse(unit=req.unit, predicted_rul=round(float(pred[0]), 1), model=bundle["name"])
