"""Classic-ML baselines: predict RUL from engineered features of every cycle."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FeatureBuilder, last_cycle_rows
from .metrics import nasa_score, rmse

MODELS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "gbm": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42),
}


def train_baseline(train: pd.DataFrame, model: str = "gbm", window: int = 10):
    fb = FeatureBuilder(window=window).fit(train)
    X = fb.transform(train)
    reg = MODELS[model]()
    reg.fit(X[fb.feature_names], X["rul"])
    return {"model": reg, "features": fb, "name": model}


def predict_last(bundle, df: pd.DataFrame) -> np.ndarray:
    """Predict RUL at each engine's latest cycle."""
    X = last_cycle_rows(bundle["features"].transform(df))
    return np.clip(bundle["model"].predict(X[bundle["features"].feature_names]), 0, None)


def evaluate(bundle, df: pd.DataFrame, true_rul) -> dict:
    pred = predict_last(bundle, df)
    return {"model": bundle["name"], "rmse": rmse(true_rul, pred), "nasa_score": nasa_score(true_rul, pred)}


def save(bundle, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path: str | Path):
    return joblib.load(path)
