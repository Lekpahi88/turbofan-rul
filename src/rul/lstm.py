"""Week 3: sequence model. An LSTM reads the last `window` cycles of sensors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import DEFAULT_RUL_CAP, SENSOR_COLS

# The network learns RUL / Y_SCALE (0-1) and predictions are multiplied back.
# Unscaled targets (0-125) let it collapse to predicting the mean.
Y_SCALE = float(DEFAULT_RUL_CAP)


class Scaler:
    """Min-max scaling fit on training sensors only."""

    def fit(self, df: pd.DataFrame, cols: list[str]) -> Scaler:
        self.cols = cols
        self.lo = df[cols].min().to_numpy()
        self.hi = df[cols].max().to_numpy()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        span = np.where(self.hi - self.lo == 0, 1.0, self.hi - self.lo)
        return ((df[self.cols].to_numpy() - self.lo) / span).astype(np.float32)


def make_windows(df: pd.DataFrame, x: np.ndarray, window: int, last_only: bool = False):
    """Slide a window over each engine. Short engines are front-padded with their first row."""
    xs, ys = [], []
    for idx in df.groupby("unit").indices.values():
        seq = x[idx]
        if len(seq) < window:
            seq = np.vstack([np.repeat(seq[:1], window - len(seq), axis=0), seq])
        rul = df["rul"].to_numpy()[idx] if "rul" in df else None
        starts = [len(seq) - window] if last_only else range(len(seq) - window + 1)
        for s in starts:
            xs.append(seq[s : s + window])
            if rul is not None:
                ys.append(rul[min(s + window, len(rul)) - 1])
    X = torch.tensor(np.stack(xs))
    y = torch.tensor(np.array(ys, dtype=np.float32)) if ys else None
    return X, y


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def train_lstm(train: pd.DataFrame, window: int = 30, epochs: int = 20, lr: float = 1e-3, seed: int = 42):
    torch.manual_seed(seed)
    sensors = [c for c in SENSOR_COLS if train[c].std() > 1e-4]
    scaler = Scaler().fit(train, sensors)
    X, y = make_windows(train, scaler.transform(train), window)
    loader = DataLoader(TensorDataset(X, y / Y_SCALE), batch_size=256, shuffle=True)
    model = LSTMRegressor(len(sensors))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {epoch + 1:>3}  train RMSE {np.sqrt(total / len(X)) * Y_SCALE:.2f}")
    return {"model": model, "scaler": scaler, "window": window, "name": "lstm"}


@torch.no_grad()
def predict_last(bundle, df: pd.DataFrame) -> np.ndarray:
    bundle["model"].eval()
    X, _ = make_windows(df.drop(columns=["rul"], errors="ignore"), bundle["scaler"].transform(df), bundle["window"], last_only=True)
    return np.clip(bundle["model"](X).numpy() * Y_SCALE, 0, None)
