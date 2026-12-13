"""Feature engineering shared by the baseline and the API."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import SENSOR_COLS, SETTING_COLS


@dataclass
class FeatureBuilder:
    """Drops flat sensors, then adds rolling mean/std and a slope per sensor.

    Fit on training data only, then reuse the same object at inference.
    """

    window: int = 10
    min_std: float = 1e-4
    sensors: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        stds = df[SENSOR_COLS].std()
        self.sensors = [c for c in SENSOR_COLS if stds[c] > self.min_std]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.sensors:
            raise RuntimeError("FeatureBuilder must be fit before transform")
        df = df.sort_values(["unit", "cycle"]).copy()
        grouped = df.groupby("unit")
        feats = [df[["unit", "cycle", *SETTING_COLS, *self.sensors]]]
        for col in self.sensors:
            roll = grouped[col].rolling(self.window, min_periods=1)
            mean = roll.mean().reset_index(level=0, drop=True)
            std = roll.std().reset_index(level=0, drop=True).fillna(0.0)
            slope = (df[col] - grouped[col].shift(self.window - 1)).fillna(0.0) / self.window
            feats.append(
                pd.DataFrame(
                    {f"{col}_mean": mean, f"{col}_std": std, f"{col}_slope": slope},
                    index=df.index,
                )
            )
        out = pd.concat(feats, axis=1)
        if "rul" in df.columns:
            out["rul"] = df["rul"]
        return out

    @property
    def feature_names(self) -> list[str]:
        names = ["cycle", *SETTING_COLS, *self.sensors]
        for col in self.sensors:
            names += [f"{col}_mean", f"{col}_std", f"{col}_slope"]
        return names


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its most recent cycle (what we predict on in test)."""
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].sort_values("unit")
