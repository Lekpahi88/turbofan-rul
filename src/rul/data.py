"""Load C-MAPSS files and build RUL labels.

Each raw file is space-separated with no header:
unit, cycle, 3 operational settings, 21 sensors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

# Piecewise-linear target: early in life an engine looks healthy, so RUL is
# capped. 125 is the common choice in the literature for FD001.
DEFAULT_RUL_CAP = 125


def read_cmapss(path: str | Path) -> pd.DataFrame:
    """Read one train_/test_ file into a typed DataFrame."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(COLUMNS)]  # files end with trailing spaces
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def add_train_rul(df: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Training engines run to failure: RUL = last cycle - current cycle."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def load_split(data_dir: str | Path, subset: str = "FD001", cap: int | None = DEFAULT_RUL_CAP):
    """Return (train_df with rul, test_df, true_rul_per_test_unit)."""
    data_dir = Path(data_dir)
    train = add_train_rul(read_cmapss(data_dir / f"train_{subset}.txt"), cap)
    test = read_cmapss(data_dir / f"test_{subset}.txt")
    true_rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy()
    if cap is not None:
        true_rul = np.minimum(true_rul, cap)
    return train, test, true_rul


def split_units(df: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42):
    """Split by engine, never by row, so no engine leaks into validation."""
    units = df["unit"].unique()
    rng = np.random.default_rng(seed)
    val_units = rng.choice(units, size=max(1, int(len(units) * val_fraction)), replace=False)
    is_val = df["unit"].isin(val_units)
    return df[~is_val].copy(), df[is_val].copy()


def truncate_units(df: pd.DataFrame, min_cycles: int = 30, seed: int = 42) -> pd.DataFrame:
    """Cut each engine off at a random cycle, the way the test set is built.

    Scoring validation engines at their last cycle (the failure point, RUL = 0)
    makes validation far easier than test. Truncating mimics the test set.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("unit"):
        n = len(g)
        cut = int(rng.integers(min(min_cycles, n), n + 1))
        keep.append(g.iloc[:cut])
    return pd.concat(keep)
