"""Tiny fake C-MAPSS files so tests and CI run without the real dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _engine(rng, n_cycles: int) -> np.ndarray:
    t = np.arange(1, n_cycles + 1)
    health = np.exp((t - n_cycles) / 40.0)  # rises sharply near failure
    settings = rng.normal(0, 0.002, (n_cycles, 3))
    sensors = np.empty((n_cycles, 21))
    for i in range(21):
        if i in (0, 4, 9, 15, 17, 18):  # flat sensors, like the real FD001
            sensors[:, i] = 100.0 + i
        else:
            sensors[:, i] = 500 + 10 * i + rng.choice([-1, 1]) * 5 * health + rng.normal(0, 0.3, n_cycles)
    return np.column_stack([t, settings, sensors])


def write_fake_subset(root: Path, subset: str = "FD001", n_train: int = 30, n_test: int = 10, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)

    def dump(name, engines):
        rows = [np.column_stack([np.full(len(e), u + 1), e]) for u, e in enumerate(engines)]
        np.savetxt(root / name, np.vstack(rows), fmt="%.4f")

    dump(f"train_{subset}.txt", [_engine(rng, int(rng.integers(150, 260))) for _ in range(n_train)])
    lives = rng.integers(150, 260, n_test)
    cut = [int(rng.integers(40, life - 10)) for life in lives]
    dump(f"test_{subset}.txt", [_engine(rng, life)[:c] for life, c in zip(lives, cut)])
    np.savetxt(root / f"RUL_{subset}.txt", lives - np.array(cut), fmt="%d")
    return root
