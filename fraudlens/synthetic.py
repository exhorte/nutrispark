"""Synthetic transactions that follow the FraudLens schema.

**This is not fraud data.** It exists so that tests, smoke runs and the demo app can exercise
the full pipeline without the real dataset. Any metric computed on it says nothing about
real fraud detection; runs on it are tagged ``data_source = "synthetic"`` in every artifact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def make_synthetic_transactions(
    n_rows: int = 6000,
    fraud_rate: float = 0.02,
    seed: int = config.RANDOM_STATE,
    signal: float = 1.2,
) -> pd.DataFrame:
    """Return a frame with columns ``Time, V1..V28, Amount, Class``.

    Legitimate rows are standard normal; frauds are shifted on a handful of components with a
    wider spread, so classes overlap (no perfect separation). ``signal`` scales the shift.
    """
    if n_rows < 200:
        raise ValueError("n_rows must be at least 200 to keep both classes populated.")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be in (0, 0.5).")
    rng = np.random.default_rng(seed)
    n_fraud = max(int(round(n_rows * fraud_rate)), 30)
    y = np.zeros(n_rows, dtype="int64")
    y[rng.choice(n_rows, size=n_fraud, replace=False)] = 1

    V = rng.normal(size=(n_rows, 28))
    shift = np.zeros(28)
    shift[[0, 2, 3, 9, 13, 16]] = [-1.5, -1.2, 1.0, -1.4, -1.6, -1.0]
    fraud = y == 1
    V[fraud] = V[fraud] * 1.4 + shift * signal

    amount = np.round(rng.lognormal(mean=3.4, sigma=1.3, size=n_rows), 2)
    amount[fraud] = np.round(rng.lognormal(mean=3.0, sigma=1.6, size=int(fraud.sum())), 2)
    time = np.sort(rng.uniform(0, 172_792, size=n_rows)).round(0)

    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df[config.TARGET] = y
    return df
