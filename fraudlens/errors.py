"""Error analysis for labelled data: TP / FP / TN / FN, filters and per-bin error rates.

Only meaningful when the true label is known. For unlabelled transactions FraudLens can score
and flag, but it cannot say which flags are correct. Nothing here prints individual rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

OUTCOMES = ("TP", "FP", "TN", "FN")


def label_outcomes(y_true, scores, threshold: float) -> pd.Series:
    """Categorical outcome per row for the decision ``score >= threshold``."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same length.")
    pred = s >= threshold
    out = np.where(pred & (y == 1), "TP", np.where(pred & (y == 0), "FP", np.where(~pred & (y == 0), "TN", "FN")))
    return pd.Series(pd.Categorical(out, categories=list(OUTCOMES)), name="outcome")


def build_error_frame(features: pd.DataFrame, y_true, scores, threshold: float) -> pd.DataFrame:
    """Features + label + score + outcome, aligned on the features' index."""
    frame = features.copy()
    frame[config.TARGET] = np.asarray(y_true).astype(int)
    frame["score"] = np.asarray(scores, dtype=float)
    frame["outcome"] = label_outcomes(y_true, scores, threshold).to_numpy()
    return frame


def outcome_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["outcome"].value_counts()
    return {k: int(counts.get(k, 0)) for k in OUTCOMES}


def filter_errors(
    frame: pd.DataFrame,
    outcomes: tuple[str, ...] | list[str] | None = None,
    ranges: dict[str, tuple[float | None, float | None]] | None = None,
) -> pd.DataFrame:
    """Keep rows with the given outcomes and ``low <= column <= high`` for each range."""
    out = frame
    if outcomes:
        bad = set(outcomes) - set(OUTCOMES)
        if bad:
            raise ValueError(f"Unknown outcome(s): {sorted(bad)}")
        out = out[out["outcome"].isin(outcomes)]
    for col, (low, high) in (ranges or {}).items():
        if col not in out.columns:
            raise KeyError(f"Unknown column '{col}'.")
        if low is not None:
            out = out[out[col] >= low]
        if high is not None:
            out = out[out[col] <= high]
    return out


def worst_errors(frame: pd.DataFrame, outcome: str, n: int = 20) -> pd.DataFrame:
    """Most confident mistakes: highest-scored false positives or lowest-scored false negatives."""
    if outcome not in ("FP", "FN"):
        raise ValueError("outcome must be 'FP' or 'FN'.")
    sub = frame[frame["outcome"] == outcome]
    return sub.sort_values("score", ascending=(outcome == "FN")).head(n)


def error_rates_by_bin(frame: pd.DataFrame, column: str, n_bins: int = 5) -> pd.DataFrame:
    """Recall and false-alarm rate per quantile bin of ``column`` (e.g. Amount, Time)."""
    if column not in frame.columns:
        raise KeyError(f"Unknown column '{column}'.")
    bins = pd.qcut(frame[column], q=n_bins, duplicates="drop")
    rows = []
    for interval, sub in frame.groupby(bins, observed=True):
        c = outcome_counts(sub)
        n_pos, n_neg = c["TP"] + c["FN"], c["FP"] + c["TN"]
        rows.append(
            {
                "bin": str(interval), "n": len(sub), "n_fraud": n_pos, "tp": c["TP"], "fn": c["FN"],
                "fp": c["FP"], "tn": c["TN"],
                "recall": c["TP"] / n_pos if n_pos else float("nan"),
                "false_alarm_rate": c["FP"] / n_neg if n_neg else float("nan"),
            }
        )
    return pd.DataFrame(rows)
