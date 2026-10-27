"""Stability of performance across folds and across time.

Random stratified folds measure sampling variability. They say **nothing** about stability over
time: the public dataset spans two days, and shuffled folds mix early and late transactions.
The temporal hold-out below is a *stress test*, run inside the training partition so that the
final test set stays untouched; it is reported separately and never used for selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import config
from .evaluation import evaluate_scores
from .pipelines import ExperimentConfig, build_pipeline


def fold_dispersion(fold_metrics: pd.DataFrame, metric: str = config.PRIMARY_METRIC) -> pd.DataFrame:
    """Per-configuration mean, sample std (ddof=1), min and max of ``metric`` across folds."""
    g = fold_metrics.groupby("config_id")[metric]
    out = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1), "min": g.min(), "max": g.max(),
                        "n_folds": g.count()})
    out["range"] = out["max"] - out["min"]
    return out.reset_index()


def temporal_holdout(
    cfg: ExperimentConfig,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    fraction: float = config.TEMPORAL_HOLDOUT_FRACTION,
    profile: config.Profile | str = "full",
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Train on the earliest ``1-fraction`` of the training rows (by ``Time``), score the latest ``fraction``."""
    if not 0.0 < fraction < 0.5:
        raise ValueError("fraction must be in (0, 0.5).")
    order = np.argsort(X_train["Time"].to_numpy(), kind="mergesort")
    cut = int(round(len(order) * (1 - fraction)))
    early, late = order[:cut], order[cut:]
    y_early, y_late = y_train.iloc[early], y_train.iloc[late]
    if y_late.sum() < config.MIN_POSITIVES_PER_FOLD or y_early.sum() < config.MIN_POSITIVES_PER_FOLD:
        return {"available": False,
                "reason": f"too few frauds for a temporal hold-out (early {int(y_early.sum())}, late {int(y_late.sum())})"}
    pipe = clone(build_pipeline(cfg.model, cfg.strategy, profile=profile, random_state=seed))
    pipe.fit(X_train.iloc[early], y_early)
    scores = pipe.predict_proba(X_train.iloc[late])[:, 1]
    return {
        "available": True,
        "config_id": cfg.id,
        "n_train": int(len(early)),
        "n_eval": int(len(late)),
        "time_train_max": float(X_train["Time"].iloc[early].max()),
        "time_eval_min": float(X_train["Time"].iloc[late].min()),
        **evaluate_scores(y_late, scores, config.DEFAULT_THRESHOLD),
    }
