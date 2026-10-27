"""Metrics for rare-event classification.

Naming matters here:

* ``average_precision`` is ``sklearn.metrics.average_precision_score`` — a step-wise summary of the
  precision-recall curve. It is **not** the trapezoidal area under that curve.
* ``tn, fp, fn, tp`` come from ``confusion_matrix(labels=[0, 1]).ravel()`` i.e. sklearn's layout
  ``[[tn, fp], [fn, tp]]`` (rows = actual, columns = predicted).
* Ranking metrics (Average Precision, ROC-AUC) do not depend on a threshold; precision, recall,
  F1, balanced accuracy and the confusion counts describe a decision at a given threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import config

NAN = float("nan")


def _as_arrays(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true and scores must have the same length ({y.shape[0]} vs {s.shape[0]}).")
    if y.size == 0:
        raise ValueError("Cannot evaluate an empty set of predictions.")
    if not np.isfinite(s).all():
        raise ValueError("Scores contain NaN or infinite values.")
    return y, s


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """Return ``{'tn','fp','fn','tp'}`` with the correct orientation (see module docstring)."""
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_pred).astype(int).ravel()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def threshold_metrics(y_true, scores, threshold: float = config.DEFAULT_THRESHOLD) -> dict[str, float]:
    """Decision metrics when flagging every transaction with ``score >= threshold``."""
    y, s = _as_arrays(y_true, scores)
    pred = (s >= threshold).astype(int)
    counts = confusion_counts(y, pred)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    bal = balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else NAN
    return {
        "threshold": float(threshold),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "balanced_accuracy": float(bal),
        "n_flagged": int(pred.sum()),
        **counts,
    }


def ranking_metrics(y_true, scores) -> dict[str, float]:
    """Threshold-free ranking quality. Undefined (NaN) when only one class is present."""
    y, s = _as_arrays(y_true, scores)
    if len(np.unique(y)) < 2:
        return {"average_precision": NAN, "roc_auc": NAN}
    return {
        "average_precision": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
    }


def probability_metrics(y_true, probs) -> dict[str, float]:
    """Brier score and log loss; only meaningful when ``probs`` are probabilities in [0, 1]."""
    y, p = _as_arrays(y_true, probs)
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("Probability metrics require scores within [0, 1].")
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
    }


def evaluate_scores(y_true, scores, threshold: float = config.DEFAULT_THRESHOLD) -> dict[str, float]:
    """All metrics at once, plus the class counts that give the numbers their context."""
    y, s = _as_arrays(y_true, scores)
    return {
        "n_obs": int(y.size),
        "n_pos": int(y.sum()),
        "prevalence": float(y.mean()),
        **ranking_metrics(y, s),
        **threshold_metrics(y, s, threshold),
        **probability_metrics(y, s),
    }


def precision_recall_points(y_true, scores) -> pd.DataFrame:
    """Points of the precision-recall curve (``threshold`` is NaN for the final (1, 0) point)."""
    y, s = _as_arrays(y_true, scores)
    precision, recall, thresholds = precision_recall_curve(y, s)
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "threshold": np.append(thresholds, np.nan)}
    )


METRIC_COLUMNS = [
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "brier",
    "log_loss",
]
COUNT_COLUMNS = ["tn", "fp", "fn", "tp"]
