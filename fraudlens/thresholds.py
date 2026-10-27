"""Decision-threshold analysis, kept separate from model scoring.

The model produces a *score*; a *threshold* turns it into a decision. The precision-recall curve
describes the ranking over all thresholds, whereas a confusion matrix describes one threshold.

Selection helpers here must be fed **validation** scores (out-of-fold predictions on the training
partition). Feeding them test scores would turn the final test set into a tuning set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .costs import CostParams, simulate_costs


class ThresholdSelectionError(ValueError):
    """Raised when a strategy cannot be satisfied (e.g. unreachable recall target)."""


def _validate(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape or y.size == 0:
        raise ThresholdSelectionError("y_true and scores must be non-empty and have the same length.")
    if not np.isfinite(s).all():
        raise ThresholdSelectionError("Scores contain NaN or infinite values.")
    if y.sum() == 0:
        raise ThresholdSelectionError("No positive observation: thresholds cannot be assessed.")
    return y, s


def threshold_table(y_true, scores, thresholds=config.THRESHOLD_GRID) -> pd.DataFrame:
    """Precision, recall, F1 and confusion counts for each threshold (flag ``score >= t``)."""
    y, s = _validate(y_true, scores)
    ths = np.asarray(list(thresholds), dtype=float)
    if ths.size == 0 or not np.isfinite(ths).all():
        raise ThresholdSelectionError("thresholds must be a non-empty list of finite numbers.")
    n_pos, n = int(y.sum()), y.size
    rows = []
    for t in ths:
        flagged = s >= t
        tp = int((flagged & (y == 1)).sum())
        fp = int(flagged.sum()) - tp
        fn, tn = n_pos - tp, n - n_pos - fp
        n_flag = tp + fp
        precision = tp / n_flag if n_flag else 0.0
        recall = tp / n_pos
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            dict(threshold=float(t), n_flagged=n_flag, flag_rate=n_flag / n, tp=tp, fp=fp, tn=tn, fn=fn,
                 precision=precision, recall=recall, f1=f1)
        )
    return pd.DataFrame(rows)


def candidate_curve(y_true, scores) -> pd.DataFrame:
    """Metrics at every distinct score value, in decreasing-threshold order (vectorised)."""
    y, s = _validate(y_true, scores)
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    last_of_tie = np.append(np.where(np.diff(s_sorted) != 0)[0], s_sorted.size - 1)
    tp, fp = tps[last_of_tie], fps[last_of_tie]
    n_pos, n = int(y.sum()), y.size
    flagged = tp + fp
    precision = tp / flagged
    recall = tp / n_pos
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    return pd.DataFrame(
        dict(threshold=s_sorted[last_of_tie], n_flagged=flagged, tp=tp, fp=fp, fn=n_pos - tp,
             tn=n - n_pos - fp, precision=precision, recall=recall, f1=f1)
    )


@dataclass
class ThresholdChoice:
    """A threshold chosen on validation scores, with the rule that produced it."""

    threshold: float
    strategy: str
    params: dict = field(default_factory=dict)
    validation_metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"threshold": self.threshold, "strategy": self.strategy, "params": self.params,
                "validation_metrics": self.validation_metrics}


def _choice(row: pd.Series, strategy: str, params: dict) -> ThresholdChoice:
    metrics = {k: (float(row[k]) if k in ("precision", "recall", "f1") else int(row[k]))
               for k in ("precision", "recall", "f1", "n_flagged", "tp", "fp", "fn", "tn")}
    return ThresholdChoice(float(row["threshold"]), strategy, params, metrics)


def select_threshold(y_val, scores_val, strategy: str, **params) -> ThresholdChoice:
    """Pick a threshold on validation data.

    Strategies
    ----------
    ``max_f1``            maximise F1;
    ``target_recall``     highest threshold reaching ``recall >= target`` (fewest alerts for that recall);
    ``target_precision``  lowest threshold reaching ``precision >= target`` (most recall for that precision);
    ``max_alerts``        lowest threshold keeping ``n_flagged <= max_alerts`` (review capacity);
    ``min_cost``          lowest total cost for ``cost_params`` (a :class:`CostParams`), optional ``amounts``.
    Ties always resolve to the higher threshold (fewer alerts).
    """
    curve = candidate_curve(y_val, scores_val)
    if strategy == "max_f1":
        best = curve["f1"].max()
        row = curve[curve["f1"] == best].iloc[0]
        return _choice(row, strategy, {})
    if strategy == "target_recall":
        target = _unit_interval(params, "target")
        ok = curve[curve["recall"] >= target]
        if ok.empty:
            raise ThresholdSelectionError(f"Recall {target:.2f} is unreachable on the validation data.")
        return _choice(ok.iloc[0], strategy, {"target": target})
    if strategy == "target_precision":
        target = _unit_interval(params, "target")
        ok = curve[curve["precision"] >= target]
        if ok.empty:
            raise ThresholdSelectionError(f"Precision {target:.2f} is unreachable on the validation data.")
        return _choice(ok.iloc[-1], strategy, {"target": target})
    if strategy == "max_alerts":
        k = params.get("max_alerts")
        if k is None or int(k) != k or k < 1:
            raise ThresholdSelectionError("max_alerts must be a positive integer.")
        ok = curve[curve["n_flagged"] <= k]
        if ok.empty:
            raise ThresholdSelectionError(f"Even the highest score flags more than {int(k)} transactions.")
        return _choice(ok.iloc[-1], strategy, {"max_alerts": int(k)})
    if strategy == "min_cost":
        cost_params = params.get("cost_params")
        if not isinstance(cost_params, CostParams):
            raise ThresholdSelectionError("min_cost requires cost_params=CostParams(...).")
        table = simulate_costs(y_val, scores_val, curve["threshold"].to_numpy(), cost_params, params.get("amounts"))
        best = table["total_cost"].min()
        thr = table[table["total_cost"] == best]["threshold"].max()
        row = curve[curve["threshold"] == thr].iloc[0]
        return _choice(row, strategy, {"cost_params": cost_params.__dict__ | {"estimated_total_cost": float(best)}})
    raise ThresholdSelectionError(
        f"Unknown strategy '{strategy}'. Choose from max_f1, target_recall, target_precision, max_alerts, min_cost."
    )


def _unit_interval(params: dict, key: str) -> float:
    v = params.get(key)
    if v is None or not (0.0 < float(v) <= 1.0):
        raise ThresholdSelectionError(f"'{key}' must be a number in (0, 1].")
    return float(v)
