"""Hypothetical cost simulation for decision thresholds.

All costs are **assumptions supplied by the user**, in one arbitrary currency unit, applied to
the batch of transactions being analysed. Nothing here estimates the real losses of a bank.

Total estimated cost = FN x cost_fn  +  FP x cost_fp  +  reviewed x review_cost

* ``fn`` frauds that were not caught (missed, or flagged but beyond the review capacity);
* ``fp`` legitimate transactions flagged *and reviewed* (customer friction / blocked payment);
* ``reviewed`` flagged transactions an analyst actually looks at: ``min(flagged, capacity)``.

Assumptions (also in docs/THRESHOLD_AND_COSTS.md):

1. ``cost_fp`` (friction for a legitimate customer) and ``review_cost`` (analyst time) are
   separate and both apply to a falsely flagged transaction.
2. With a review capacity ``K``, only the ``K`` highest-scoring flagged transactions are reviewed;
   the remaining flagged ones are not acted upon (frauds among them count as missed).
3. ``fn_cost_mode='amount'`` charges each missed fraud its own ``Amount`` times ``cost_fn``
   (``cost_fn`` is then a loss *fraction*, e.g. 1.0 = the full amount); ``'fixed'`` charges ``cost_fn``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class CostParameterError(ValueError):
    """Raised for invalid cost parameters."""


@dataclass(frozen=True)
class CostParams:
    cost_fn: float
    cost_fp: float
    review_cost: float = 0.0
    review_capacity: int | None = None
    fn_cost_mode: str = "fixed"  # "fixed" | "amount"

    def __post_init__(self) -> None:
        for name in ("cost_fn", "cost_fp", "review_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise CostParameterError(f"{name} must be a number.")
            if not np.isfinite(value) or value < 0:
                raise CostParameterError(f"{name} must be finite and non-negative (got {value}).")
        if self.review_capacity is not None:
            if int(self.review_capacity) != self.review_capacity or self.review_capacity < 1:
                raise CostParameterError("review_capacity must be a positive integer or None.")
        if self.fn_cost_mode not in ("fixed", "amount"):
            raise CostParameterError("fn_cost_mode must be 'fixed' or 'amount'.")


def total_cost(tp: int, fp: int, fn: int, params: CostParams, *, missed_amount: float | None = None) -> dict[str, float]:
    """Cost breakdown for given counts. ``reviewed`` is ``tp + fp``."""
    for name, v in (("tp", tp), ("fp", fp), ("fn", fn)):
        if v < 0 or int(v) != v:
            raise CostParameterError(f"{name} must be a non-negative integer (got {v}).")
    if params.fn_cost_mode == "amount":
        if missed_amount is None or missed_amount < 0:
            raise CostParameterError("fn_cost_mode='amount' requires a non-negative missed_amount.")
        fn_total = float(missed_amount) * params.cost_fn
    else:
        fn_total = fn * params.cost_fn
    fp_total = fp * params.cost_fp
    review_total = (tp + fp) * params.review_cost
    return {
        "fn_cost_total": fn_total,
        "fp_cost_total": fp_total,
        "review_cost_total": review_total,
        "total_cost": fn_total + fp_total + review_total,
    }


def simulate_costs(
    y_true,
    scores,
    thresholds,
    params: CostParams,
    amounts=None,
) -> pd.DataFrame:
    """Cost, detected/missed frauds, false alarms and review volume for each threshold."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape or y.size == 0:
        raise CostParameterError("y_true and scores must be non-empty and have the same length.")
    if not np.isfinite(s).all():
        raise CostParameterError("Scores contain NaN or infinite values.")
    if params.fn_cost_mode == "amount":
        if amounts is None:
            raise CostParameterError("fn_cost_mode='amount' requires the Amount column.")
        a = np.asarray(amounts, dtype=float).ravel()
        if a.shape != y.shape or not np.isfinite(a).all():
            raise CostParameterError("amounts must be finite and aligned with y_true.")
    else:
        a = np.zeros_like(s)
    ths = np.asarray(list(thresholds), dtype=float)
    if ths.size == 0 or not np.isfinite(ths).all():
        raise CostParameterError("thresholds must be a non-empty list of finite numbers.")

    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted, a_sorted = s[order], y[order], a[order]
    cum_tp = np.concatenate([[0], np.cumsum(y_sorted)])
    cum_caught_amount = np.concatenate([[0.0], np.cumsum(y_sorted * a_sorted)])
    n_pos = int(y.sum())
    total_fraud_amount = float((y * a).sum())

    rows = []
    for t in ths:
        n_above = int((s_sorted >= t).sum())
        reviewed = n_above if params.review_capacity is None else min(n_above, int(params.review_capacity))
        tp = int(cum_tp[reviewed])
        fp = reviewed - tp
        fn = n_pos - tp
        missed_amount = total_fraud_amount - float(cum_caught_amount[reviewed])
        c = total_cost(tp, fp, fn, params, missed_amount=missed_amount)
        rows.append(
            {
                "threshold": float(t),
                "n_flagged": n_above,
                "n_reviewed": reviewed,
                "capacity_binding": bool(params.review_capacity is not None and n_above > params.review_capacity),
                "frauds_detected": tp,
                "frauds_missed": fn,
                "false_alarms": fp,
                "precision": tp / reviewed if reviewed else 0.0,
                "recall": tp / n_pos if n_pos else float("nan"),
                **c,
            }
        )
    return pd.DataFrame(rows)


def reference_scenarios(y_true, params: CostParams, amounts=None) -> pd.DataFrame:
    """Two bookends: flag nothing, and review everything (subject to capacity). Needs no model."""
    y = np.asarray(y_true).astype(int).ravel()
    # A score of 1 for everyone flags all rows; ties are broken by input order, which is fine
    # for a bookend. A threshold above any score flags nothing.
    ones = np.ones_like(y, dtype=float)
    everything = simulate_costs(y, ones, [1.0], params, amounts)
    nothing = simulate_costs(y, ones, [2.0], params, amounts)
    out = pd.concat([nothing.assign(scenario="flag nothing"), everything.assign(scenario="review everything")])
    return out[["scenario", *[c for c in out.columns if c != "scenario"]]].reset_index(drop=True)


def best_threshold_by_cost(table: pd.DataFrame) -> pd.Series:
    """Row with the lowest total cost; ties go to the higher threshold (fewer alerts)."""
    if table.empty:
        raise CostParameterError("Empty cost table.")
    best = table["total_cost"].min()
    return table[table["total_cost"] == best].sort_values("threshold", ascending=False).iloc[0]


__all__ = [
    "CostParams",
    "CostParameterError",
    "total_cost",
    "simulate_costs",
    "reference_scenarios",
    "best_threshold_by_cost",
]
