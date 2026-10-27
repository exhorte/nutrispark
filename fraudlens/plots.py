"""Matplotlib figures shared by the report writer and the Streamlit app (no pyplot global state)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .evaluation import precision_recall_points

PALETTE = ["#1f6feb", "#d1342f", "#2da44e", "#9a6700", "#8250df", "#0a7c86", "#6e7781", "#bf3989"]


def _fig(w: float = 7.0, h: float = 4.2) -> tuple[Figure, object]:
    fig = Figure(figsize=(w, h), dpi=110, layout="constrained")
    return fig, fig.subplots()


def save_fig(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str = "Precision-recall curves",
    marker: tuple[float, float, str] | None = None,
) -> Figure:
    """``curves`` maps a label to ``(y_true, scores)``. The dotted line is the no-skill precision.

    ``marker=(recall, precision, label)`` draws one operating point (a decision at a given threshold).
    """
    fig, ax = _fig()
    prevalence = None
    for i, (label, (y, s)) in enumerate(curves.items()):
        pts = precision_recall_points(y, s)
        ax.plot(pts["recall"], pts["precision"], label=label, color=PALETTE[i % len(PALETTE)], lw=1.8)
        prevalence = float(np.mean(y))
    if prevalence is not None:
        ax.axhline(prevalence, color="#6e7781", ls=":", lw=1, label=f"no skill ({prevalence:.4f})")
    if marker is not None:
        ax.scatter([marker[0]], [marker[1]], color="#d1342f", zorder=5, s=45, label=marker[2])
    ax.set(xlabel="Recall", ylabel="Precision", title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    return fig


def cv_metric_by_config(fold_metrics: pd.DataFrame, metric: str = "average_precision") -> Figure:
    """Per-fold values of ``metric`` for every configuration (dots) with the mean (bar)."""
    order = fold_metrics.groupby("config_id")[metric].mean().sort_values().index.tolist()
    fig, ax = _fig(7.0, 0.45 * len(order) + 1.6)
    for i, cid in enumerate(order):
        vals = fold_metrics.loc[fold_metrics["config_id"] == cid, metric]
        ax.plot([vals.mean()] * 2, [i - 0.3, i + 0.3], color="#1f6feb", lw=2.5)
        ax.scatter(vals, np.full(len(vals), i), color="#6e7781", s=18, zorder=3)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set(xlabel=f"{metric.replace('_', ' ')} per fold (dots) and mean (bar)", title="Cross-validation by configuration")
    ax.grid(axis="x", alpha=0.25)
    return fig


def threshold_metrics_plot(table: pd.DataFrame, marker: float | None = None) -> Figure:
    fig, ax = _fig()
    for col, color in (("precision", PALETTE[0]), ("recall", PALETTE[1]), ("f1", PALETTE[2])):
        ax.plot(table["threshold"], table[col], label=col, color=color, lw=1.8)
    if marker is not None:
        ax.axvline(marker, color="#6e7781", ls="--", lw=1, label=f"active threshold {marker:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Metric", title="Precision, recall and F1 by threshold",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    return fig


def calibration_plot(curves: dict[str, pd.DataFrame], title: str = "Reliability curve") -> Figure:
    """``curves`` maps a label to the output of ``calibration_curve_data``. Log axes show rare-event scales."""
    fig, ax = _fig(5.6, 5.0)
    lim = [1e-4, 1.0]
    ax.plot(lim, lim, color="#6e7781", ls=":", label="perfect calibration")
    for i, (label, c) in enumerate(curves.items()):
        c = c[(c["mean_predicted"] > 0) & (c["fraction_positive"] > 0)]
        ax.plot(c["mean_predicted"], c["fraction_positive"], marker="o", ms=4, lw=1.5,
                color=PALETTE[i % len(PALETTE)], label=label)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Mean predicted score (log scale)",
           ylabel="Observed fraud rate (log scale)", title=title)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    return fig


def cost_plot(table: pd.DataFrame, title: str = "Estimated total cost by threshold") -> Figure:
    fig, ax = _fig()
    ax.stackplot(
        table["threshold"],
        table["fn_cost_total"], table["fp_cost_total"], table["review_cost_total"],
        labels=["missed frauds", "false alarms", "manual review"],
        colors=[PALETTE[1], PALETTE[3], PALETTE[0]], alpha=0.85,
    )
    ax.set(xlabel="Decision threshold", ylabel="Hypothetical cost (user units)", title=title, xlim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    return fig


def score_histogram(scores: np.ndarray, threshold: float | None = None, title: str = "Risk score distribution") -> Figure:
    fig, ax = _fig(7.0, 3.4)
    ax.hist(np.asarray(scores, dtype=float), bins=40, color=PALETTE[0], alpha=0.85)
    ax.set_yscale("log")
    if threshold is not None:
        ax.axvline(threshold, color=PALETTE[1], ls="--", lw=1.2, label=f"threshold {threshold:.2f}")
        ax.legend(fontsize=8)
    ax.set(xlabel="Fraud risk score", ylabel="Transactions (log scale)", title=title, xlim=(0, 1))
    ax.grid(alpha=0.25)
    return fig
