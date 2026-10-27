"""Probability calibration analysis.

Calibration is **always fitted on data the base model was not trained on**: ``CalibratedClassifierCV``
runs an internal cross-validation on the training rows it is given, fits the calibrator on
out-of-fold predictions, and (with ``ensemble=False``) refits the base estimator on all of them.
Whether calibration helps is judged by an *outer* cross-validation on the training partition
(nested), never by re-scoring the calibrator's own training predictions.

Why it matters here: SMOTE and class weights shift the model's scores away from real class
frequencies, so a score of 0.8 is not an 80 % fraud frequency. A good Average Precision says
the ranking is good; it says nothing about whether the scores are probabilities.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from . import config
from .evaluation import probability_metrics
from .pipelines import ExperimentConfig, build_pipeline


def calibration_curve_data(y_true, probs, n_bins: int = 10, strategy: str = "equal_frauds") -> pd.DataFrame:
    """Reliability-curve points: mean predicted probability vs observed fraud rate per bin.

    Strategies:
      ``equal_frauds`` (default) - bins sorted by decreasing score, each holding about the same number
          of frauds; the long tail of near-zero scores falls into the last bin. Keeps the high-score
          region readable when frauds are rare (equal-size bins would put it all in one bin);
      ``quantile``     - bins of equal size; ``uniform`` - equal-width bins on [0, 1].
    Bin boundaries never split a block of tied scores.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and probs must be non-empty and have the same length.")
    if strategy not in ("equal_frauds", "quantile", "uniform"):
        raise ValueError("strategy must be 'equal_frauds', 'quantile' or 'uniform'.")
    if strategy == "equal_frauds":
        order = np.argsort(-p, kind="mergesort")
        ps, ys = p[order], y[order]
        target = max(int(np.ceil(ys.sum() / n_bins)), 1)
        cum_pos = np.cumsum(ys)
        ends = np.append(np.where(np.diff(ps) != 0)[0], len(ps) - 1)
        bounds, start, last = [], 0, 0
        for e in ends:
            if cum_pos[e] - last >= target and len(bounds) < n_bins - 1:
                bounds.append((start, e))
                start, last = e + 1, cum_pos[e]
        if start <= len(ps) - 1:
            bounds.append((start, len(ps) - 1))
        rows = [(ps[a:b + 1].mean(), ys[a:b + 1].mean(), b - a + 1) for a, b in bounds]
        return pd.DataFrame(rows, columns=["mean_predicted", "fraction_positive", "n"]).iloc[::-1].reset_index(drop=True)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    if len(edges) < 3:  # (almost) constant scores: a single bin
        return pd.DataFrame({"mean_predicted": [p.mean()], "fraction_positive": [y.mean()], "n": [y.size]})
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    df = pd.DataFrame({"bin": idx, "p": p, "y": y})
    g = df.groupby("bin").agg(mean_predicted=("p", "mean"), fraction_positive=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)


def calibration_metrics(y_true, probs) -> dict[str, float]:
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    return {
        **probability_metrics(y, p),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
    }


def isotonic_allowed(y_train, inner_folds: int = config.CALIBRATION_INNER_FOLDS) -> tuple[bool, str]:
    """Isotonic regression overfits small samples; require enough frauds per calibration fold."""
    per_fold = int(np.asarray(y_train).sum()) // inner_folds
    if per_fold >= config.ISOTONIC_MIN_POSITIVES:
        return True, f"{per_fold} frauds per calibration fold (>= {config.ISOTONIC_MIN_POSITIVES})"
    return False, (
        f"only ~{per_fold} frauds per calibration fold (< {config.ISOTONIC_MIN_POSITIVES}); "
        "isotonic would overfit, sigmoid only"
    )


def wrap_calibrated(
    estimator,
    method: str = "sigmoid",
    *,
    inner_folds: int = config.CALIBRATION_INNER_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> CalibratedClassifierCV:
    """Calibrate ``estimator`` with an internal stratified CV (calibrator never sees its own fit data)."""
    if method not in ("sigmoid", "isotonic"):
        raise ValueError("method must be 'sigmoid' or 'isotonic'.")
    return CalibratedClassifierCV(
        estimator=clone(estimator),
        method=method,
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=random_state),
        ensemble=False,
    )


def evaluate_calibration_cv(
    cfg: ExperimentConfig,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    raw_oof: np.ndarray,
    methods: tuple[str, ...] = ("sigmoid",),
    *,
    profile: config.Profile | str = "full",
    seed: int = config.RANDOM_STATE,
    log=None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Nested comparison of raw vs calibrated probabilities on the outer validation folds.

    Returns per-fold metrics (``variant`` in {raw, sigmoid, isotonic}) and the out-of-fold
    calibrated probabilities for each method (same row order as ``y``).
    """
    log = log or (lambda *_: None)
    oof = {m: np.full(len(y), np.nan) for m in methods}
    rows = []
    for k, (tr, va) in enumerate(folds):
        y_va = y.iloc[va]
        rows.append({"fold": k, "variant": "raw", "n_pos_val": int(y_va.sum()),
                     **calibration_metrics(y_va, raw_oof[va])})
        for m in methods:
            t0 = time.perf_counter()
            cal = wrap_calibrated(build_pipeline(cfg.model, cfg.strategy, profile=profile, random_state=seed),
                                  m, random_state=seed)
            cal.fit(X.iloc[tr], y.iloc[tr])
            p = cal.predict_proba(X.iloc[va])[:, 1]
            oof[m][va] = p
            rows.append({"fold": k, "variant": m, "n_pos_val": int(y_va.sum()),
                         **calibration_metrics(y_va, p)})
            log(f"    calibration {m} fold {k + 1}/{len(folds)} ({time.perf_counter() - t0:.1f}s)")
    return pd.DataFrame(rows), oof


def summarize_calibration(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std over folds of Brier score and log loss for each variant."""
    g = fold_df.groupby("variant")[["brier", "log_loss", "mean_predicted", "observed_rate"]]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")[["brier_std", "log_loss_std"]])
    out["n_folds"] = fold_df.groupby("variant")["fold"].nunique()
    return out.reset_index()
