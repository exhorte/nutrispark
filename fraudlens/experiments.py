"""Cross-validated comparison of (model, imbalance strategy) pairs on shared folds.

All candidates see exactly the same folds, so differences between rows of the comparison table
come from the model/strategy and not from a different partitioning. Out-of-fold (OOF) scores are
kept: they are the *validation* scores used later to pick thresholds and judge calibration, so
neither ever touches the final test set.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import config
from .data import DataValidationError
from .evaluation import COUNT_COLUMNS, METRIC_COLUMNS, evaluate_scores
from .pipelines import ExperimentConfig, build_pipeline

Folds = list[tuple[np.ndarray, np.ndarray]]


def make_folds(y: pd.Series, n_splits: int = config.CV_FOLDS, seed: int = config.RANDOM_STATE) -> Folds:
    """Stratified, shuffled, seeded folds (positional indices) shared by every experiment."""
    y_arr = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tr, va) for tr, va in skf.split(np.zeros(len(y_arr)), y_arr)]
    thin = [k for k, (_, va) in enumerate(folds) if y_arr[va].sum() < config.MIN_POSITIVES_PER_FOLD]
    if thin:
        raise DataValidationError(
            [f"Validation fold(s) {thin} hold fewer than {config.MIN_POSITIVES_PER_FOLD} frauds; "
             f"use fewer folds or more data."]
        )
    return folds


@dataclass
class CVResult:
    config: ExperimentConfig
    fold_metrics: pd.DataFrame
    oof_scores: np.ndarray
    seconds: float


def run_cv(
    cfg: ExperimentConfig,
    X: pd.DataFrame,
    y: pd.Series,
    folds: Folds,
    *,
    profile: config.Profile | str = "full",
    seed: int = config.RANDOM_STATE,
    log=None,
) -> CVResult:
    """Fit ``cfg`` on each training fold and score its validation fold (never resampled)."""
    log = log or (lambda *_: None)
    oof = np.full(len(y), np.nan)
    rows = []
    t_all = time.perf_counter()
    for k, (tr, va) in enumerate(folds):
        pipe = build_pipeline(cfg.model, cfg.strategy, profile=profile, random_state=seed)
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], y.iloc[tr])
        fit_s = time.perf_counter() - t0
        scores = pipe.predict_proba(X.iloc[va])[:, 1]
        oof[va] = scores
        m = evaluate_scores(y.iloc[va], scores, config.DEFAULT_THRESHOLD)
        rows.append(
            {
                "config_id": cfg.id, "model": cfg.model, "strategy": cfg.strategy, "group": cfg.group,
                "fold": k, "n_train": len(tr), "n_pos_train": int(y.iloc[tr].sum()),
                "fit_seconds": round(fit_s, 3), **m,
            }
        )
        log(f"  {cfg.id} fold {k + 1}/{len(folds)}: AP={m['average_precision']:.4f} ({fit_s:.1f}s)")
    return CVResult(cfg, pd.DataFrame(rows), oof, time.perf_counter() - t_all)


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration: mean and sample std (ddof=1) over folds, plus summed counts.

    Count columns (``tn, fp, fn, tp``) are *summed* over folds, i.e. the confusion matrix of the
    pooled out-of-fold predictions at the default 0.5 threshold.
    """
    rows = []
    for cid, g in fold_metrics.groupby("config_id", sort=False):
        first = g.iloc[0]
        row = {"config_id": cid, "model": first["model"], "strategy": first["strategy"],
               "group": first["group"], "n_folds": len(g),
               "n_obs_val_total": int(g["n_obs"].sum()), "n_pos_val_total": int(g["n_pos"].sum()),
               "n_pos_val_min": int(g["n_pos"].min()), "n_pos_val_max": int(g["n_pos"].max()),
               "fit_seconds_total": round(float(g["fit_seconds"].sum()), 2)}
        for m in METRIC_COLUMNS:
            row[f"cv_{m}_mean"] = float(g[m].mean())
            row[f"cv_{m}_std"] = float(g[m].std(ddof=1)) if len(g) > 1 else float("nan")
        for c in COUNT_COLUMNS:
            row[f"cv_{c}_sum"] = int(g[c].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def select_best(
    summary: pd.DataFrame,
    metric: str = config.PRIMARY_METRIC,
    *,
    exclude_models: tuple[str, ...] = ("dummy",),
    allowed_groups: tuple[str, ...] = ("baseline", "strategy"),
) -> dict:
    """Pick the candidate with the best mean CV ``metric``; report how close the runner-up is.

    The decision uses cross-validation on the training partition only. ``combined``
    (SMOTE + weights) experiments are compared in the table but are not selection candidates
    unless explicitly allowed.
    """
    col = f"cv_{metric}_mean"
    pool = summary[~summary["model"].isin(exclude_models) & summary["group"].isin(allowed_groups)]
    pool = pool.sort_values(col, ascending=False)
    if pool.empty:
        raise ValueError("No eligible candidate to select from.")
    best = pool.iloc[0]
    out = {
        "config_id": best["config_id"], "metric": metric, "cv_mean": float(best[col]),
        "cv_std": float(best[f"cv_{metric}_std"]), "criterion": f"highest mean CV {metric}",
        "eligible": pool["config_id"].tolist(),
    }
    if len(pool) > 1:
        second = pool.iloc[1]
        gap = float(best[col] - second[col])
        out.update(
            runner_up=second["config_id"], runner_up_cv_mean=float(second[col]), gap_to_runner_up=gap,
            within_one_std=bool(gap <= float(best[f"cv_{metric}_std"])),
        )
    return out
