"""End-to-end experiment protocol. See docs/METHODOLOGY.md for the rationale.

Order of operations (the order is part of the protocol):

 1. load + validate data, drop exact duplicates, profile it;
 2. stratified train/test split; the test part is not looked at again until step 8;
 3. stratified K-fold on the training part, shared by every candidate;
 4. cross-validate every (model, strategy); keep out-of-fold (OOF) scores;
 5. select the best candidate by mean CV Average Precision and **write selection.json**;
 6. thresholds, calibration, stability and a temporal stress test, all from validation/OOF data;
 7. refit the selected model (and the three reference baselines) on the full training part;
 8. evaluate once on the test part, with the thresholds already fixed in step 6.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, plots
from .calibration import (
    calibration_curve_data,
    calibration_metrics,
    evaluate_calibration_cv,
    isotonic_allowed,
    summarize_calibration,
    wrap_calibrated,
)
from .data import LoadedData, load_training_frame, profile_frame, split_train_test
from .errors import build_error_frame, error_rates_by_bin
from .evaluation import evaluate_scores
from .experiments import make_folds, run_cv, select_best, summarize
from .persistence import (
    CALIBRATED_FILE,
    RAW_FILE,
    library_versions,
    save_model,
    utc_now,
    write_metadata,
)
from .pipelines import (
    baseline_ids,
    build_pipeline,
    default_experiments,
)
from .stability import fold_dispersion, temporal_holdout
from .synthetic import make_synthetic_transactions
from .thresholds import ThresholdSelectionError, select_threshold, threshold_table

SYNTHETIC_NOTICE = (
    "SYNTHETIC DEMO DATA: these results come from randomly generated transactions and say nothing "
    "about real fraud detection."
)


@dataclass
class RunOptions:
    data_path: Path | None = None
    synthetic: bool = False
    synthetic_rows: int = 6000
    profile: str = "full"
    models: tuple[str, ...] = ("dummy", "logreg", "rf", "xgb")
    include_combined: bool = False
    calibration_methods: tuple[str, ...] = ("sigmoid",)
    skip_calibration: bool = False
    seed: int = config.RANDOM_STATE
    paths: config.ArtifactPaths = field(default_factory=config.ArtifactPaths)


def _log_default(msg: str) -> None:
    print(msg, file=sys.stdout, flush=True)


def _to_csv(df: pd.DataFrame, path: Path, float_format: str = "%.6g") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)


def _write_json(obj, path: Path) -> None:
    from .persistence import _json_default

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _fingerprint(index: pd.Index) -> str:
    return hashlib.sha256(np.sort(np.asarray(index, dtype="int64")).tobytes()).hexdigest()[:16]


def _portable_path(path: Path) -> str:
    """Where the data came from, without the machine's folder layout (metadata files get committed)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _load(opts: RunOptions) -> LoadedData:
    if opts.synthetic:
        frame = make_synthetic_transactions(opts.synthetic_rows, seed=opts.seed)
        return load_training_frame(frame, origin="synthetic")
    path = opts.data_path or config.DEFAULT_DATA_PATH
    return load_training_frame(path, origin="file")


def _threshold_block(y_val, scores_val) -> dict:
    """Candidate operating points chosen on validation scores only."""
    block: dict = {"reference_0.5": {"threshold": config.DEFAULT_THRESHOLD, "strategy": "reference",
                                     "note": "conventional default, not assumed optimal"}}
    block["max_f1"] = select_threshold(y_val, scores_val, "max_f1").to_dict()
    for target in (0.80, 0.90):
        try:
            block[f"target_recall_{int(target * 100)}"] = select_threshold(
                y_val, scores_val, "target_recall", target=target
            ).to_dict()
        except ThresholdSelectionError as exc:
            block[f"target_recall_{int(target * 100)}"] = {"unavailable": str(exc)}
    block["recommended"] = "max_f1"
    return block


def run_protocol(opts: RunOptions, log=_log_default) -> dict:
    """Run the full protocol and write models, reports and figures. Returns a summary dict."""
    t_start = time.perf_counter()
    profile = config.PROFILES[opts.profile]
    paths = opts.paths.ensure()
    seed = opts.seed
    data_source = "synthetic" if opts.synthetic else "file"
    if opts.synthetic:
        log(f"!! {SYNTHETIC_NOTICE}")

    # 1. data -------------------------------------------------------------------------
    log("[1/8] Loading and validating data")
    loaded = _load(opts)
    frame = loaded.frame
    data_profile = profile_frame(frame)
    data_profile.update(
        n_rows_raw=loaded.n_rows_raw, n_duplicates_removed=loaded.n_duplicates_removed,
        source=data_source, sha256=loaded.sha256,
    )
    _write_json(data_profile, paths.reports_dir / "data_profile.json")
    log(f"      {len(frame):,} rows after de-duplication ({loaded.n_duplicates_removed:,} removed), "
        f"{data_profile['n_fraud']:,} frauds ({100 * data_profile['fraud_rate']:.3f}%)")

    # 2. split ------------------------------------------------------------------------
    log("[2/8] Stratified train/test split (test set sealed until step 8)")
    split = split_train_test(frame, random_state=seed)
    X_tr, y_tr = split.X_train, split.y_train
    log(f"      train {len(y_tr):,} ({int(y_tr.sum())} frauds) | test {len(split.y_test):,} ({int(split.y_test.sum())} frauds)")

    # 3-4. shared folds + cross-validation -------------------------------------------
    folds = make_folds(y_tr, profile.cv_folds, seed)
    grid = default_experiments(models=opts.models, include_combined=opts.include_combined)
    log(f"[3/8] Cross-validation: {len(grid)} configurations x {len(folds)} shared folds (profile '{profile.name}')")
    results = {}
    for i, cfg in enumerate(grid, 1):
        log(f"  ({i}/{len(grid)}) {cfg.label}")
        results[cfg.id] = run_cv(cfg, X_tr, y_tr, folds, profile=profile, seed=seed, log=log)
    fold_metrics = pd.concat([r.fold_metrics for r in results.values()], ignore_index=True)
    summary = summarize(fold_metrics)

    # 5. selection (written before the test set is touched) ---------------------------
    selection = select_best(summary)
    selection.update(selected_at_utc=utc_now(), made_before_test_evaluation=True)
    summary["selected"] = summary["config_id"] == selection["config_id"]
    _to_csv(fold_metrics, paths.reports_dir / "fold_metrics.csv")
    _to_csv(summary, paths.reports_dir / "model_comparison.csv")
    _write_json(selection, paths.reports_dir / "selection.json")
    sel_cfg = next(c for c in grid if c.id == selection["config_id"])
    log(f"[4/8] Selected by CV (not by test): {sel_cfg.label} — mean CV AP {selection['cv_mean']:.4f}")
    oof_raw = results[sel_cfg.id].oof_scores

    # 6a. calibration (nested CV on the training part) --------------------------------
    cal_summary = None
    cal_oof: dict[str, np.ndarray] = {}
    active_variant, cal_method, cal_decision = "raw", None, "calibration skipped"
    if not opts.skip_calibration:
        methods = list(opts.calibration_methods)
        ok_iso, why_iso = isotonic_allowed(y_tr)
        if "isotonic" in methods and not ok_iso:
            methods.remove("isotonic")
            log(f"      isotonic skipped: {why_iso}")
        log(f"[5/8] Calibration study of {sel_cfg.id} (nested CV): {methods}")
        cal_folds_df, cal_oof = evaluate_calibration_cv(
            sel_cfg, X_tr, y_tr, folds, oof_raw, tuple(methods), profile=profile, seed=seed, log=log
        )
        cal_summary = summarize_calibration(cal_folds_df)
        _to_csv(cal_folds_df, paths.reports_dir / "calibration_fold_metrics.csv")
        _to_csv(cal_summary, paths.reports_dir / "calibration_summary.csv")
        raw_row = cal_summary[cal_summary["variant"] == "raw"].iloc[0]
        cal_rows = cal_summary[cal_summary["variant"] != "raw"].sort_values("brier_mean")
        if not cal_rows.empty:
            best = cal_rows.iloc[0]
            better = best["brier_mean"] < raw_row["brier_mean"] and best["log_loss_mean"] < raw_row["log_loss_mean"]
            cal_method = str(best["variant"])
            if better:
                active_variant = "calibrated"
                cal_decision = (f"{cal_method} calibration lowers both Brier ({raw_row['brier_mean']:.5f} -> "
                                f"{best['brier_mean']:.5f}) and log loss ({raw_row['log_loss_mean']:.5f} -> "
                                f"{best['log_loss_mean']:.5f}) in nested CV on the training part")
            else:
                cal_decision = (f"best calibrator ({cal_method}) does not improve both Brier and log loss over the "
                                f"raw scores in nested CV; raw scores kept")
        log(f"      decision: {cal_decision}")
    else:
        log("[5/8] Calibration skipped")

    # 6b. thresholds from validation (OOF) scores of the active variant ---------------
    log("[6/8] Threshold analysis on out-of-fold validation scores")
    val_scores = {"raw": oof_raw}
    if cal_method:
        val_scores["calibrated"] = cal_oof[cal_method]
    thresholds = {v: _threshold_block(y_tr, s) for v, s in val_scores.items()}
    _write_json(thresholds, paths.reports_dir / "threshold_recommendations.json")
    for v, s in val_scores.items():
        tab = threshold_table(y_tr, s)
        _to_csv(tab, paths.reports_dir / f"threshold_analysis_validation_{v}.csv")
    active_scores = val_scores[active_variant]
    rec = thresholds[active_variant][thresholds[active_variant]["recommended"]]["threshold"]

    # 6c. stability ------------------------------------------------------------------
    log("[7/8] Stability: fold dispersion, error rates by amount, temporal stress test")
    disp = fold_dispersion(fold_metrics)
    _to_csv(disp, paths.reports_dir / "stability_fold_dispersion.csv")
    err_frame = build_error_frame(X_tr[["Time", "Amount"]], y_tr, active_scores, rec)
    _to_csv(error_rates_by_bin(err_frame, "Amount", 5), paths.reports_dir / "error_rates_by_amount_validation.csv")
    temporal = temporal_holdout(sel_cfg, X_tr, y_tr, profile=profile, seed=seed)
    _write_json(temporal, paths.reports_dir / "temporal_holdout.json")

    # OOF predictions for the app (local only, git-ignored)
    oof_df = pd.DataFrame({"row_id": X_tr.index, "Class": y_tr.to_numpy(), "score_raw": oof_raw,
                           "Time": X_tr["Time"].to_numpy(), "Amount": X_tr["Amount"].to_numpy()})
    for m, arr in cal_oof.items():
        oof_df[f"score_calibrated_{m}"] = arr
    fold_of = np.empty(len(y_tr), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k
    oof_df["fold"] = fold_of
    _to_csv(oof_df, paths.predictions_dir / "oof_selected.csv", "%.12g")

    # 7-8. final fits and one-shot test evaluation -----------------------------------
    log("[8/8] Final fits on the full training part, then one-shot test evaluation")
    needed = [sel_cfg.id] + [b for b in baseline_ids() if b in results and b != sel_cfg.id]
    fitted = {}
    for cid in needed:
        cfg = next(c for c in grid if c.id == cid)
        pipe = build_pipeline(cfg.model, cfg.strategy, profile=profile, random_state=seed)
        fitted[cid] = pipe.fit(X_tr, y_tr)
    final_raw = fitted[sel_cfg.id]
    final_cal = None
    if cal_method:
        final_cal = wrap_calibrated(
            build_pipeline(sel_cfg.model, sel_cfg.strategy, profile=profile, random_state=seed),
            cal_method, random_state=seed,
        ).fit(X_tr, y_tr)

    X_te, y_te = split.X_test, split.y_test
    test_rows = []
    test_scores: dict[str, np.ndarray] = {}
    for cid in needed:
        s = fitted[cid].predict_proba(X_te)[:, 1]
        test_scores[cid] = s
        role = "selected" if cid == sel_cfg.id else "baseline"
        test_rows.append({"config_id": cid, "role": role, "variant": "raw",
                          "threshold_rule": "fixed_0.5", **evaluate_scores(y_te, s, config.DEFAULT_THRESHOLD)})
    s_raw = test_scores[sel_cfg.id]
    s_cal = final_cal.predict_proba(X_te)[:, 1] if final_cal is not None else None
    if s_cal is not None:
        test_rows.append({"config_id": sel_cfg.id, "role": "selected", "variant": "calibrated",
                          "threshold_rule": "fixed_0.5", **evaluate_scores(y_te, s_cal, config.DEFAULT_THRESHOLD)})
    for v, s in (("raw", s_raw), ("calibrated", s_cal)):
        if s is None:
            continue
        rule = thresholds[v]["recommended"]
        thr = thresholds[v][rule]["threshold"]
        test_rows.append({"config_id": sel_cfg.id, "role": "selected", "variant": v,
                          "threshold_rule": f"validation_{rule}", **evaluate_scores(y_te, s, thr)})
    test_df = pd.DataFrame(test_rows)
    _to_csv(test_df, paths.reports_dir / "test_results.csv")
    active_test = s_cal if active_variant == "calibrated" else s_raw
    _to_csv(threshold_table(y_te, active_test), paths.reports_dir / "test_threshold_table.csv")
    if s_cal is not None:
        test_cal = pd.DataFrame(
            [{"variant": "raw", **calibration_metrics(y_te, s_raw)},
             {"variant": f"calibrated_{cal_method}", **calibration_metrics(y_te, s_cal)}]
        )
        _to_csv(test_cal, paths.reports_dir / "test_calibration_summary.csv")

    test_pred = pd.DataFrame({"row_id": X_te.index, "Class": y_te.to_numpy(), "score_raw": s_raw,
                              "Time": X_te["Time"].to_numpy(), "Amount": X_te["Amount"].to_numpy()})
    if s_cal is not None:
        test_pred[f"score_calibrated_{cal_method}"] = s_cal
    _to_csv(test_pred, paths.predictions_dir / "test_selected.csv", "%.12g")

    # figures ------------------------------------------------------------------------
    figs = paths.figures_dir
    pr_oof = {sel_cfg.label: (y_tr.to_numpy(), oof_raw)}
    for b in baseline_ids():  # the dummy is the "no skill" line already drawn by the plot
        if b in results and b != sel_cfg.id and not b.startswith("dummy"):
            pr_oof[next(c.label for c in grid if c.id == b)] = (y_tr.to_numpy(), results[b].oof_scores)
    plots.save_fig(plots.pr_curves(pr_oof, "Precision-recall (out-of-fold validation)"), figs / "pr_curves_validation.png")
    pr_test = {f"{sel_cfg.label}": (y_te.to_numpy(), s_raw)}
    for b in baseline_ids():
        if b in test_scores and b != sel_cfg.id and not b.startswith("dummy"):
            pr_test[next(c.label for c in grid if c.id == b)] = (y_te.to_numpy(), test_scores[b])
    plots.save_fig(plots.pr_curves(pr_test, "Precision-recall (final test set)"), figs / "pr_curves_test.png")
    plots.save_fig(plots.cv_metric_by_config(fold_metrics), figs / "cv_average_precision.png")
    plots.save_fig(plots.threshold_metrics_plot(threshold_table(y_tr, active_scores, np.linspace(0.01, 0.99, 99)), rec),
                   figs / "threshold_validation.png")
    cal_curves = {"raw": calibration_curve_data(y_tr, oof_raw)}
    for m, arr in cal_oof.items():
        cal_curves[f"{m} (nested CV)"] = calibration_curve_data(y_tr, arr)
    plots.save_fig(plots.calibration_plot(cal_curves, "Reliability curve (out-of-fold validation)"), figs / "calibration_validation.png")

    # model files + metadata ----------------------------------------------------------
    files = {"raw": {"name": RAW_FILE, "sha256": save_model(final_raw, paths.model_dir / RAW_FILE)}}
    if final_cal is not None:
        files["calibrated"] = {"name": CALIBRATED_FILE,
                               "sha256": save_model(final_cal, paths.model_dir / CALIBRATED_FILE)}
    version = f"{utc_now()[:10]}-{files[active_variant]['sha256'][:10]}"
    elapsed = time.perf_counter() - t_start
    metadata = {
        "project": "FraudLens",
        "model_version": version,
        "trained_at_utc": utc_now(),
        "elapsed_seconds": round(elapsed, 1),
        "selected": {**selection, "label": sel_cfg.label, "model": sel_cfg.model, "strategy": sel_cfg.strategy},
        "active_variant": active_variant,
        "calibration": {"method": cal_method, "decision": cal_decision},
        "files": files,
        "thresholds": thresholds,
        "features": config.FEATURES,
        "protocol": {
            "seed": seed, "test_size": config.TEST_SIZE, "cv_folds": len(folds), "profile": profile.name,
            "drop_duplicates": config.DROP_DUPLICATES, "primary_metric": config.PRIMARY_METRIC,
            "include_combined": opts.include_combined, "models": list(opts.models),
            "split": {**split.summary(), "train_fingerprint": _fingerprint(X_tr.index),
                      "test_fingerprint": _fingerprint(X_te.index)},
        },
        "data": {
            "source": data_source,
            "path": None if opts.synthetic else _portable_path(loaded.path),
            "sha256": loaded.sha256,
            "n_rows_raw": loaded.n_rows_raw,
            "n_duplicates_removed": loaded.n_duplicates_removed,
            "n_rows": int(len(frame)),
            "n_fraud": int(data_profile["n_fraud"]),
        },
        "library_versions": library_versions(),
        "notice": SYNTHETIC_NOTICE if opts.synthetic else
        "Educational project; not validated for production fraud decisions.",
    }
    write_metadata(metadata, paths.model_dir)
    _write_json(metadata, paths.reports_dir / "experiment_metadata.json")
    log(f"Done in {elapsed / 60:.1f} min. Model: {paths.model_dir}  Reports: {paths.reports_dir}")
    return {"metadata": metadata, "summary": summary, "test": test_df, "selection": selection}
