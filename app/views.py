"""Streamlit views, one function per section. Computation lives in the ``fraudlens`` package."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from fraudlens import config, plots
from fraudlens.appdata import (
    SOURCE_TEST,
    SOURCE_UPLOAD,
    SOURCE_VALIDATION,
    ArtifactSet,
    Upload,
    labelled_scores_from_upload,
)
from fraudlens.calibration import calibration_curve_data
from fraudlens.costs import CostParameterError, CostParams, best_threshold_by_cost, reference_scenarios, simulate_costs
from fraudlens.data import profile_frame
from fraudlens.errors import (
    OUTCOMES,
    build_error_frame,
    error_rates_by_bin,
    filter_errors,
    outcome_counts,
    worst_errors,
)
from fraudlens.evaluation import threshold_metrics
from fraudlens.scoring import (
    assemble_output,
    export_metadata,
    export_metadata_bytes,
    to_csv_bytes,
    validated_scores,
)
from fraudlens.synthetic import make_synthetic_transactions
from fraudlens.thresholds import ThresholdSelectionError, select_threshold, threshold_table

SECTIONS = [
    "Dashboard",
    "Data Explorer",
    "Model Comparison",
    "Fraud Risk Scoring",
    "Threshold Analysis",
    "Error Analysis",
    "Probability Calibration",
    "Cost Simulation",
    "Export",
    "About / Model Card",
]


@dataclass
class Ctx:
    aset: ArtifactSet
    upload: Upload | None
    threshold: float


# --- helpers ------------------------------------------------------------------------------
def _fmt(x, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _pm(mean, std, nd: int = 3) -> str:
    return f"{_fmt(mean, nd)} ± {_fmt(std, nd)}"


def _warn_synthetic(ctx: Ctx) -> None:
    if ctx.aset.synthetic:
        st.warning(
            "**Synthetic demo model.** It was trained on randomly generated transactions. Every number "
            "on these pages says nothing about real fraud detection."
        )


def _set_threshold(value: float) -> None:
    st.session_state["threshold"] = float(np.clip(value, 0.0, 1.0))


def _scored_upload(ctx: Ctx) -> tuple[np.ndarray | None, str | None]:
    """Scores for the current upload, cached per (file, model) so moving the threshold is instant."""
    if ctx.upload is None or ctx.aset.model is None:
        return None, None
    if not ctx.upload.validation.ok:
        return None, "invalid"
    key = (ctx.upload.name, len(ctx.upload.frame), ctx.aset.model.model_version, ctx.aset.model.variant)
    cache = st.session_state.setdefault("_scores_cache", {})
    if key not in cache:
        cache.clear()
        with st.spinner("Scoring…"):
            cache[key] = validated_scores(ctx.upload.frame, ctx.aset.model)
    return cache[key], None


def _labelled_source(ctx: Ctx, key: str, allow_upload: bool = True) -> tuple[str | None, pd.DataFrame | None]:
    """Let the user pick which labelled scores to analyse; returns (source label, frame with Class & score)."""
    options = []
    if ctx.aset.labelled_scores(SOURCE_VALIDATION) is not None:
        options.append(SOURCE_VALIDATION)
    if ctx.aset.labelled_scores(SOURCE_TEST) is not None:
        options.append(SOURCE_TEST)
    if allow_upload and ctx.upload and ctx.upload.validation.ok and ctx.upload.validation.has_target and ctx.aset.model:
        options.append(SOURCE_UPLOAD)
    if not options:
        st.info("No labelled scores available. Train a model (see the README) or upload a CSV that contains `Class`.")
        return None, None
    source = st.radio("Data", options, key=key, horizontal=True)
    if source == SOURCE_TEST:
        st.caption(
            "The test set was sealed until the model and thresholds were chosen. Use it to *read* the final "
            "result, never to pick a threshold or a model."
        )
    elif source == SOURCE_UPLOAD:
        st.caption("Rows that were part of the training data give optimistic results. Unlabelled files cannot be evaluated.")
    if source == SOURCE_UPLOAD:
        return source, labelled_scores_from_upload(ctx.upload, ctx.aset.model)
    return source, ctx.aset.labelled_scores(source)


# --- 1. Dashboard ---------------------------------------------------------------------------
def dashboard(ctx: Ctx) -> None:
    a, meta = ctx.aset, ctx.aset.metadata or {}
    st.header("Dashboard")
    _warn_synthetic(ctx)
    sel = meta.get("selected", {})
    d = meta.get("data", {})
    st.markdown(
        f"**Model:** {sel.get('label', '—')} · **Score:** "
        f"{'calibrated probability' if a.active_variant == 'calibrated' else 'raw model score'} · "
        f"**Model version:** `{meta.get('model_version', '—')}`"
    )
    c = st.columns(3)
    c[0].metric("Active threshold", f"{ctx.threshold:.3f}")
    c[1].metric("Training rows", f"{d.get('n_rows', 0):,}")
    c[2].metric("Training frauds", f"{d.get('n_fraud', 0):,}")

    st.subheader("Cross-validated performance (training part)")
    if sel:
        k = st.columns(3)
        k[0].metric("Average Precision (CV mean)", _fmt(sel.get("cv_mean")))
        k[1].metric("Std over folds", _fmt(sel.get("cv_std")))
        k[2].metric("CV folds", meta.get("protocol", {}).get("cv_folds", "—"))
        st.caption(f"Frauds in the training part: {meta.get('protocol', {}).get('split', {}).get('n_fraud_train', '—')}. "
                   "Average Precision is a ranking metric; a dummy classifier scores about the fraud rate.")

    scores, status = _scored_upload(ctx)
    st.subheader("Risk scores")
    if scores is not None:
        flagged = int((scores >= ctx.threshold).sum())
        k = st.columns(3)
        k[0].metric("Transactions analysed", f"{len(scores):,}")
        k[1].metric("Flagged at active threshold", f"{flagged:,}")
        k[2].metric("Flag rate", f"{100 * flagged / len(scores):.2f}%")
        st.pyplot(plots.score_histogram(scores, ctx.threshold, "Score distribution — uploaded file"))
    else:
        if status == "invalid":
            st.error("The uploaded file is not valid; see *Fraud Risk Scoring* for details.")
        oof = a.labelled_scores(SOURCE_VALIDATION)
        if oof is not None:
            st.caption("No file uploaded: showing out-of-fold validation scores of the training part.")
            st.pyplot(plots.score_histogram(oof["score"].to_numpy(), ctx.threshold, "Score distribution — validation"))
        else:
            st.info("Upload a CSV in the sidebar to score transactions.")

    test = a.csv("test_results.csv")
    if test is not None:
        st.subheader("Final test set (evaluated once, after selection)")
        row = test[(test["role"] == "selected") & (test["variant"] == a.active_variant)
                   & test["threshold_rule"].str.startswith("validation_")]
        if not row.empty:
            r = row.iloc[0]
            k = st.columns(5)
            k[0].metric("Average Precision", _fmt(r["average_precision"]))
            k[1].metric("ROC-AUC", _fmt(r["roc_auc"]))
            k[2].metric("Precision", _fmt(r["precision"]))
            k[3].metric("Recall", _fmt(r["recall"]))
            k[4].metric("Frauds in test set", f"{int(r['n_pos'])}")
            st.caption(f"Decision threshold fixed on validation data: {r['threshold']:.3f}. "
                       "With so few frauds, treat the third decimal with caution.")

    with st.expander("Important warnings", expanded=True):
        st.markdown(
            "- Educational project: **not validated** for production or banking decisions.\n"
            "- A flag is a model output, not proof of fraud; human review is essential.\n"
            "- A high score is a ranking, not a guaranteed probability (see *Probability Calibration*).\n"
            "- Do not upload real cardholder data."
        )


# --- 2. Data Explorer ---------------------------------------------------------------------------
def _profile_block(p: dict) -> None:
    c = st.columns(4)
    c[0].metric("Rows", f"{p['n_rows']:,}")
    c[1].metric("Columns", p["n_columns"])
    c[2].metric("Missing values", f"{p['n_missing_total']:,}")
    c[3].metric("Duplicate rows", f"{p['n_duplicate_rows']:,}")
    if "n_fraud" in p:
        c = st.columns(3)
        c[0].metric("Frauds", f"{p['n_fraud']:,}")
        c[1].metric("Legitimate", f"{p['n_legitimate']:,}")
        c[2].metric("Fraud proportion", f"{100 * p['fraud_rate']:.3f}%")
        st.bar_chart(pd.DataFrame({"count": [p["n_legitimate"], p["n_fraud"]]}, index=["Legitimate (0)", "Fraud (1)"]))
    for col in ("amount_stats", "time_stats"):
        if col in p:
            st.markdown(f"**{col.split('_')[0].capitalize()}**")
            st.dataframe(pd.DataFrame(p[col], index=["value"]).T, width="stretch")
    if p.get("missing_per_column"):
        st.markdown("**Missing values per column**")
        st.dataframe(pd.Series(p["missing_per_column"], name="missing"), width="stretch")


def data_explorer(ctx: Ctx) -> None:
    st.header("Data Explorer")
    tab_train, tab_upload = st.tabs(["Training data (last run)", "Uploaded file"])
    with tab_train:
        prof = ctx.aset.json("data_profile.json")
        if prof is None:
            st.info("No data profile found. Train a model first.")
        else:
            _warn_synthetic(ctx)
            st.caption(
                f"Source: **{prof.get('source')}** · rows in file: {prof.get('n_rows_raw', prof['n_rows']):,} · "
                f"exact duplicates removed before splitting: {prof.get('n_duplicates_removed', 0):,}"
            )
            _profile_block(prof)
            st.markdown(
                "`V1`–`V28` are anonymised, PCA-transformed variables: they carry no interpretable business "
                "meaning, so FraudLens makes no merchant, country or customer-level claims."
            )
    with tab_upload:
        if ctx.upload is None:
            st.info("Upload a CSV in the sidebar to explore it.")
        else:
            v = ctx.upload.validation
            st.caption(f"File: **{ctx.upload.name}** · {'labelled' if v.has_target else 'unlabelled (no `Class` column)'}")
            for e in v.errors:
                st.error(e)
            for w in v.warnings:
                st.warning(w)
            _profile_block(profile_frame(ctx.upload.frame))
            if "Amount" in ctx.upload.frame and v.has_target and v.ok:
                amt = ctx.upload.frame.assign(logAmount=np.log10(ctx.upload.frame["Amount"].clip(lower=0) + 1))
                st.markdown("**Amount (log10(1 + Amount)) by class**")
                st.bar_chart(amt.groupby([pd.cut(amt["logAmount"], 20).astype(str), "Class"], observed=True).size().unstack(fill_value=0))


# --- 3. Model Comparison ----------------------------------------------------------------------------
def model_comparison(ctx: Ctx) -> None:
    st.header("Model Comparison")
    _warn_synthetic(ctx)
    comp, folds = ctx.aset.csv("model_comparison.csv"), ctx.aset.csv("fold_metrics.csv")
    if comp is None:
        st.info("No comparison found. Run `python -m fraudlens train` first.")
        return
    st.subheader("Cross-validation on the training part")
    st.caption(
        "Every candidate uses the same stratified folds. Resampling (SMOTE) happens only inside training folds; "
        "validation folds keep the natural class balance. Values are mean ± sample std over folds."
    )
    show = pd.DataFrame(
        {
            "Model": comp["model"], "Strategy": comp["strategy"], "Group": comp["group"],
            "Average Precision": [_pm(m, s) for m, s in zip(comp["cv_average_precision_mean"], comp["cv_average_precision_std"], strict=False)],
            "ROC-AUC": [_pm(m, s) for m, s in zip(comp["cv_roc_auc_mean"], comp["cv_roc_auc_std"], strict=False)],
            "Precision@0.5": [_pm(m, s) for m, s in zip(comp["cv_precision_mean"], comp["cv_precision_std"], strict=False)],
            "Recall@0.5": [_pm(m, s) for m, s in zip(comp["cv_recall_mean"], comp["cv_recall_std"], strict=False)],
            "F1@0.5": [_pm(m, s) for m, s in zip(comp["cv_f1_mean"], comp["cv_f1_std"], strict=False)],
            "Brier": [_pm(m, s, 5) for m, s in zip(comp["cv_brier_mean"], comp["cv_brier_std"], strict=False)],
            "Folds": comp["n_folds"], "Frauds (all folds)": comp["n_pos_val_total"],
            "Selected": np.where(comp["selected"], "✓", ""),
        }
    ).sort_values("Average Precision", ascending=False)
    st.dataframe(show, hide_index=True, width="stretch")
    pivot = comp.pivot(index="model", columns="strategy", values="cv_average_precision_mean")
    st.markdown("**Mean CV Average Precision by model and imbalance strategy**")
    st.dataframe(pivot.map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"), width="stretch")
    st.caption("A difference smaller than the fold-to-fold std is not evidence that one strategy is better. "
               "SMOTE is not assumed superior: read the table.")
    if folds is not None:
        st.pyplot(plots.cv_metric_by_config(folds))
        with st.expander("Per-fold results (including number of frauds per fold)"):
            st.dataframe(folds[["config_id", "fold", "n_pos", "n_obs", "average_precision", "roc_auc", "precision",
                                "recall", "f1", "tn", "fp", "fn", "tp"]], hide_index=True, width="stretch")

    st.subheader("Final test set — selected model and reference baselines")
    test = ctx.aset.csv("test_results.csv")
    if test is not None:
        st.caption("Evaluated once, after the model and thresholds were fixed from cross-validation / validation data. "
                   "This is a different thing from the cross-validation table above.")
        cols = ["config_id", "role", "variant", "threshold_rule", "threshold", "n_pos", "average_precision", "roc_auc",
                "precision", "recall", "f1", "balanced_accuracy", "tp", "fp", "fn", "tn", "brier", "log_loss"]
        st.dataframe(test[cols], hide_index=True, width="stretch")
    c = st.columns(2)
    for col, name in zip(c, ("pr_curves_validation.png", "pr_curves_test.png"), strict=False):
        path = ctx.aset.paths.figures_dir / name
        if path.exists():
            col.image(str(path))


# --- 4. Fraud Risk Scoring ------------------------------------------------------------------------------
def scoring(ctx: Ctx) -> None:
    st.header("Fraud Risk Scoring")
    _warn_synthetic(ctx)
    if ctx.aset.model is None:
        st.error(ctx.aset.error or "No model loaded.")
        return
    if ctx.upload is None:
        st.info("Upload a transactions CSV in the sidebar. Required columns: `Time`, `V1`…`V28`, `Amount`. "
                "`Class` is optional (labelled files can also be analysed in *Error Analysis*).")
        sample = make_synthetic_transactions(200, seed=1)
        st.download_button("Download a synthetic example file (200 rows)", to_csv_bytes(sample),
                           "fraudlens_synthetic_example.csv", "text/csv")
        return
    v = ctx.upload.validation
    for w in v.warnings:
        st.warning(w)
    if not v.ok:
        st.error("This file cannot be scored. Nothing was analysed.")
        for e in v.errors:
            st.markdown(f"- {e}")
        return
    scores, _ = _scored_upload(ctx)
    out = assemble_output(ctx.upload.frame, scores, ctx.aset.model, ctx.threshold)
    flagged = int(out[config.OUT_FLAG].sum())
    c = st.columns(4)
    c[0].metric("Transactions", f"{len(out):,}")
    c[1].metric("Flagged", f"{flagged:,}")
    c[2].metric("Active threshold", f"{ctx.threshold:.3f}")
    c[3].metric("File type", "Labelled" if v.has_target else "Unlabelled")
    st.caption(f"Model `{ctx.aset.model.model_id}` · version `{ctx.aset.model.model_version}` · "
               f"{ctx.aset.model.score_type.replace('_', ' ')}. A flag means *score ≥ threshold*, not confirmed fraud.")
    if not v.has_target:
        st.info("No `Class` column: transactions are scored and flagged, but nobody knows which flags are right.")
    n_show = min(len(out), 500)
    st.markdown(f"**Highest-risk transactions** (top {n_show:,} of {len(out):,})")
    st.dataframe(out.sort_values(config.OUT_SCORE, ascending=False).head(n_show), width="stretch")
    st.pyplot(plots.score_histogram(scores, ctx.threshold))


# --- 5. Threshold Analysis ------------------------------------------------------------------------------
def threshold_analysis(ctx: Ctx) -> None:
    st.header("Threshold Analysis")
    st.markdown(
        "The model produces a **score**; the **threshold** turns it into a decision. Lowering it catches more fraud "
        "and raises false alarms and review workload; raising it does the opposite. 0.5 is a convention, not an optimum."
    )
    _warn_synthetic(ctx)
    source, df = _labelled_source(ctx, "src_thr")
    if df is None:
        return
    y, s = df[config.TARGET].to_numpy(), df["score"].to_numpy()
    m = threshold_metrics(y, s, ctx.threshold)
    c = st.columns(5)
    c[0].metric("Precision", _fmt(m["precision"]))
    c[1].metric("Recall", _fmt(m["recall"]))
    c[2].metric("F1", _fmt(m["f1"]))
    c[3].metric("Flagged", f"{m['n_flagged']:,}")
    c[4].metric("Frauds in data", f"{int(y.sum()):,}")
    cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=["Actual legitimate", "Actual fraud"],
                      columns=["Predicted legitimate", "Predicted fraud"])
    st.markdown(f"**Confusion matrix at threshold {ctx.threshold:.3f}** — TN {m['tn']:,} · FP {m['fp']:,} · FN {m['fn']:,} · TP {m['tp']:,}")
    st.dataframe(cm, width="stretch")

    left, right = st.columns(2)
    fine = threshold_table(y, s, np.linspace(0.005, 0.995, 100))
    left.pyplot(plots.threshold_metrics_plot(fine, ctx.threshold))
    right.pyplot(plots.pr_curves({"model": (y, s)}, "Precision-recall curve (ranking)",
                                 marker=(m["recall"], m["precision"], f"decision at {ctx.threshold:.2f}")))
    st.caption("The curve describes the ranking over *all* thresholds; the confusion matrix describes *one* threshold.")

    st.subheader("Table by threshold")
    grid = sorted({*config.THRESHOLD_GRID, round(ctx.threshold, 3)})
    st.dataframe(threshold_table(y, s, grid), hide_index=True, width="stretch")

    st.subheader("Suggest a threshold from validation data")
    if source != SOURCE_VALIDATION:
        st.info("Thresholds are selected on **validation** data only. Switch the data above to the validation set; "
                "choosing on the final test set would tune the model to it.")
        return
    strategy = st.selectbox("Strategy", ["max_f1", "target_recall", "target_precision", "max_alerts"], key="thr_strategy")
    params: dict = {}
    if strategy in ("target_recall", "target_precision"):
        params["target"] = st.slider("Target", 0.50, 0.99, 0.90, 0.01, key="thr_target")
    if strategy == "max_alerts":
        params["max_alerts"] = st.number_input("Maximum alerts in this data", 1, len(y), max(1, len(y) // 100), key="thr_alerts")
    try:
        choice = select_threshold(y, s, strategy, **params)
    except ThresholdSelectionError as exc:
        st.warning(str(exc))
        return
    vm = choice.validation_metrics
    st.success(f"Threshold **{choice.threshold:.4f}** → precision {vm['precision']:.3f}, recall {vm['recall']:.3f}, "
               f"F1 {vm['f1']:.3f}, {vm['n_flagged']:,} flagged ({vm['tp']} frauds caught, {vm['fn']} missed, {vm['fp']} false alarms).")
    st.button("Use as active threshold", on_click=_set_threshold, args=(choice.threshold,), key="thr_apply")


# --- 6. Error Analysis -------------------------------------------------------------------------------------
def error_analysis(ctx: Ctx) -> None:
    st.header("Error Analysis")
    st.caption("Needs known labels. Unlabelled files can be scored but not evaluated.")
    _warn_synthetic(ctx)
    source, df = _labelled_source(ctx, "src_err")
    if df is None:
        return
    feats = [c for c in df.columns if c not in (config.TARGET, "score", "row_id", "fold") and not c.startswith("score_")]
    frame = build_error_frame(df[feats], df[config.TARGET], df["score"], ctx.threshold)
    counts = outcome_counts(frame)
    c = st.columns(4)
    for col, name, label in zip(c, OUTCOMES, ("True positives", "False positives", "True negatives", "False negatives"), strict=False):
        col.metric(label, f"{counts[name]:,}")
    st.caption(f"At threshold {ctx.threshold:.3f}. False positive = legitimate transaction flagged; false negative = fraud missed.")

    st.subheader("Browse and filter")
    outcomes = st.multiselect("Outcomes", list(OUTCOMES), default=["FP", "FN"], key="err_out")
    ranges = {}
    filter_cols = [c for c in ("Amount", "Time") if c in frame.columns]
    cols = st.columns(max(len(filter_cols), 1))
    for col, name in zip(cols, filter_cols, strict=False):
        lo, hi = float(frame[name].min()), float(frame[name].max())
        if lo < hi:
            ranges[name] = col.slider(name, lo, hi, (lo, hi), key=f"err_rng_{name}")
    if source == SOURCE_UPLOAD:
        other = st.selectbox("Another variable to filter on", ["(none)"] + [c for c in feats if c not in ("Amount", "Time")], key="err_other")
        if other != "(none)":
            lo, hi = float(frame[other].min()), float(frame[other].max())
            if lo < hi:
                ranges[other] = st.slider(other, lo, hi, (lo, hi), key="err_other_rng")
    else:
        st.caption("Stored predictions keep only `Time` and `Amount`; the anonymised V1–V28 are not retained.")
    filtered = filter_errors(frame, outcomes, ranges)
    st.markdown(f"**{len(filtered):,}** transactions match.")
    st.dataframe(filtered.sort_values("score", ascending=False).head(500), width="stretch")

    st.subheader("Most confident mistakes")
    t1, t2 = st.tabs(["False positives (highest scores)", "False negatives (lowest scores)"])
    t1.dataframe(worst_errors(frame, "FP", 20), width="stretch")
    t2.dataframe(worst_errors(frame, "FN", 20), width="stretch")

    st.subheader("Error rates by variable")
    if filter_cols:
        var = st.selectbox("Variable", filter_cols, key="err_bin_var")
        rates = error_rates_by_bin(frame, var, 5)
        st.dataframe(rates, hide_index=True, width="stretch")
        st.bar_chart(rates.set_index("bin")[["recall", "false_alarm_rate"]])
        st.caption("Bins hold equal numbers of transactions. Bins with few frauds give very noisy recall. "
                   "Differences here describe this dataset, not causes.")


# --- 7. Probability Calibration ----------------------------------------------------------------------------
def calibration(ctx: Ctx) -> None:
    st.header("Probability Calibration")
    _warn_synthetic(ctx)
    st.markdown(
        "A good **ranking** (Average Precision) does not make a score a **probability**. SMOTE and class weights shift "
        "scores away from real fraud frequencies, so a score of 0.8 is not an 80 % fraud rate unless calibration says so."
    )
    meta = ctx.aset.metadata or {}
    cal = meta.get("calibration", {})
    st.info(f"Decision recorded at training time: {cal.get('decision', 'n/a')}. Active score: **{ctx.aset.active_variant}**.")
    oof = ctx.aset.csv("oof_selected.csv", "predictions")
    if oof is not None:
        score_cols = [c for c in oof.columns if c.startswith("score_")]
        curves = {c.replace("score_", "").replace("_", " "): calibration_curve_data(oof["Class"], oof[c]) for c in score_cols}
        st.pyplot(plots.calibration_plot(curves, "Reliability curve — out-of-fold validation"))
        st.caption("Bins hold about the same number of frauds (the long tail of near-zero scores forms the last bin). "
                   "Points on the dotted diagonal are well calibrated. Calibrated scores come from nested cross-validation.")
    cs = ctx.aset.csv("calibration_summary.csv")
    if cs is not None:
        st.subheader("Brier score and log loss (nested CV, lower is better)")
        st.dataframe(cs, hide_index=True, width="stretch")
    if st.checkbox("Also show the final test set (read-only)", key="cal_test"):
        tc = ctx.aset.csv("test_calibration_summary.csv")
        if tc is not None:
            st.dataframe(tc, hide_index=True, width="stretch")
        else:
            st.caption("No calibrated variant was trained, so there is nothing to compare on the test set.")


# --- 8. Cost Simulation ------------------------------------------------------------------------------------
def cost_simulation(ctx: Ctx) -> None:
    st.header("Cost Simulation")
    st.warning("Costs are **hypothetical values you enter**, in one arbitrary currency unit for the analysed batch. "
               "This does not estimate any real bank's losses.")
    _warn_synthetic(ctx)
    source, df = _labelled_source(ctx, "src_cost")
    if df is None:
        return
    c = st.columns(3)
    mode = c[0].radio("Cost of a missed fraud", ["fixed", "amount"], horizontal=True, key="cost_mode",
                      help="'amount': each missed fraud costs its own Amount × the factor below.")
    cost_fn = c[0].number_input("Missed fraud (fixed cost, or × Amount)", min_value=0.0, value=500.0 if mode == "fixed" else 1.0, key="cost_fn")
    cost_fp = c[1].number_input("False alarm (customer friction)", min_value=0.0, value=20.0, key="cost_fp")
    review = c[1].number_input("Manual review of one flagged transaction", min_value=0.0, value=5.0, key="cost_review")
    cap_on = c[2].checkbox("Limited review capacity", key="cost_cap_on")
    capacity = c[2].number_input("Reviews possible in this batch", 1, max(len(df), 1), max(1, len(df) // 50), key="cost_cap") if cap_on else None
    try:
        params = CostParams(cost_fn, cost_fp, review, int(capacity) if capacity else None, mode)
        y, s = df[config.TARGET].to_numpy(), df["score"].to_numpy()
        amounts = df["Amount"].to_numpy() if "Amount" in df else None
        table = simulate_costs(y, s, np.linspace(0.01, 0.99, 99), params, amounts)
        active = simulate_costs(y, s, [ctx.threshold], params, amounts).iloc[0]
        refs = reference_scenarios(y, params, amounts)
    except CostParameterError as exc:
        st.error(str(exc))
        return
    best = best_threshold_by_cost(table)
    k = st.columns(4)
    k[0].metric("Estimated cost at active threshold", f"{active['total_cost']:,.0f}")
    k[1].metric("Frauds detected / missed", f"{int(active['frauds_detected'])} / {int(active['frauds_missed'])}")
    k[2].metric("False alarms", f"{int(active['false_alarms']):,}")
    k[3].metric("Transactions to review", f"{int(active['n_reviewed']):,}")
    st.success(f"Lowest simulated cost: **{best['total_cost']:,.0f}** at threshold **{best['threshold']:.2f}** "
               f"({int(best['n_reviewed']):,} reviewed, {int(best['frauds_missed'])} frauds missed).")
    if source == SOURCE_VALIDATION:
        st.button("Use this threshold", on_click=_set_threshold, args=(float(best["threshold"]),), key="cost_apply")
    else:
        st.caption("A cost-optimal threshold can only be adopted when computed on validation data.")
    st.pyplot(plots.cost_plot(table))
    st.markdown("**Reference scenarios (no model)**")
    st.dataframe(refs[["scenario", "n_reviewed", "frauds_detected", "frauds_missed", "false_alarms", "total_cost"]], hide_index=True, width="stretch")
    with st.expander("Cost by threshold"):
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Total = missed × cost of a miss + false alarms × cost of a false alarm + reviewed × review cost. "
               "With limited capacity only the highest-scored flagged transactions are reviewed; the rest count as missed.")


# --- 9. Export -----------------------------------------------------------------------------------------------
def export(ctx: Ctx) -> None:
    st.header("Export")
    _warn_synthetic(ctx)
    if ctx.aset.model is None:
        st.error(ctx.aset.error or "No model loaded.")
        return
    if ctx.upload is None or not ctx.upload.validation.ok:
        st.info("Upload and score a valid CSV first (sidebar). The export keeps your original columns untouched.")
        return
    scores, _ = _scored_upload(ctx)
    out = assemble_output(ctx.upload.frame, scores, ctx.aset.model, ctx.threshold)
    only_flagged = st.checkbox("Export flagged transactions only", value=True, key="exp_flagged")
    data = out[out[config.OUT_FLAG]] if only_flagged else out
    meta = export_metadata(out, ctx.aset.model, ctx.threshold)
    st.markdown(f"**{len(data):,}** rows · threshold **{ctx.threshold:.3f}** · model `{meta['model_id']}` · version `{meta['model_version']}`")
    st.caption("Original columns are unchanged; these are appended: " + ", ".join(f"`{c}`" for c in config.OUTPUT_COLUMNS))
    st.dataframe(data.head(10), width="stretch")
    c = st.columns(2)
    c[0].download_button("Download CSV", to_csv_bytes(data), "fraudlens_scored.csv", "text/csv")
    c[1].download_button("Download export metadata (JSON)", export_metadata_bytes(meta), "fraudlens_scored.meta.json", "application/json")
    st.caption(meta["notice"])


# --- 10. About / Model Card ----------------------------------------------------------------------------------
def about(ctx: Ctx) -> None:
    st.header("About / Model Card")
    _warn_synthetic(ctx)
    card = config.PROJECT_ROOT / "docs" / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8") if card.exists() else "Model card not found (docs/MODEL_CARD.md).")
    meta = ctx.aset.metadata
    if meta:
        st.subheader("This run")
        rows = {
            "Model": meta["selected"].get("label"), "Model version": meta.get("model_version"),
            "Trained (UTC)": meta.get("trained_at_utc"), "Score used": meta.get("active_variant"),
            "Training data source": meta["data"].get("source"), "Data file SHA-256": meta["data"].get("sha256"),
            "Seed": meta["protocol"]["seed"], "Compute profile": meta["protocol"]["profile"],
            "CV folds": meta["protocol"]["cv_folds"],
            "Train / test split": f"{meta['protocol']['split']['n_train']:,} / {meta['protocol']['split']['n_test']:,}",
        }
        st.table(pd.Series({k: str(v) for k, v in rows.items()}, name="value"))
        st.markdown("**Libraries**")
        st.json(meta.get("library_versions", {}))
        st.markdown("**Model files (SHA-256)**")
        st.json({k: v["sha256"] for k, v in meta.get("files", {}).items()})
