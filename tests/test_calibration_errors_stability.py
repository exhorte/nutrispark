import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV

from fraudlens.calibration import (
    calibration_curve_data,
    calibration_metrics,
    evaluate_calibration_cv,
    isotonic_allowed,
    summarize_calibration,
    wrap_calibrated,
)
from fraudlens.errors import (
    build_error_frame,
    error_rates_by_bin,
    filter_errors,
    label_outcomes,
    outcome_counts,
    worst_errors,
)
from fraudlens.experiments import make_folds, run_cv
from fraudlens.pipelines import ExperimentConfig, build_pipeline
from fraudlens.stability import fold_dispersion, temporal_holdout


# --- calibration -------------------------------------------------------------------------
def test_reliability_bins_conserve_rows_and_frauds():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.01).astype(int)
    p = np.clip(rng.beta(0.3, 30, 20_000) + y * 0.4, 0, 1)
    for strategy in ("equal_frauds", "quantile", "uniform"):
        c = calibration_curve_data(y, p, strategy=strategy)
        assert c["n"].sum() == len(y)
        assert round((c["fraction_positive"] * c["n"]).sum()) == y.sum()
    with pytest.raises(ValueError):
        calibration_curve_data(y, p, strategy="magic")


def test_reliability_with_constant_scores_is_one_bin():
    c = calibration_curve_data([0, 1, 0, 0], [0.2, 0.2, 0.2, 0.2], strategy="quantile")
    assert len(c) == 1 and c["fraction_positive"].iloc[0] == 0.25


def test_calibration_metrics_fields():
    m = calibration_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.7])
    assert set(m) == {"brier", "log_loss", "mean_predicted", "observed_rate"}
    assert m["brier"] == pytest.approx(np.mean((np.array([0.1, 0.9, 0.2, 0.7]) - np.array([0, 1, 0, 1])) ** 2))


def test_isotonic_requires_enough_frauds():
    ok, why = isotonic_allowed(np.r_[np.ones(400), np.zeros(5000)], inner_folds=3)
    assert ok and "frauds per calibration fold" in why
    ok, why = isotonic_allowed(np.r_[np.ones(60), np.zeros(5000)], inner_folds=3)
    assert not ok and "sigmoid only" in why


def test_wrap_calibrated_returns_a_fresh_cross_fitted_calibrator(split):
    base = build_pipeline("logreg", "none", profile="smoke")
    cal = wrap_calibrated(base, "sigmoid")
    assert isinstance(cal, CalibratedClassifierCV) and cal.ensemble is False
    assert cal.estimator is not base  # cloned: the caller's estimator is untouched
    cal.fit(split.X_train, split.y_train)
    p = cal.predict_proba(split.X_test)[:, 1]
    assert ((p >= 0) & (p <= 1)).all() and len(p) == len(split.y_test)
    with pytest.raises(ValueError):
        wrap_calibrated(base, "platt")


def test_calibration_repairs_the_probability_shift_caused_by_smote(split):
    """SMOTE rebalances to 1:1, inflating scores. Nested-CV calibration must reduce the Brier score."""
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, 5)
    cfg = ExperimentConfig("logreg", "smote", "strategy")
    raw = run_cv(cfg, X, y, folds, profile="smoke", seed=5).oof_scores
    fold_df, oof = evaluate_calibration_cv(cfg, X, y, folds, raw, ("sigmoid",), profile="smoke", seed=5)
    summary = summarize_calibration(fold_df).set_index("variant")
    assert summary.loc["sigmoid", "brier_mean"] < summary.loc["raw", "brier_mean"]
    assert summary.loc["sigmoid", "log_loss_mean"] < summary.loc["raw", "log_loss_mean"]
    observed = summary.loc["raw", "observed_rate_mean"]
    assert summary.loc["raw", "mean_predicted_mean"] > observed  # SMOTE pushes scores above the true fraud rate
    assert abs(summary.loc["sigmoid", "mean_predicted_mean"] - observed) < abs(
        summary.loc["raw", "mean_predicted_mean"] - observed
    )  # calibrated scores sit closer to the observed rate
    assert np.isfinite(oof["sigmoid"]).all()
    assert fold_df.groupby("variant")["fold"].nunique().eq(3).all()


# --- error analysis ----------------------------------------------------------------------
Y = np.array([1, 1, 0, 0, 0, 1])
S = np.array([0.9, 0.2, 0.8, 0.1, 0.3, 0.7])


def test_outcome_labels_at_a_threshold():
    labels = label_outcomes(Y, S, 0.5).astype(str).tolist()
    assert labels == ["TP", "FN", "FP", "TN", "TN", "TP"]


def test_outcome_counts_and_frame():
    feats = pd.DataFrame({"Time": range(6), "Amount": [10, 20, 30, 40, 50, 60]})
    frame = build_error_frame(feats, Y, S, 0.5)
    assert outcome_counts(frame) == {"TP": 2, "FP": 1, "TN": 2, "FN": 1}
    assert {"Class", "score", "outcome"} <= set(frame.columns)
    assert not (feats.columns.difference(frame.columns)).size  # original columns preserved


def test_filtering_and_worst_errors():
    feats = pd.DataFrame({"Time": range(6), "Amount": [10, 20, 30, 40, 50, 60]})
    frame = build_error_frame(feats, Y, S, 0.5)
    only_fp_fn = filter_errors(frame, ["FP", "FN"])
    assert set(only_fp_fn["outcome"]) == {"FP", "FN"}
    ranged = filter_errors(frame, None, {"Amount": (25, 55)})
    assert ranged["Amount"].between(25, 55).all()
    assert worst_errors(frame, "FP", 1)["score"].iloc[0] == 0.8
    assert worst_errors(frame, "FN", 1)["score"].iloc[0] == 0.2
    with pytest.raises(ValueError):
        filter_errors(frame, ["XX"])
    with pytest.raises(KeyError):
        filter_errors(frame, None, {"nope": (0, 1)})
    with pytest.raises(ValueError):
        worst_errors(frame, "TP")


def test_error_rates_by_bin_account_for_every_row():
    rng = np.random.default_rng(1)
    n = 500
    y = (rng.random(n) < 0.1).astype(int)
    s = np.where(y == 1, rng.random(n) * 0.6 + 0.4, rng.random(n) * 0.7)
    frame = build_error_frame(pd.DataFrame({"Amount": rng.lognormal(3, 1, n)}), y, s, 0.5)
    bins = error_rates_by_bin(frame, "Amount", 4)
    assert bins["n"].sum() == n and bins["n_fraud"].sum() == y.sum()
    assert (bins["tp"] + bins["fn"] == bins["n_fraud"]).all()


# --- stability -----------------------------------------------------------------------------
def test_fold_dispersion_columns(split):
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, 4)
    fm = pd.concat([run_cv(ExperimentConfig(m, "none", "baseline"), X, y, folds, profile="smoke", seed=4).fold_metrics
                    for m in ("dummy", "logreg")], ignore_index=True)
    d = fold_dispersion(fm).set_index("config_id")
    assert d.loc["logreg__none", "mean"] > d.loc["dummy__none", "mean"]
    assert d.loc["logreg__none", "n_folds"] == 3
    assert d.loc["dummy__none", "std"] == pytest.approx(0, abs=1e-3)


def test_temporal_holdout_trains_on_earlier_rows_only(split):
    res = temporal_holdout(ExperimentConfig("logreg", "none", "baseline"), split.X_train, split.y_train,
                           profile="smoke", seed=3)
    assert res["available"]
    assert res["time_train_max"] <= res["time_eval_min"]
    assert res["n_train"] + res["n_eval"] == len(split.y_train)


def test_temporal_holdout_reports_unavailability_when_frauds_are_too_few(split):
    X, y = split.X_train.iloc[:300], split.y_train.iloc[:300].copy()
    y[:] = 0
    y.iloc[0] = 1
    res = temporal_holdout(ExperimentConfig("logreg", "none", "baseline"), X, y, profile="smoke")
    assert res["available"] is False and "too few" in res["reason"]
