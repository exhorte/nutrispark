"""End-to-end checks of the experiment protocol (synthetic data; behaviour, not performance)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from fraudlens import config
from fraudlens.experiments import select_best
from fraudlens.runner import RunOptions, run_protocol
from fraudlens.thresholds import select_threshold

pytestmark = pytest.mark.slow

EXPECTED_REPORTS = [
    "model_comparison.csv", "fold_metrics.csv", "selection.json", "test_results.csv", "data_profile.json",
    "threshold_recommendations.json", "threshold_analysis_validation_raw.csv", "calibration_summary.csv",
    "stability_fold_dispersion.csv", "temporal_holdout.json", "experiment_metadata.json",
]


def test_all_reports_and_figures_are_written(trained_run):
    reports = trained_run["paths"].reports_dir
    for name in EXPECTED_REPORTS:
        assert (reports / name).exists(), name
    assert len(list(trained_run["paths"].figures_dir.glob("*.png"))) >= 4
    assert (trained_run["paths"].predictions_dir / "oof_selected.csv").exists()


def test_comparison_table_covers_baselines_and_strategies(trained_run):
    t = pd.read_csv(trained_run["paths"].reports_dir / "model_comparison.csv")
    assert {"dummy__none", "logreg__none", "rf__none", "logreg__smote", "rf__class_weight"} <= set(t["config_id"])
    assert "smote_class_weight" not in set(t["strategy"])  # never stacked by default
    assert t["selected"].sum() == 1
    assert not any(c.startswith("test_") for c in t.columns)  # the table is cross-validation only
    assert t["n_folds"].eq(3).all() and (t["n_pos_val_min"] > 0).all()
    dummy = t.set_index("config_id").loc["dummy__none"]
    assert dummy["cv_roc_auc_mean"] == pytest.approx(0.5)  # chance-level reference


def test_per_fold_results_and_fraud_counts_are_kept(trained_run):
    f = pd.read_csv(trained_run["paths"].reports_dir / "fold_metrics.csv")
    assert {"fold", "n_pos", "n_obs", "average_precision", "roc_auc", "tn", "fp", "fn", "tp"} <= set(f.columns)
    assert f.groupby("config_id")["fold"].nunique().eq(3).all()


def test_selection_is_locked_before_the_test_set_is_evaluated(trained_run):
    reports = trained_run["paths"].reports_dir
    sel = json.loads((reports / "selection.json").read_text())
    assert sel["made_before_test_evaluation"] is True
    assert os.path.getmtime(reports / "selection.json") <= os.path.getmtime(reports / "test_results.csv")
    # the selection is reproducible from the CV table alone (no test information involved)
    again = select_best(pd.read_csv(reports / "model_comparison.csv").drop(columns=["selected"]))
    assert again["config_id"] == sel["config_id"]


def test_test_results_report_the_selected_model_and_the_reference_baselines(trained_run):
    t = pd.read_csv(trained_run["paths"].reports_dir / "test_results.csv")
    assert {"dummy__none", "logreg__none", "rf__none"} <= set(t["config_id"])
    assert (t["role"] == "selected").any()
    assert t["n_pos"].eq(t["n_pos"].iloc[0]).all()  # everyone scored on the same test frauds
    assert {"fixed_0.5"} <= set(t["threshold_rule"]) and any(r.startswith("validation_") for r in t["threshold_rule"])
    assert (t["tn"] + t["fp"] + t["fn"] + t["tp"] == t["n_obs"]).all()


def test_thresholds_come_from_validation_scores_not_from_the_test_set(trained_run):
    paths = trained_run["paths"]
    rec = json.loads((paths.reports_dir / "threshold_recommendations.json").read_text())
    oof = pd.read_csv(paths.predictions_dir / "oof_selected.csv")
    recomputed = select_threshold(oof["Class"], oof["score_raw"], "max_f1")
    assert recomputed.threshold == pytest.approx(rec["raw"]["max_f1"]["threshold"])
    test = pd.read_csv(paths.predictions_dir / "test_selected.csv")
    assert set(oof["row_id"]).isdisjoint(test["row_id"])  # validation rows never include test rows
    assert len(oof) + len(test) == trained_run["result"]["metadata"]["data"]["n_rows"]


def test_calibration_decision_is_recorded_and_consistent(trained_run):
    meta = trained_run["result"]["metadata"]
    assert meta["active_variant"] in ("raw", "calibrated")
    assert ("calibrated" in meta["files"]) == (meta["calibration"]["method"] is not None)
    cal = pd.read_csv(trained_run["paths"].reports_dir / "calibration_summary.csv").set_index("variant")
    improved = cal.loc["sigmoid", "brier_mean"] < cal.loc["raw", "brier_mean"] and \
        cal.loc["sigmoid", "log_loss_mean"] < cal.loc["raw", "log_loss_mean"]
    assert (meta["active_variant"] == "calibrated") == bool(improved)


def test_oof_predictions_cover_every_training_row_once(trained_run):
    oof = pd.read_csv(trained_run["paths"].predictions_dir / "oof_selected.csv")
    assert oof["row_id"].is_unique and oof["score_raw"].between(0, 1).all()
    assert oof["fold"].nunique() == 3


def test_a_second_run_with_the_same_seed_gives_identical_cv_results(trained_run, tmp_path):
    opts = RunOptions(synthetic=True, synthetic_rows=5000, profile="smoke", models=("dummy", "logreg", "rf"),
                      paths=config.ArtifactPaths(tmp_path))
    run_protocol(opts, log=lambda *_: None)
    a = pd.read_csv(trained_run["paths"].reports_dir / "model_comparison.csv").drop(columns=["fit_seconds_total"])
    b = pd.read_csv(tmp_path / "reports" / "model_comparison.csv").drop(columns=["fit_seconds_total"])
    pd.testing.assert_frame_equal(a, b)
    ma, mb = trained_run["result"]["metadata"], json.loads((tmp_path / "model" / "model_metadata.json").read_text())
    assert ma["protocol"]["split"] == mb["protocol"]["split"]


def test_combined_experiment_is_reported_but_never_auto_selected(tmp_path):
    opts = RunOptions(synthetic=True, synthetic_rows=5000, profile="smoke", models=("dummy", "logreg"),
                      include_combined=True, skip_calibration=True, paths=config.ArtifactPaths(tmp_path))
    result = run_protocol(opts, log=lambda *_: None)
    table = pd.read_csv(tmp_path / "reports" / "model_comparison.csv")
    assert "logreg__smote_class_weight" in set(table["config_id"])
    assert result["selection"]["config_id"] != "logreg__smote_class_weight"
    assert result["metadata"]["active_variant"] == "raw" and "calibrated" not in result["metadata"]["files"]


def test_synthetic_runs_are_labelled_everywhere(trained_run):
    meta = trained_run["result"]["metadata"]
    assert meta["data"]["source"] == "synthetic"
    profile = json.loads((trained_run["paths"].reports_dir / "data_profile.json").read_text())
    assert profile["source"] == "synthetic"
    assert np.isclose(profile["fraud_rate"], profile["n_fraud"] / profile["n_rows"])
