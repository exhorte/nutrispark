"""Streamlit app tests (AppTest runs the real script in-process). Synthetic artifacts only."""
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from fraudlens import config
from fraudlens.appdata import (
    SOURCE_TEST,
    SOURCE_UPLOAD,
    SOURCE_VALIDATION,
    discover_artifact_roots,
    labelled_scores_from_upload,
    load_artifact_set,
    validate_upload,
)
from fraudlens.persistence import read_metadata, write_metadata
from fraudlens.synthetic import make_synthetic_transactions

pytestmark = pytest.mark.slow
APP = str(config.PROJECT_ROOT / "app" / "app.py")
SECTIONS = ["Dashboard", "Data Explorer", "Model Comparison", "Fraud Risk Scoring", "Threshold Analysis",
            "Error Analysis", "Probability Calibration", "Cost Simulation", "Export", "About / Model Card"]


@pytest.fixture()
def isolated_roots(monkeypatch, trained_run, tmp_path):
    """Point the app at the test run only (never at the developer's own artifacts)."""
    monkeypatch.setenv("FRAUDLENS_ARTIFACTS_ROOT", str(trained_run["root"]))
    monkeypatch.setattr(config, "SYNTHETIC_ROOT", tmp_path / "no-synthetic-here")
    return trained_run["root"]


@pytest.fixture(scope="module")
def upload_csvs(tmp_path_factory):
    d = tmp_path_factory.mktemp("uploads")
    df = make_synthetic_transactions(400, fraud_rate=0.06, seed=31)
    df.to_csv(d / "labelled.csv", index=False)
    df.drop(columns=[config.TARGET]).to_csv(d / "unlabelled.csv", index=False)
    df.drop(columns=["V3"]).to_csv(d / "missing_col.csv", index=False)
    return d


# --- appdata (no Streamlit) -------------------------------------------------------------------------
def test_discovery_finds_runs_with_a_model(isolated_roots, tmp_path):
    assert list(discover_artifact_roots().values()) == [isolated_roots]
    assert discover_artifact_roots.__doc__


def test_artifact_set_exposes_validation_and_test_scores(isolated_roots):
    aset = load_artifact_set(isolated_roots)
    assert aset.error is None and aset.model is not None and aset.synthetic
    for source in (SOURCE_VALIDATION, SOURCE_TEST):
        df = aset.labelled_scores(source)
        assert {"Class", "score", "Time", "Amount"} <= set(df.columns) and df["score"].between(0, 1).all()
    assert 0 < aset.recommended_threshold() < 1


def test_version_mismatch_is_reported_not_raised(isolated_roots, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(isolated_roots, copy)
    meta = read_metadata(copy / "model")
    meta["library_versions"]["scikit-learn"] = "0.20.0"
    write_metadata(meta, copy / "model")
    aset = load_artifact_set(copy)
    assert aset.model is None and "Incompatible library versions" in aset.error
    assert load_artifact_set(copy, allow_version_mismatch=True).model is not None


def test_labelled_upload_scoring_requires_valid_labelled_data(isolated_roots, upload_csvs):
    aset = load_artifact_set(isolated_roots)
    ok = validate_upload("l.csv", pd.read_csv(upload_csvs / "labelled.csv"))
    scored = labelled_scores_from_upload(ok, aset.model)
    assert {"Class", "score"} <= set(scored.columns) and len(scored) == 400
    with pytest.raises(ValueError):
        labelled_scores_from_upload(validate_upload("u.csv", pd.read_csv(upload_csvs / "unlabelled.csv")), aset.model)
    with pytest.raises(ValueError):
        labelled_scores_from_upload(validate_upload("m.csv", pd.read_csv(upload_csvs / "missing_col.csv")), aset.model)


# --- whole app -------------------------------------------------------------------------------------------
def test_every_section_renders_without_exception(isolated_roots):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.sidebar.radio[0].options == SECTIONS
    for section in SECTIONS:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, f"{section}: {[e.value for e in at.exception]}"


def test_app_warns_that_the_demo_model_is_synthetic(isolated_roots):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert any("Synthetic demo model" in w.value for w in at.warning)


def test_without_artifacts_the_app_explains_how_to_train(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUDLENS_ARTIFACTS_ROOT", str(tmp_path))
    monkeypatch.setattr(config, "SYNTHETIC_ROOT", tmp_path / "nothing")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("No trained model" in i.value for i in at.info)
    assert any("python -m fraudlens train" in c.value for c in at.code)


def test_active_threshold_defaults_to_the_validation_recommendation(isolated_roots):
    at = AppTest.from_file(APP, default_timeout=120).run()
    expected = load_artifact_set(isolated_roots).recommended_threshold()
    assert at.session_state["threshold"] == pytest.approx(expected)


# --- individual views with an injected upload ---------------------------------------------------------------
def _view_script(project_root, app_dir, root, csv_path, view, threshold):
    import sys

    sys.path[:0] = [project_root, app_dir]
    import pandas as pd
    import views

    from fraudlens.appdata import load_artifact_set, validate_upload

    aset = load_artifact_set(root)
    upload = validate_upload("t.csv", pd.read_csv(csv_path)) if csv_path else None
    getattr(views, view)(views.Ctx(aset=aset, upload=upload, threshold=threshold))


def run_view(view, root, csv=None, threshold=0.5):
    kwargs = dict(project_root=str(config.PROJECT_ROOT), app_dir=str(config.PROJECT_ROOT / "app"), root=str(root),
                  csv_path=str(csv) if csv else None, view=view, threshold=threshold)
    return AppTest.from_function(_view_script, kwargs=kwargs, default_timeout=120).run()


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_scoring_view_scores_a_valid_labelled_file(isolated_roots, upload_csvs):
    at = run_view("scoring", isolated_roots, upload_csvs / "labelled.csv")
    assert not at.exception and not at.error
    assert metric(at, "Transactions") == "400" and metric(at, "File type") == "Labelled"


def test_scoring_view_handles_an_unlabelled_file_and_says_labels_are_unknown(isolated_roots, upload_csvs):
    at = run_view("scoring", isolated_roots, upload_csvs / "unlabelled.csv")
    assert not at.exception and metric(at, "File type") == "Unlabelled"
    assert any("nobody knows which flags are right" in i.value for i in at.info)


def test_scoring_view_refuses_a_file_with_missing_columns(isolated_roots, upload_csvs):
    at = run_view("scoring", isolated_roots, upload_csvs / "missing_col.csv")
    assert not at.exception
    assert any("cannot be scored" in e.value for e in at.error)
    assert any("V3" in m.value for m in at.markdown)  # the missing column is named
    assert not at.metric  # nothing was analysed


def test_scoring_view_without_upload_offers_a_synthetic_example(isolated_roots):
    at = run_view("scoring", isolated_roots)
    assert not at.exception and any("Upload a transactions CSV" in i.value for i in at.info)


def test_error_analysis_counts_add_up_for_an_uploaded_file(isolated_roots, upload_csvs):
    at = run_view("error_analysis", isolated_roots, upload_csvs / "labelled.csv")
    at.radio(key="src_err").set_value(SOURCE_UPLOAD).run()
    assert not at.exception
    total = sum(int(metric(at, lab).replace(",", ""))
                for lab in ("True positives", "False positives", "True negatives", "False negatives"))
    assert total == 400


def test_error_analysis_without_labels_explains_itself(isolated_roots, upload_csvs):
    at = run_view("error_analysis", isolated_roots, upload_csvs / "unlabelled.csv")
    options = at.radio(key="src_err").options
    assert SOURCE_UPLOAD not in options  # an unlabelled file cannot be evaluated


def test_threshold_selection_is_offered_on_validation_data_only(isolated_roots):
    at = run_view("threshold_analysis", isolated_roots)
    assert not at.exception and at.button(key="thr_apply")
    at.radio(key="src_thr").set_value(SOURCE_TEST).run()
    assert not at.exception and not at.get("button")  # the test set cannot be used to pick a threshold
    assert any("validation" in i.value.lower() for i in at.info)


def test_adopting_a_suggested_threshold_updates_the_active_threshold(isolated_roots):
    at = run_view("threshold_analysis", isolated_roots, threshold=0.5)
    at.selectbox(key="thr_strategy").set_value("target_recall").run()
    at.button(key="thr_apply").click().run()
    assert not at.exception and 0 < at.session_state["threshold"] < 1


def test_cost_simulation_runs_in_both_modes_and_with_capacity(isolated_roots):
    at = run_view("cost_simulation", isolated_roots)
    assert not at.exception and any("hypothetical" in w.value for w in at.warning)
    at.radio(key="cost_mode").set_value("amount").run()
    assert not at.exception
    at.checkbox(key="cost_cap_on").check().run()
    assert not at.exception and at.button(key="cost_apply")


def test_cost_simulation_refuses_test_data_for_threshold_adoption(isolated_roots):
    at = run_view("cost_simulation", isolated_roots)
    at.radio(key="src_cost").set_value(SOURCE_TEST).run()
    assert not at.exception and not at.get("button")


def test_export_offers_csv_and_metadata_downloads(isolated_roots, upload_csvs):
    at = run_view("export", isolated_roots, upload_csvs / "labelled.csv")
    assert not at.exception
    assert len(at.get("download_button")) == 2
    assert any("SYNTHETIC" in c.value for c in at.caption)


def test_export_without_a_valid_upload_does_not_offer_downloads(isolated_roots, upload_csvs):
    for csv in (None, upload_csvs / "missing_col.csv"):
        at = run_view("export", isolated_roots, csv)
        assert not at.exception and not at.get("download_button")


def test_calibration_and_model_card_views_render(isolated_roots):
    for view in ("calibration", "about", "model_comparison", "dashboard", "data_explorer"):
        at = run_view(view, isolated_roots)
        assert not at.exception, view
