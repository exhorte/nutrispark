"""Model persistence, scoring/export and the CLI, using one shared synthetic training run."""
import io
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from fraudlens import config
from fraudlens.cli import main
from fraudlens.data import DataValidationError, prepare_features
from fraudlens.persistence import (
    METADATA_FILE,
    ArtifactCompatibilityError,
    ArtifactError,
    check_versions,
    library_versions,
    load_model,
    read_metadata,
    sha256_file,
    write_metadata,
)
from fraudlens.scoring import export_metadata, score_frame, to_csv_bytes
from fraudlens.synthetic import make_synthetic_transactions

pytestmark = pytest.mark.slow


@pytest.fixture()
def model_dir(trained_run, tmp_path):
    """A private copy of the trained model folder, so tests may tamper with it."""
    dst = tmp_path / "model"
    shutil.copytree(trained_run["paths"].model_dir, dst)
    return dst


@pytest.fixture(scope="module")
def new_transactions():
    return make_synthetic_transactions(400, fraud_rate=0.05, seed=99)


# --- persistence --------------------------------------------------------------------------
def test_saved_model_reproduces_the_predictions_of_the_in_memory_model(trained_run, new_transactions):
    paths = trained_run["paths"]
    meta = read_metadata(paths.model_dir)
    X = prepare_features(new_transactions)
    for variant in meta["files"]:
        loaded = load_model(paths.model_dir, prefer=variant)
        again = joblib.load(paths.model_dir / meta["files"][variant]["name"])
        np.testing.assert_allclose(loaded.predict_scores(X), again.predict_proba(X)[:, 1], rtol=1e-12, atol=0)
        assert loaded.variant == variant


def test_saved_scores_equal_the_scores_recorded_at_training_time(trained_run):
    """Round-trip check on the test partition: scores written by the run == scores of the reloaded model."""
    pred = pd.read_csv(trained_run["paths"].predictions_dir / "test_selected.csv")
    split_df = trained_run["result"]["metadata"]
    assert split_df["protocol"]["split"]["n_test"] == len(pred)
    # rebuild test features from the synthetic generator with the run's seed
    frame = make_synthetic_transactions(5000, seed=config.RANDOM_STATE).drop_duplicates()
    X = prepare_features(frame).loc[pred["row_id"]]
    loaded = load_model(trained_run["paths"].model_dir, prefer="raw")
    np.testing.assert_allclose(loaded.predict_scores(X), pred["score_raw"].to_numpy(), rtol=1e-9)


def test_active_variant_is_loaded_by_default(trained_run):
    meta = read_metadata(trained_run["paths"].model_dir)
    assert load_model(trained_run["paths"].model_dir).variant == meta["active_variant"]


def test_tampered_model_file_is_refused(model_dir):
    meta = read_metadata(model_dir)
    target = model_dir / meta["files"][meta["active_variant"]]["name"]
    target.write_bytes(target.read_bytes() + b"\x00")
    with pytest.raises(ArtifactError, match="SHA-256"):
        load_model(model_dir)


def test_library_version_mismatch_is_refused_unless_explicitly_allowed(model_dir):
    meta = read_metadata(model_dir)
    meta["library_versions"]["scikit-learn"] = "0.24.2"
    write_metadata(meta, model_dir)
    with pytest.raises(ArtifactCompatibilityError, match="scikit-learn"):
        load_model(model_dir)
    assert load_model(model_dir, allow_version_mismatch=True).estimator is not None
    assert check_versions(meta, allow_version_mismatch=True)


def test_patch_version_difference_is_tolerated():
    meta = {"library_versions": dict(library_versions())}
    major, minor, *_ = meta["library_versions"]["scikit-learn"].split(".")
    meta["library_versions"]["scikit-learn"] = f"{major}.{minor}.99"
    assert check_versions(meta) == []


def test_missing_artifacts_give_actionable_errors(tmp_path):
    with pytest.raises(ArtifactError, match="train"):
        load_model(tmp_path)
    (tmp_path / METADATA_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not valid JSON"):
        load_model(tmp_path)


def test_metadata_records_what_is_needed_to_reproduce(trained_run):
    m = read_metadata(trained_run["paths"].model_dir)
    assert m["protocol"]["seed"] == config.RANDOM_STATE
    assert m["data"]["source"] == "synthetic" and "SYNTHETIC" in m["notice"]
    assert m["features"] == config.FEATURES
    assert m["selected"]["made_before_test_evaluation"] is True
    for entry in m["files"].values():
        assert entry["sha256"] == sha256_file(trained_run["paths"].model_dir / entry["name"])


# --- scoring / export ---------------------------------------------------------------------
def test_scoring_keeps_original_columns_untouched_and_appends_provenance(trained_run, new_transactions):
    model = load_model(trained_run["paths"].model_dir)
    shuffled = new_transactions.drop(columns=[config.TARGET])[list(reversed(config.FEATURES))].assign(note="keep me")
    original = shuffled.copy()
    out = score_frame(shuffled, model, 0.5)
    pd.testing.assert_frame_equal(out[list(original.columns)], original)  # same columns, order and values
    pd.testing.assert_frame_equal(shuffled, original)  # input not mutated
    assert list(out.columns[-len(config.OUTPUT_COLUMNS):]) == config.OUTPUT_COLUMNS
    assert out[config.OUT_FLAG].equals(out[config.OUT_SCORE] >= 0.5)
    assert (out[config.OUT_THRESHOLD] == 0.5).all()
    assert (out[config.OUT_MODEL_ID] == model.model_id).all() and (out[config.OUT_MODEL_VERSION] == model.model_version).all()
    assert out[config.OUT_SCORE].between(0, 1).all()


def test_threshold_changes_only_the_decision_not_the_score(trained_run, new_transactions):
    model = load_model(trained_run["paths"].model_dir)
    lo, hi = score_frame(new_transactions, model, 0.05), score_frame(new_transactions, model, 0.95)
    assert lo[config.OUT_SCORE].equals(hi[config.OUT_SCORE])
    assert lo[config.OUT_FLAG].sum() >= hi[config.OUT_FLAG].sum()


def test_labelled_file_keeps_its_class_column(trained_run, new_transactions):
    out = score_frame(new_transactions, load_model(trained_run["paths"].model_dir), 0.5)
    assert out[config.TARGET].equals(new_transactions[config.TARGET])


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns=["V5"]), "V5"),
        (lambda d: d.assign(Amount=np.nan), "missing"),
        (lambda d: d.assign(V1=np.inf), "infinite"),
        (lambda d: d.assign(**{config.OUT_SCORE: 0.3}), "reserved"),
        (lambda d: d.iloc[0:0], "no data rows"),
    ],
)
def test_invalid_input_is_refused_with_a_specific_message(trained_run, new_transactions, mutate, message):
    model = load_model(trained_run["paths"].model_dir)
    with pytest.raises(DataValidationError, match=message):
        score_frame(mutate(new_transactions), model, 0.5)


def test_threshold_outside_unit_interval_is_refused(trained_run, new_transactions):
    with pytest.raises(ValueError):
        score_frame(new_transactions, load_model(trained_run["paths"].model_dir), 1.5)


def test_csv_export_roundtrip_and_metadata(trained_run, new_transactions):
    model = load_model(trained_run["paths"].model_dir)
    scored = score_frame(new_transactions, model, 0.3)
    back = pd.read_csv(io.BytesIO(to_csv_bytes(scored)))
    assert list(back.columns) == list(scored.columns) and len(back) == len(scored)
    np.testing.assert_allclose(back[config.OUT_SCORE], scored[config.OUT_SCORE], rtol=1e-9)
    meta = export_metadata(scored, model, 0.3)
    assert meta["n_rows"] == len(scored) and meta["n_flagged"] == int(scored[config.OUT_FLAG].sum())
    assert "SYNTHETIC" in meta["notice"] and meta["model_version"] == model.model_version


# --- CLI ----------------------------------------------------------------------------------
def test_cli_profile_and_score(trained_run, new_transactions, tmp_path, capsys):
    csv = tmp_path / "tx.csv"
    new_transactions.drop(columns=[config.TARGET]).to_csv(csv, index=False)
    assert main(["profile", str(csv)]) == 0
    out = tmp_path / "scored.csv"
    code = main(["score", str(csv), "--out", str(out), "--artifacts-root", str(trained_run["root"]), "--threshold", "0.4"])
    assert code == 0 and out.exists() and out.with_suffix(".meta.json").exists()
    scored = pd.read_csv(out)
    assert (scored[config.OUT_THRESHOLD] == 0.4).all()
    assert json.loads(out.with_suffix(".meta.json").read_text())["n_rows"] == len(scored)


def test_cli_reports_bad_input_with_exit_code_2(trained_run, tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    code = main(["score", str(bad), "--out", str(tmp_path / "o.csv"), "--artifacts-root", str(trained_run["root"])])
    assert code == 2
    assert "Missing required column" in capsys.readouterr().err
    assert main(["score", str(bad), "--out", str(tmp_path / "o.csv"), "--artifacts-root", str(tmp_path / "nowhere")]) == 2
