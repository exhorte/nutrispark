import io

import numpy as np
import pandas as pd
import pytest

from fraudlens import config
from fraudlens.data import (
    DataValidationError,
    load_training_frame,
    prepare_features,
    profile_frame,
    read_csv,
    split_train_test,
    validate_frame,
)
from fraudlens.synthetic import make_synthetic_transactions


def good(n=300, **kw):
    return make_synthetic_transactions(n, seed=1, **kw)


# --- validation ------------------------------------------------------------------------
def test_valid_labelled_and_unlabelled_frames():
    df = good()
    labelled = validate_frame(df, require_target=True)
    assert labelled.ok and labelled.has_target
    unlabelled = validate_frame(df.drop(columns=[config.TARGET]))
    assert unlabelled.ok and not unlabelled.has_target


def test_missing_columns_are_named():
    res = validate_frame(good().drop(columns=["V3", "Amount"]))
    assert not res.ok
    assert "V3" in res.errors[0] and "Amount" in res.errors[0]


def test_target_required_when_asked():
    res = validate_frame(good().drop(columns=[config.TARGET]), require_target=True)
    assert any("required" in e for e in res.errors)


def test_last_column_is_never_assumed_to_be_the_target():
    df = good().drop(columns=[config.TARGET])
    df["extra"] = 1
    res = validate_frame(df)
    assert res.ok and not res.has_target and res.extra_columns == ["extra"]


def test_nan_inf_and_non_numeric_are_rejected_not_scored_silently():
    df = good()
    df.loc[0, "Amount"] = np.nan
    df.loc[1, "V1"] = np.inf
    df["V2"] = df["V2"].astype(object)
    df.loc[2, "V2"] = "abc"
    res = validate_frame(df)
    text = " ".join(res.errors)
    assert "'Amount'" in text and "missing" in text
    assert "'V1'" in text and "infinite" in text
    assert "'V2'" in text and "non-numeric" in text


def test_target_must_be_binary():
    df = good()
    df.loc[0, config.TARGET] = 2
    assert any(config.TARGET in e for e in validate_frame(df).errors)


def test_extra_columns_warn_and_order_is_irrelevant():
    df = good()
    df["note"] = "x"
    shuffled = df[["note", *reversed(config.FEATURES), config.TARGET]]
    res = validate_frame(shuffled)
    assert res.ok
    assert any("extra" in w for w in res.warnings)
    assert any("different order" in w for w in res.warnings)
    assert list(prepare_features(shuffled).columns) == config.FEATURES


def test_reserved_output_columns_are_refused():
    df = good()
    df[config.OUT_SCORE] = 0.1
    res = validate_frame(df)
    assert not res.ok and config.OUT_SCORE in res.errors[0]


def test_empty_frames_are_refused():
    assert not validate_frame(pd.DataFrame()).ok
    assert not validate_frame(good().iloc[0:0]).ok


def test_negative_amount_is_a_warning_not_an_error():
    df = good()
    df.loc[0, "Amount"] = -1.0
    res = validate_frame(df)
    assert res.ok and any("negative" in w for w in res.warnings)


def test_raise_if_invalid_lists_every_problem():
    with pytest.raises(DataValidationError) as exc:
        validate_frame(good().drop(columns=["V1"]), require_target=False).raise_if_invalid()
    assert exc.value.problems


# --- reading -----------------------------------------------------------------------------
def test_read_csv_rejects_empty_and_semicolon_files():
    with pytest.raises(DataValidationError, match="empty"):
        read_csv(io.StringIO(""))
    with pytest.raises(DataValidationError, match="semicolon"):
        read_csv(io.StringIO("Time;V1;V2\n1;2;3\n"))


def test_read_csv_roundtrip():
    df = good(250)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    back = read_csv(buf)
    assert validate_frame(back, require_target=True).ok
    assert len(back) == len(df)


def test_missing_data_file_has_actionable_message(tmp_path):
    with pytest.raises(DataValidationError, match="DATA_CARD"):
        load_training_frame(tmp_path / "nope.csv")


# --- loading, de-duplication, split ---------------------------------------------------
def test_duplicates_are_removed_before_splitting_and_counted():
    df = good(400)
    dup = pd.concat([df, df.iloc[:10]], ignore_index=True)
    loaded = load_training_frame(dup, origin="synthetic")
    assert loaded.n_rows_raw == 410 and loaded.n_duplicates_removed == 10 and len(loaded.frame) == 400
    kept = load_training_frame(dup, drop_duplicates=False, origin="synthetic")
    assert len(kept.frame) == 410


def test_split_is_stratified_disjoint_and_keeps_natural_distribution(split):
    overall = (split.y_train.sum() + split.y_test.sum()) / (len(split.y_train) + len(split.y_test))
    assert abs(split.y_train.mean() - overall) < 0.005
    assert abs(split.y_test.mean() - overall) < 0.005
    assert set(split.X_train.index).isdisjoint(split.X_test.index)
    assert list(split.X_train.columns) == config.FEATURES


def test_split_is_reproducible_with_a_seed(synthetic_df):
    a = split_train_test(synthetic_df, random_state=3)
    b = split_train_test(synthetic_df, random_state=3)
    c = split_train_test(synthetic_df, random_state=4)
    assert a.X_train.index.equals(b.X_train.index)
    assert not a.X_train.index.equals(c.X_train.index)


def test_split_refuses_too_few_frauds():
    df = good(600)
    df[config.TARGET] = 0
    df.iloc[:30, df.columns.get_loc(config.TARGET)] = 1  # 30 frauds -> only 6 in the test part
    with pytest.raises(DataValidationError, match="Not enough frauds"):
        split_train_test(df)


def test_split_refuses_a_single_class():
    df = good(600)
    df[config.TARGET] = 0
    with pytest.raises(DataValidationError):
        split_train_test(df)


def test_profile_reports_class_balance_and_missing(synthetic_df):
    p = profile_frame(synthetic_df)
    assert p["n_rows"] == len(synthetic_df)
    assert p["n_fraud"] + p["n_legitimate"] == len(synthetic_df)
    assert p["n_missing_total"] == 0 and "amount_stats" in p


def test_recorded_data_path_does_not_leak_the_machine_layout(tmp_path):
    from fraudlens.runner import _portable_path

    assert _portable_path(config.PROJECT_ROOT / "data" / "raw" / "creditcard.csv") == "data/raw/creditcard.csv"
    assert _portable_path(tmp_path / "private" / "folder" / "cards.csv") == "cards.csv"
