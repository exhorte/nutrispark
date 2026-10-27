"""Shared fixtures. Every dataset here is SYNTHETIC: tests check code behaviour, not fraud performance."""
from __future__ import annotations

import pytest

from fraudlens import config
from fraudlens.data import load_training_frame, split_train_test
from fraudlens.runner import RunOptions, run_protocol
from fraudlens.synthetic import make_synthetic_transactions


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_transactions(4000, fraud_rate=0.03, seed=7)


@pytest.fixture(scope="session")
def split(synthetic_df):
    return split_train_test(load_training_frame(synthetic_df, origin="synthetic").frame, random_state=7)


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory):
    """One complete smoke run (3 models) reused by the integration, persistence and scoring tests."""
    root = tmp_path_factory.mktemp("run")
    opts = RunOptions(
        synthetic=True, synthetic_rows=5000, profile="smoke", models=("dummy", "logreg", "rf"),
        calibration_methods=("sigmoid",), paths=config.ArtifactPaths(root),
    )
    result = run_protocol(opts, log=lambda *_: None)
    return {"root": root, "paths": opts.paths, "result": result}
