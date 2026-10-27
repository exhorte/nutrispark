"""Central configuration: schema, seeds, split/CV protocol, model hyper-parameters, paths.

Everything that influences an experiment lives here so that a run can be reproduced from
the metadata written next to its results. No value in this module is tuned on test data.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Data schema -----------------------------------------------------------------------
TARGET = "Class"  # 0 = legitimate, 1 = fraud
FEATURES: list[str] = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

# --- Reproducibility and protocol ------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20  # final hold-out, touched only after the selection has been written to disk
CV_FOLDS = 5  # stratified folds on the training partition
CALIBRATION_INNER_FOLDS = 3  # folds used inside CalibratedClassifierCV
DROP_DUPLICATES = True  # exact duplicate rows are removed *before* splitting (documented)
MIN_POSITIVES_PER_FOLD = 10  # refuse protocols whose validation folds hold fewer frauds
MIN_POSITIVES_PER_PARTITION = 20  # refuse train/test partitions with fewer frauds
ISOTONIC_MIN_POSITIVES = 100  # isotonic is only studied if each calibration fold has this many frauds
TEMPORAL_HOLDOUT_FRACTION = 0.20  # latest part of the *training* partition, by Time

# --- Selection --------------------------------------------------------------------------
PRIMARY_METRIC = "average_precision"
DEFAULT_THRESHOLD = 0.5  # reference only; never assumed optimal
THRESHOLD_GRID = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)

# --- Output column names added by scoring/export --------------------------------------
OUT_SCORE = "fraud_risk_score"
OUT_SCORE_TYPE = "score_type"
OUT_THRESHOLD = "threshold_used"
OUT_FLAG = "flagged"
OUT_MODEL_ID = "model_id"
OUT_MODEL_VERSION = "model_version"
OUTPUT_COLUMNS = [OUT_SCORE, OUT_SCORE_TYPE, OUT_THRESHOLD, OUT_FLAG, OUT_MODEL_ID, OUT_MODEL_VERSION]


# --- Model hyper-parameters (no search: fixed, documented defaults) --------------------
@dataclass(frozen=True)
class Profile:
    """Compute budget. `full` is the reference protocol; `smoke` is for tests and demos only."""

    name: str
    rf_trees: int
    xgb_trees: int
    cv_folds: int


PROFILES = {
    "full": Profile("full", rf_trees=100, xgb_trees=200, cv_folds=CV_FOLDS),
    "smoke": Profile("smoke", rf_trees=25, xgb_trees=40, cv_folds=3),
}

LOGREG_PARAMS = {"max_iter": 1000, "C": 1.0}
XGB_LEARNING_RATE = 0.05  # kept from the original notebook
XGB_MAX_DEPTH = 6
SMOTE_K_NEIGHBORS = 5
SMOTE_SAMPLING_STRATEGY = "auto"  # minority oversampled to parity with the majority (training folds only)


# --- Artifact locations ----------------------------------------------------------------
@dataclass(frozen=True)
class ArtifactPaths:
    """Where a run writes its model and reports. `root` defaults to the repository root."""

    root: Path = PROJECT_ROOT

    @property
    def model_dir(self) -> Path:
        return self.root / "model"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def predictions_dir(self) -> Path:
        return self.reports_dir / "predictions"

    def ensure(self) -> ArtifactPaths:
        for d in (self.model_dir, self.reports_dir, self.figures_dir, self.predictions_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self


SYNTHETIC_ROOT = PROJECT_ROOT / "build" / "synthetic"


def default_artifact_root() -> Path:
    """Artifact root used by the app/CLI: `$FRAUDLENS_ARTIFACTS_ROOT` if set, else the repo root."""
    env = os.environ.get("FRAUDLENS_ARTIFACTS_ROOT")
    return Path(env).expanduser().resolve() if env else PROJECT_ROOT
