"""Saving and loading model artifacts with an integrity and compatibility check.

A model file is a Python pickle (via joblib). **Loading a pickle can execute arbitrary code**, so
only load files you produced yourself. To make accidental substitution and library drift
detectable, every saved model is accompanied by ``model_metadata.json`` recording the SHA-256
of each file and the versions of the libraries used. ``load_model`` refuses a file whose hash
differs, and refuses (by default) a different scikit-learn / imbalanced-learn / XGBoost
major.minor version, because pickles are not guaranteed portable across versions.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import imblearn
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from . import config

RAW_FILE = "pipeline_raw.joblib"
CALIBRATED_FILE = "pipeline_calibrated.joblib"
METADATA_FILE = "model_metadata.json"


class ArtifactError(RuntimeError):
    """The artifact is missing, altered or unreadable."""


class ArtifactCompatibilityError(ArtifactError):
    """The artifact was produced with incompatible library versions."""


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
        "joblib": joblib.__version__,
    }


# Libraries whose pickles must match on major.minor.
_PICKLE_SENSITIVE = ("scikit-learn", "imbalanced-learn", "xgboost")


def _major_minor(v: str) -> tuple[str, str]:
    parts = v.split(".")
    return parts[0], parts[1] if len(parts) > 1 else "0"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def save_model(estimator, path: str | Path) -> str:
    """Dump ``estimator`` and return the SHA-256 of the written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, path)
    return sha256_file(path)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def write_metadata(metadata: dict, model_dir: str | Path) -> Path:
    path = Path(model_dir) / METADATA_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return path


def read_metadata(model_dir: str | Path) -> dict:
    path = Path(model_dir) / METADATA_FILE
    if not path.exists():
        raise ArtifactError(
            f"{path} not found. Train a model first: python -m fraudlens.cli train (see README)."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"{path} is not valid JSON: {exc}") from exc


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


@dataclass
class LoadedModel:
    """A fitted estimator plus what is needed to describe and audit its predictions."""

    estimator: object
    metadata: dict
    variant: str  # "raw" | "calibrated"

    @property
    def model_id(self) -> str:
        return self.metadata["selected"]["config_id"]

    @property
    def model_version(self) -> str:
        return self.metadata["model_version"]

    @property
    def score_type(self) -> str:
        return "calibrated_probability" if self.variant == "calibrated" else "raw_model_score"

    @property
    def data_source(self) -> str:
        return self.metadata.get("data", {}).get("source", "unknown")

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        """P(fraud) for each row. No resampling happens at inference: samplers act only in ``fit``."""
        return self.estimator.predict_proba(features[config.FEATURES])[:, 1]


def check_versions(metadata: dict, *, allow_version_mismatch: bool = False) -> list[str]:
    """Return mismatch messages for pickle-sensitive libraries; raise unless explicitly allowed."""
    recorded = metadata.get("library_versions", {})
    current = library_versions()
    problems = []
    for lib in _PICKLE_SENSITIVE:
        if lib in recorded and _major_minor(recorded[lib]) != _major_minor(current[lib]):
            problems.append(f"{lib}: model trained with {recorded[lib]}, installed {current[lib]}")
    if problems and not allow_version_mismatch:
        raise ArtifactCompatibilityError(
            "Incompatible library versions (" + "; ".join(problems) + "). Re-train with the installed "
            "versions, or reinstall the recorded ones; pass allow_version_mismatch=True at your own risk."
        )
    return problems


def load_model(
    model_dir: str | Path,
    *,
    prefer: str | None = None,
    allow_version_mismatch: bool = False,
) -> LoadedModel:
    """Load a pipeline after verifying its hash and library versions.

    ``prefer`` is ``'raw'`` or ``'calibrated'``; by default the variant recorded as active in the
    metadata (the one the training protocol judged better on validation data) is used.
    """
    model_dir = Path(model_dir)
    metadata = read_metadata(model_dir)
    check_versions(metadata, allow_version_mismatch=allow_version_mismatch)
    files = metadata.get("files", {})
    prefer = prefer or metadata.get("active_variant", "raw")
    if prefer not in ("raw", "calibrated"):
        raise ValueError("prefer must be 'raw' or 'calibrated'.")
    candidates = ["calibrated", "raw"] if prefer == "calibrated" else ["raw", "calibrated"]
    for variant in candidates:
        entry = files.get(variant)
        if not entry:
            continue
        path = model_dir / entry["name"]
        if not path.exists():
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ArtifactError(
                f"{path.name} does not match the SHA-256 recorded in {METADATA_FILE}; "
                "the file was modified or replaced. Refusing to load it."
            )
        return LoadedModel(joblib.load(path), metadata, variant)
    raise ArtifactError(f"No model file found in {model_dir}. Run: python -m fraudlens.cli train")
