"""UI-independent helpers the Streamlit app builds on (kept out of the UI so they can be tested)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config
from .data import ValidationResult, prepare_features, prepare_target, validate_frame
from .persistence import (
    ArtifactError,
    LoadedModel,
    load_model,
    read_metadata,
)

SOURCE_VALIDATION = "Validation (out-of-fold, training part)"
SOURCE_TEST = "Final test set (read-only)"
SOURCE_UPLOAD = "Uploaded labelled file"


def discover_artifact_roots() -> dict[str, Path]:
    """Artifact folders that contain a trained model, keyed by a human label."""
    candidates = {
        "Real-data run": config.default_artifact_root(),
        "Synthetic demo (NOT real data)": config.SYNTHETIC_ROOT,
    }
    return {
        label: root for label, root in candidates.items()
        if (config.ArtifactPaths(root).model_dir / "model_metadata.json").exists()
    }


@dataclass
class ArtifactSet:
    root: Path
    paths: config.ArtifactPaths
    metadata: dict | None = None
    model: LoadedModel | None = None
    error: str | None = None  # why the model could not be loaded (the reports may still be readable)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def synthetic(self) -> bool:
        return bool(self.metadata) and self.metadata.get("data", {}).get("source") == "synthetic"

    @property
    def active_variant(self) -> str:
        return (self.metadata or {}).get("active_variant", "raw")

    def csv(self, name: str, folder: str = "reports") -> pd.DataFrame | None:
        """Read a report/prediction CSV. Reads are memoised by (path, mtime); callers get a private copy."""
        base = self.paths.predictions_dir if folder == "predictions" else self.paths.reports_dir
        path = base / name
        if not path.exists():
            return None
        key = (str(path), path.stat().st_mtime_ns)
        if key not in self._cache:
            self._cache[key] = pd.read_csv(path)
        return self._cache[key].copy()

    def json(self, name: str) -> dict | None:
        path = self.paths.reports_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def recommended_threshold(self) -> float:
        block = (self.metadata or {}).get("thresholds", {}).get(self.active_variant)
        if block:
            return float(block[block["recommended"]]["threshold"])
        return config.DEFAULT_THRESHOLD

    def score_column(self) -> str:
        """Column of the stored prediction files that matches the active model variant."""
        method = ((self.metadata or {}).get("calibration") or {}).get("method")
        if self.active_variant == "calibrated" and method:
            return f"score_calibrated_{method}"
        return "score_raw"

    def labelled_scores(self, source: str) -> pd.DataFrame | None:
        """Stored out-of-fold (validation) or test predictions: Class, score, Time, Amount (+ the other score)."""
        name = {SOURCE_VALIDATION: "oof_selected.csv", SOURCE_TEST: "test_selected.csv"}[source]
        df = self.csv(name, "predictions")
        if df is None:
            return None
        col = self.score_column()
        if col not in df.columns:
            return None
        return df.rename(columns={col: "score"})


def load_artifact_set(root: Path | str, *, allow_version_mismatch: bool = False) -> ArtifactSet:
    """Load metadata and model; failures are recorded (not raised) so the UI can explain them."""
    root = Path(root)
    aset = ArtifactSet(root=root, paths=config.ArtifactPaths(root))
    try:
        aset.metadata = read_metadata(aset.paths.model_dir)
        aset.model = load_model(aset.paths.model_dir, allow_version_mismatch=allow_version_mismatch)
    except (ArtifactError, ValueError) as exc:
        aset.error = str(exc)
    return aset


@dataclass
class Upload:
    name: str
    frame: pd.DataFrame
    validation: ValidationResult


def labelled_scores_from_upload(upload: Upload, model: LoadedModel) -> pd.DataFrame:
    """Score a *valid, labelled* upload; returns its feature columns plus Class, score and nothing else."""
    if not upload.validation.ok or not upload.validation.has_target:
        raise ValueError("The upload must be valid and contain the 'Class' column.")
    features = prepare_features(upload.frame)
    out = features.copy()
    out[config.TARGET] = prepare_target(upload.frame).to_numpy()
    out["score"] = model.predict_scores(features)
    return out


def validate_upload(name: str, frame: pd.DataFrame) -> Upload:
    return Upload(name=name, frame=frame, validation=validate_frame(frame))
