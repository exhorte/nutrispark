"""Scoring uploaded transactions and building the export.

The exported frame keeps every original column exactly as read (same order, same values) and
appends the output columns listed in ``config.OUTPUT_COLUMNS``. A score is a model output, not a
verdict: ``flagged`` means "at or above the active threshold".
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from . import config
from .data import DataValidationError, prepare_features, validate_frame
from .persistence import LoadedModel, utc_now


def validated_scores(df: pd.DataFrame, model: LoadedModel) -> np.ndarray:
    """Validate ``df`` and return one fraud score per row (raises :class:`DataValidationError` first)."""
    validate_frame(df).raise_if_invalid()
    scores = model.predict_scores(prepare_features(df))
    if not np.isfinite(scores).all():  # defensive: should be impossible after validation
        raise DataValidationError(["The model returned non-finite scores; the input was not scored."])
    return scores


def assemble_output(df: pd.DataFrame, scores: np.ndarray, model: LoadedModel, threshold: float) -> pd.DataFrame:
    """Original frame + score, score type, threshold, decision and model provenance. Never edits ``df``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1].")
    out = df.copy()
    out[config.OUT_SCORE] = scores
    out[config.OUT_SCORE_TYPE] = model.score_type
    out[config.OUT_THRESHOLD] = float(threshold)
    out[config.OUT_FLAG] = scores >= threshold
    out[config.OUT_MODEL_ID] = model.model_id
    out[config.OUT_MODEL_VERSION] = model.model_version
    return out


def score_frame(df: pd.DataFrame, model: LoadedModel, threshold: float) -> pd.DataFrame:
    """Validate ``df`` and return it with score, threshold, decision and model provenance appended.

    Raises :class:`DataValidationError` (with every problem listed) for unusable input; nothing is
    scored in that case.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1].")
    return assemble_output(df, validated_scores(df, model), model, threshold)


def to_csv_bytes(scored: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    scored.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def export_metadata(scored: pd.DataFrame, model: LoadedModel, threshold: float) -> dict:
    """Companion record describing how an export was produced."""
    synthetic = model.data_source == "synthetic"
    return {
        "generated_at_utc": utc_now(),
        "n_rows": int(len(scored)),
        "n_flagged": int(scored[config.OUT_FLAG].sum()),
        "threshold_used": float(threshold),
        "model_id": model.model_id,
        "model_version": model.model_version,
        "score_type": model.score_type,
        "model_trained_on": model.data_source,
        "library_versions": model.metadata.get("library_versions", {}),
        "notice": (
            "Scores are model outputs, not confirmed fraud. "
            + ("This model was trained on SYNTHETIC demo data and has no fraud-detection value. "
               if synthetic else "")
            + "Educational project, not validated for production decisions."
        ),
    }


def export_metadata_bytes(meta: dict) -> bytes:
    return (json.dumps(meta, indent=2) + "\n").encode("utf-8")
