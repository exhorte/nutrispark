"""Loading, validating, profiling and splitting transaction data.

Two kinds of files are distinguished and never guessed from column position:

* a *labelled* file contains the ``Class`` column (training, validation, error analysis);
* an *unlabelled* file does not; it can only be scored, never evaluated.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


class DataValidationError(ValueError):
    """Raised when a frame cannot be used; ``problems`` lists every issue found."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class ValidationResult:
    """Outcome of validating a frame against the FraudLens schema."""

    n_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    has_target: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise DataValidationError(self.errors)


# --- Reading ---------------------------------------------------------------------------
def read_csv(source: str | Path | BinaryIO | io.StringIO) -> pd.DataFrame:
    """Read a comma-separated file, turning common failures into :class:`DataValidationError`."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(["The file is empty (no header, no rows)."]) from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError([f"The file is not a valid CSV: {exc}"]) from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(["The file is not UTF-8 text; export it as a UTF-8 CSV."]) from exc
    if df.shape[1] == 1 and ";" in str(df.columns[0]):
        raise DataValidationError(
            ["The file looks semicolon-separated; FraudLens expects a comma-separated CSV."]
        )
    return df


# --- Validation ------------------------------------------------------------------------
def _numeric_problems(df: pd.DataFrame, columns: list[str]) -> list[str]:
    problems: list[str] = []
    for col in columns:
        raw = df[col]
        numeric = pd.to_numeric(raw, errors="coerce")
        n_nan_raw = int(raw.isna().sum())
        n_bad = int(numeric.isna().sum()) - n_nan_raw
        if n_bad > 0:
            problems.append(f"Column '{col}' has {n_bad} non-numeric value(s).")
        if n_nan_raw > 0:
            problems.append(f"Column '{col}' has {n_nan_raw} missing value(s).")
        n_inf = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
        if n_inf > 0:
            problems.append(f"Column '{col}' has {n_inf} infinite value(s).")
    return problems


def validate_frame(df: pd.DataFrame, *, require_target: bool = False) -> ValidationResult:
    """Check ``df`` against the schema without modifying it or raising.

    Rules (documented in docs/METHODOLOGY.md):
    * all of ``config.FEATURES`` must be present, matched **by name** (order is irrelevant);
    * every used column must be numeric, finite and without missing values;
    * ``Class``, when present, must contain only 0/1; ``require_target=True`` makes it mandatory;
    * extra columns are allowed, are reported, and are never used by the model;
    * columns that FraudLens appends on export may not already exist (no silent overwrite).
    """
    res = ValidationResult(n_rows=len(df))
    if df.shape[1] == 0 or len(df) == 0:
        res.errors.append("The file contains no data rows.")
        return res

    columns = list(df.columns)
    missing = [c for c in config.FEATURES if c not in columns]
    if missing:
        res.errors.append(f"Missing required column(s): {', '.join(missing)}.")

    res.has_target = config.TARGET in columns
    if require_target and not res.has_target:
        res.errors.append(f"The target column '{config.TARGET}' is required for this operation.")

    reserved = [c for c in config.OUTPUT_COLUMNS if c in columns]
    if reserved:
        res.errors.append(
            "Column(s) reserved for FraudLens output already exist: "
            f"{', '.join(reserved)}. Remove or rename them; the original data is never overwritten."
        )

    used = [c for c in config.FEATURES if c in columns]
    res.errors.extend(_numeric_problems(df, used))

    if res.has_target:
        target = pd.to_numeric(df[config.TARGET], errors="coerce")
        bad = target.isna() | ~target.isin([0, 1])
        if bad.any():
            res.errors.append(
                f"Column '{config.TARGET}' must contain only 0 or 1 ({int(bad.sum())} invalid value(s))."
            )

    res.extra_columns = [c for c in columns if c not in config.FEATURES and c != config.TARGET]
    if res.extra_columns:
        shown = ", ".join(map(str, res.extra_columns[:8])) + ("…" if len(res.extra_columns) > 8 else "")
        res.warnings.append(
            f"{len(res.extra_columns)} extra column(s) ignored by the model (kept untouched in exports): {shown}."
        )
    if used == config.FEATURES and [c for c in columns if c in config.FEATURES] != config.FEATURES:
        res.warnings.append("Columns are in a different order than the training schema; they are matched by name.")
    if "Amount" in used and (pd.to_numeric(df["Amount"], errors="coerce") < 0).any():
        res.warnings.append("Column 'Amount' contains negative values (unexpected for this dataset).")
    if "Time" in used and (pd.to_numeric(df["Time"], errors="coerce") < 0).any():
        res.warnings.append("Column 'Time' contains negative values (unexpected for this dataset).")
    return res


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input: schema columns, in schema order, as float64 (validated frames only)."""
    return df.loc[:, config.FEATURES].apply(pd.to_numeric).astype("float64")


def prepare_target(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df[config.TARGET]).astype("int64")


# --- Training data ---------------------------------------------------------------------
def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class LoadedData:
    frame: pd.DataFrame  # validated, de-duplicated if requested; original row labels preserved
    n_rows_raw: int
    n_duplicates_removed: int
    source: str  # "file" | "synthetic"
    path: str | None = None
    sha256: str | None = None


def load_training_frame(
    source: str | Path | pd.DataFrame,
    *,
    drop_duplicates: bool = config.DROP_DUPLICATES,
    origin: str = "file",
) -> LoadedData:
    """Load and validate a labelled dataset. Duplicates are removed here, *before* any split."""
    path: str | None = None
    sha: str | None = None
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        path = str(source)
        if not Path(path).exists():
            raise DataValidationError([f"Data file not found: {path}. See docs/DATA_CARD.md to obtain it."])
        df = read_csv(path)
        sha = file_sha256(path)
    validate_frame(df, require_target=True).raise_if_invalid()
    n_raw = len(df)
    n_dup = 0
    if drop_duplicates:
        kept = df.drop_duplicates()
        n_dup = n_raw - len(kept)
        df = kept
    return LoadedData(df, n_raw, n_dup, origin, path, sha)


# --- Profile ---------------------------------------------------------------------------
def profile_frame(df: pd.DataFrame) -> dict:
    """Descriptive statistics used by the Data Explorer and the data card (labelled or not)."""
    out: dict = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "missing_per_column": {str(c): int(v) for c, v in df.isna().sum().items() if v},
        "n_missing_total": int(df.isna().sum().sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
    }
    if config.TARGET in df.columns:
        y = pd.to_numeric(df[config.TARGET], errors="coerce")
        n_pos = int((y == 1).sum())
        out.update(
            n_fraud=n_pos,
            n_legitimate=int((y == 0).sum()),
            fraud_rate=float(n_pos / len(df)) if len(df) else float("nan"),
        )
    for col in ("Amount", "Time"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            out[f"{col.lower()}_stats"] = {
                k: (float(v) if pd.notna(v) else None)
                for k, v in s.describe(percentiles=[0.25, 0.5, 0.75, 0.99]).items()
            }
    if config.TARGET in df.columns and "Amount" in df.columns:
        amt = pd.to_numeric(df["Amount"], errors="coerce")
        y = pd.to_numeric(df[config.TARGET], errors="coerce")
        out["amount_median_by_class"] = {
            "legitimate": float(amt[y == 0].median()) if (y == 0).any() else None,
            "fraud": float(amt[y == 1].median()) if (y == 1).any() else None,
        }
    return out


# --- Splitting -------------------------------------------------------------------------
@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    def summary(self) -> dict:
        return {
            "n_train": int(len(self.y_train)),
            "n_test": int(len(self.y_test)),
            "n_fraud_train": int(self.y_train.sum()),
            "n_fraud_test": int(self.y_test.sum()),
            "fraud_rate_train": float(self.y_train.mean()),
            "fraud_rate_test": float(self.y_test.mean()),
        }


def split_train_test(
    frame: pd.DataFrame,
    *,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Split:
    """Stratified train/test split preserving the natural class distribution in both parts."""
    validate_frame(frame, require_target=True).raise_if_invalid()
    X, y = prepare_features(frame), prepare_target(frame)
    if y.nunique() < 2:
        raise DataValidationError(["The target contains a single class; nothing to learn or evaluate."])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    too_few = [
        f"{name} has only {int(part.sum())} fraud(s)"
        for name, part in (("train", y_tr), ("test", y_te))
        if part.sum() < config.MIN_POSITIVES_PER_PARTITION
    ]
    if too_few:
        raise DataValidationError(
            [f"Not enough frauds for a reliable protocol: {'; '.join(too_few)} "
             f"(minimum {config.MIN_POSITIVES_PER_PARTITION})."]
        )
    return Split(X_tr, X_te, y_tr, y_te)
