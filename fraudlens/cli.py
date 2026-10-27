"""Command-line entry point: ``python -m fraudlens <train|profile|score> ...``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config
from .data import DataValidationError, profile_frame, read_csv
from .persistence import ArtifactError, load_model
from .pipelines import MODELS
from .runner import RunOptions, run_protocol
from .scoring import export_metadata, export_metadata_bytes, score_frame, to_csv_bytes


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fraudlens", description="FraudLens experiment and scoring CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Run the full experiment protocol and save the model and reports.")
    t.add_argument("--data", type=Path, default=None, help=f"Path to creditcard.csv (default: {config.DEFAULT_DATA_PATH}).")
    t.add_argument("--synthetic", action="store_true",
                   help="Use randomly generated demo data instead of the real dataset. Writes to build/synthetic.")
    t.add_argument("--synthetic-rows", type=int, default=6000)
    t.add_argument("--profile", choices=sorted(config.PROFILES), default=None,
                   help="Compute budget. 'full' = reference protocol (default for real data); "
                        "'smoke' = tiny models, default for --synthetic.")
    t.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    t.add_argument("--include-combined", action="store_true",
                   help="Also run the explicit SMOTE + class-weights experiment (reported, never auto-selected).")
    t.add_argument("--calibration", nargs="+", choices=["sigmoid", "isotonic"], default=["sigmoid"],
                   help="Calibration methods to study (isotonic is skipped when frauds are too few).")
    t.add_argument("--skip-calibration", action="store_true")
    t.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    t.add_argument("--out-root", type=Path, default=None,
                   help="Write model/ and reports/ under this folder (default: repo root, or build/synthetic).")

    d = sub.add_parser("profile", help="Print a data profile for a CSV file.")
    d.add_argument("csv", type=Path)

    s = sub.add_parser("score", help="Score a CSV with the saved model.")
    s.add_argument("csv", type=Path)
    s.add_argument("--out", type=Path, required=True, help="Output CSV path.")
    s.add_argument("--threshold", type=float, default=None, help="Decision threshold (default: recommended).")
    s.add_argument("--artifacts-root", type=Path, default=None)
    return p


def _cmd_train(a: argparse.Namespace) -> int:
    profile = a.profile or ("smoke" if a.synthetic else "full")
    root = a.out_root or (config.SYNTHETIC_ROOT if a.synthetic else config.default_artifact_root())
    opts = RunOptions(
        data_path=a.data, synthetic=a.synthetic, synthetic_rows=a.synthetic_rows, profile=profile,
        models=tuple(a.models), include_combined=a.include_combined,
        calibration_methods=tuple(a.calibration), skip_calibration=a.skip_calibration,
        seed=a.seed, paths=config.ArtifactPaths(Path(root)),
    )
    run_protocol(opts)
    return 0


def _cmd_profile(a: argparse.Namespace) -> int:
    import json

    print(json.dumps(profile_frame(read_csv(a.csv)), indent=2))
    return 0


def _cmd_score(a: argparse.Namespace) -> int:
    root = a.artifacts_root or config.default_artifact_root()
    model = load_model(Path(root) / "model")
    threshold = a.threshold
    if threshold is None:
        rec = model.metadata["thresholds"][model.variant]
        threshold = rec[rec["recommended"]]["threshold"]
    scored = score_frame(read_csv(a.csv), model, threshold)
    a.out.write_bytes(to_csv_bytes(scored))
    meta_path = a.out.with_suffix(".meta.json")
    meta_path.write_bytes(export_metadata_bytes(export_metadata(scored, model, threshold)))
    print(f"Scored {len(scored)} rows -> {a.out} ({int(scored[config.OUT_FLAG].sum())} flagged at threshold {threshold:.4f}); "
          f"metadata -> {meta_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return {"train": _cmd_train, "profile": _cmd_profile, "score": _cmd_score}[args.command](args)
    except (DataValidationError, ArtifactError) as exc:
        problems = getattr(exc, "problems", [str(exc)])
        print("Error:", *problems, sep="\n  - ", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
