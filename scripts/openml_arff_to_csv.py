"""Convert the OpenML 'creditcard' ARFF file (data id 1597) to the CSV layout FraudLens expects.

Usage (run from outside the download folder, on a file you downloaded yourself):

    python -I scripts/openml_arff_to_csv.py <creditcard.arff> data/raw/creditcard.csv

The script only parses text. It refuses to overwrite an existing output file, checks the ARFF header
against the expected 31 columns and fails on any unexpected value instead of guessing.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

EXPECTED = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


def read_arff_header(path: Path) -> tuple[list[str], int]:
    """Return (attribute names, number of lines before the first data row)."""
    names: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if stripped.lower().startswith("@attribute"):
                names.append(stripped.split()[1])
            elif stripped.lower() == "@data":
                return names, line_number
    raise ValueError("No '@data' section found: this does not look like an ARFF file.")


def convert(src: Path, dst: Path) -> pd.DataFrame:
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; remove it yourself if you really want to replace it.")
    names, header_lines = read_arff_header(src)
    if names != EXPECTED:
        raise ValueError(f"Unexpected ARFF columns: {names}")
    frame = pd.read_csv(src, skiprows=header_lines, header=None, names=names, quotechar="'", skipinitialspace=True,
                        dtype={**{c: "float64" for c in names[:-1]}, "Class": "string"})
    labels = frame["Class"].str.strip()
    unexpected = sorted(set(labels.dropna().unique()) - {"0", "1"})
    if unexpected or labels.isna().any():
        raise ValueError(f"Unexpected Class values: {unexpected} (missing: {int(labels.isna().sum())})")
    frame["Class"] = labels.astype("int64")
    if frame.drop(columns="Class").isna().any().any():
        raise ValueError("Missing numeric values found in the ARFF data section.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dst, index=False)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path, help="creditcard.arff downloaded from OpenML")
    parser.add_argument("dst", type=Path, help="CSV file to create (must not exist)")
    args = parser.parse_args(argv)
    frame = convert(args.src, args.dst)
    digest = hashlib.sha256(args.dst.read_bytes()).hexdigest()
    print(f"rows={len(frame)} columns={frame.shape[1]} frauds={int(frame['Class'].sum())}")
    print(f"wrote {args.dst} sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
