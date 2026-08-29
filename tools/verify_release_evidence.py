#!/usr/bin/env python3
"""Verify packaged aggregate evidence and exact reference-table exports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify packaged evidence hashes and compare candidate table outputs "
            "with the frozen reference exports."
        )
    )
    parser.add_argument(
        "--actual-root",
        type=Path,
        default=None,
        help=(
            "Directory containing newly generated candidate CSV outputs. If omitted, "
            "the packaged 05_reference_outputs directory is used as an integrity "
            "self-check; that default does not demonstrate an independent refit."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    coverage = root / "manifests" / "core_claim_coverage.csv"
    failures = 0
    checks = 0
    with coverage.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            checks += 1
            path = root / row["source_file"]
            if not path.is_file():
                print(f"FAIL: {row['report_items']} | missing {path}")
                failures += 1
                continue
            observed = digest(path)
            if observed != row["sha256"].lower():
                print(f"FAIL: {row['report_items']} | SHA-256 {observed}")
                failures += 1
            else:
                print(f"PASS: {row['report_items']} | SHA-256 {observed}")

    actual_root = args.actual_root or (root / "05_reference_outputs")
    if args.actual_root is None:
        print(
            "MODE: packaged-reference self-check; this validates release integrity, "
            "not an independent reproduction."
        )
    else:
        print(f"MODE: candidate-output comparison | actual root: {actual_root}")

    command = [
        sys.executable,
        str(root / "tools" / "verify_reference_outputs.py"),
        "--actual-root",
        str(actual_root),
    ]
    result = subprocess.run(command, cwd=root, check=False)
    failures += int(result.returncode != 0)
    print(f"Coverage hashes: {checks}; combined failure groups: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
