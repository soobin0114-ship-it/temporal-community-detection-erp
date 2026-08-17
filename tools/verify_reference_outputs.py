#!/usr/bin/env python3
"""Compare candidate CSV outputs with the frozen reference CSVs.

Numeric cells use absolute tolerance. Text, row order, headers, and missing-value
placement must match exactly. This intentionally does not validate stochastic
distributions or refit models.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def parse_number(value: str) -> float | None:
    text = value.strip().replace(",", "")
    if text == "":
        return None
    if text.endswith("%"):
        text = text[:-1]
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def read_csv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def compare(reference: Path, actual: Path, tolerance: float) -> tuple[bool, str]:
    if not actual.exists():
        return False, f"missing actual file: {actual}"
    expected_rows = read_csv(reference)
    actual_rows = read_csv(actual)
    if len(expected_rows) != len(actual_rows):
        return False, f"row count differs: expected {len(expected_rows)}, actual {len(actual_rows)}"

    max_difference = 0.0
    for row_index, (expected_row, actual_row) in enumerate(zip(expected_rows, actual_rows), start=1):
        if len(expected_row) != len(actual_row):
            return False, f"column count differs at row {row_index}"
        for column_index, (expected, observed) in enumerate(zip(expected_row, actual_row), start=1):
            expected_number = parse_number(expected)
            actual_number = parse_number(observed)
            if expected_number is not None and actual_number is not None:
                difference = abs(expected_number - actual_number)
                max_difference = max(max_difference, difference)
                if difference > tolerance:
                    return False, (
                        f"numeric mismatch at row {row_index}, column {column_index}: "
                        f"expected {expected!r}, actual {observed!r}, diff {difference:g}, tol {tolerance:g}"
                    )
            elif expected != observed:
                return False, (
                    f"text mismatch at row {row_index}, column {column_index}: "
                    f"expected {expected!r}, actual {observed!r}"
                )
    return True, f"PASS (max numeric difference {max_difference:g})"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--actual-root",
        type=Path,
        required=True,
        help="Directory containing candidate files in the paths listed by actual_file",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests" / "reference_outputs.csv",
    )
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]

    failures = 0
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        for item in rows:
            reference = repository_root / item["reference_file"]
            actual = args.actual_root / item["actual_file"]
            tolerance = float(item["tolerance"])
            passed, detail = compare(reference, actual, tolerance)
            status = "PASS" if passed else "FAIL"
            print(f"{status}: {item['report_items']} | {actual} | {detail}")
            failures += 0 if passed else 1

    print(f"Summary: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

