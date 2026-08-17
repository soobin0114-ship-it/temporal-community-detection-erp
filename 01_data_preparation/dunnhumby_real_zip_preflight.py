#!/usr/bin/env python3
"""Audit the nine dunnhumby Full-Part ZIP files without extracting them."""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


REQUIRED_COLUMNS = {
    "SHOP_WEEK",
    "BASKET_ID",
    "SPEND",
    "CUST_CODE",
    "PROD_CODE_10",
    "PROD_CODE_20",
    "PROD_CODE_30",
    "PROD_CODE_40",
}
PART_RE = re.compile(r"Full-Part-(\d+)-of-9", re.I)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-dir", required=True)
    parser.add_argument(
        "--report-dir",
        default="03_experiments/phase2_real_graphs/reports",
    )
    parser.add_argument("--expected-parts", type=int, default=9)
    parser.add_argument("--expected-weeks", type=int, default=117)
    args = parser.parse_args()

    zip_dir = Path(args.zip_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    zip_paths = sorted(zip_dir.glob("*Full-Part-*-of-9*.zip"))

    part_rows = []
    all_week_names = []
    all_headers_ok = True
    part_numbers = []
    for zip_path in zip_paths:
        match = PART_RE.search(zip_path.name)
        part_number = int(match.group(1)) if match else None
        if part_number is not None:
            part_numbers.append(part_number)
        with zipfile.ZipFile(zip_path) as zf:
            entries = sorted(
                info.filename
                for info in zf.infolist()
                if Path(info.filename).name.startswith("transactions_")
                and info.filename.lower().endswith(".csv")
            )
            if not entries:
                header = []
            else:
                with zf.open(entries[0]) as raw:
                    first_line = raw.readline().decode("utf-8-sig", errors="replace")
                header = next(csv.reader([first_line]))
            headers_ok = REQUIRED_COLUMNS.issubset(header)
            all_headers_ok = all_headers_ok and headers_ok
            week_names = [Path(entry).name for entry in entries]
            all_week_names.extend(week_names)
            part_rows.append(
                {
                    "part": part_number,
                    "zip_file": zip_path.name,
                    "zip_bytes": zip_path.stat().st_size,
                    "n_transaction_entries": len(entries),
                    "first_week_file": week_names[0] if week_names else "",
                    "last_week_file": week_names[-1] if week_names else "",
                    "required_headers_ok": headers_ok,
                }
            )

    week_counts = Counter(all_week_names)
    duplicated = sorted(name for name, count in week_counts.items() if count > 1)
    status = "PASS"
    failures = []
    if len(zip_paths) != args.expected_parts:
        status = "FAIL"
        failures.append(f"expected {args.expected_parts} ZIP files, found {len(zip_paths)}")
    if sorted(part_numbers) != list(range(1, args.expected_parts + 1)):
        status = "FAIL"
        failures.append(f"part numbers are not 1..{args.expected_parts}: {sorted(part_numbers)}")
    if len(week_counts) != args.expected_weeks:
        status = "FAIL"
        failures.append(f"expected {args.expected_weeks} unique weeks, found {len(week_counts)}")
    if duplicated:
        status = "FAIL"
        failures.append(f"duplicate transaction week files: {duplicated[:10]}")
    if not all_headers_ok:
        status = "FAIL"
        failures.append("one or more ZIP parts are missing required hierarchy columns")

    table_path = report_dir / "dunnhumby_full_part_inventory.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(part_rows[0].keys()))
        writer.writeheader()
        writer.writerows(part_rows)

    report = {
        "status": status,
        "zip_dir": str(zip_dir),
        "n_zip_files": len(zip_paths),
        "part_numbers": sorted(part_numbers),
        "n_transaction_entries": len(all_week_names),
        "n_unique_transaction_weeks": len(week_counts),
        "duplicate_week_files": duplicated,
        "required_columns": sorted(REQUIRED_COLUMNS),
        "all_required_headers_ok": all_headers_ok,
        "inventory_csv": str(table_path),
        "failures": failures,
    }
    report_path = report_dir / "dunnhumby_zip_preflight_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
