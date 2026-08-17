#!/usr/bin/env python3
"""Build real weekly product co-purchase graphs from dunnhumby raw zip files.

Input
-----
One or more dunnhumby "Let's Get Sort-of Real" zip files containing weekly
``transactions_*.csv`` files. The transaction rows must include:

    SHOP_WEEK, BASKET_ID, PROD_CODE_10

Output
------
``{scenario_id}_week00_edges.csv`` ... ``{scenario_id}_weekNN_edges.csv`` in
the requested output directory. Each file contains:

    source,target,weight

where source/target are 0-based integer node ids for the selected top
``PROD_CODE_10`` categories. Edge weights are basket-level cosine similarities:
co-occurrence count divided by the square root of the product of the two
category basket counts in that week. The dSBM binary feasibility runner only
uses source/target, but weights are retained for downstream real-data
diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


REQUIRED_COLUMNS = {
    "SHOP_WEEK",
    "BASKET_ID",
    "SPEND",
    "CUST_CODE",
    "PROD_CODE_10",
}
HIERARCHY_COLUMNS = ("PROD_CODE_20", "PROD_CODE_30", "PROD_CODE_40")


def iter_zip_paths(zip_dir: Path) -> list[Path]:
    zips = sorted(zip_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No .zip files found in {zip_dir}")
    return zips


def transaction_entries(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as zf:
        entries = [
            info.filename
            for info in zf.infolist()
            if Path(info.filename).name.startswith("transactions_")
            and info.filename.lower().endswith(".csv")
        ]
    return sorted(entries)


def all_transaction_sources(zip_paths: list[Path]) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for zip_path in zip_paths:
        for entry in transaction_entries(zip_path):
            out.append((zip_path, entry))
    if not out:
        raise FileNotFoundError("No transactions_*.csv entries found in zip files")
    return sorted(out, key=lambda x: (Path(x[1]).name, x[0].name))


def open_entry_reader(zip_path: Path, entry: str):
    zf = zipfile.ZipFile(zip_path)
    raw = zf.open(entry)
    text = (line.decode("utf-8-sig", errors="replace") for line in raw)
    return zf, raw, csv.DictReader(text)


def parse_spend(row: dict[str, str], source: str) -> Decimal:
    value = (row.get("SPEND") or "").strip()
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid SPEND value {value!r} in {source}") from exc


def count_prod_code_10(
    sources: list[tuple[Path, str]],
    max_weeks: int | None,
) -> tuple[Counter, dict[str, Counter], dict[str, int | float]]:
    counts: Counter[str] = Counter()
    hierarchy_counts: dict[str, Counter] = defaultdict(Counter)
    audit = {
        "raw_transaction_rows": 0,
        "included_transaction_rows": 0,
        "zero_spend_rows_removed": 0,
        "negative_spend_rows": 0,
        "missing_cust_code_rows": 0,
    }
    for i, (zip_path, entry) in enumerate(sources, start=1):
        if max_weeks is not None and i > max_weeks:
            break
        print(f"[count] {i}/{len(sources)} {zip_path.name}::{entry}", flush=True)
        zf, raw, reader = open_entry_reader(zip_path, entry)
        try:
            if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
                raise ValueError(f"Missing required columns in {zip_path.name}::{entry}: {reader.fieldnames}")
            for row in reader:
                audit["raw_transaction_rows"] += 1
                customer = (row.get("CUST_CODE") or "").strip()
                if not customer:
                    audit["missing_cust_code_rows"] += 1
                spend = parse_spend(row, f"{zip_path.name}::{entry}")
                if spend < 0:
                    audit["negative_spend_rows"] += 1
                    continue
                if spend == 0:
                    audit["zero_spend_rows_removed"] += 1
                    continue
                audit["included_transaction_rows"] += 1
                code = row.get("PROD_CODE_10", "")
                if code:
                    counts[code] += 1
                    hierarchy = tuple(row.get(column, "") for column in HIERARCHY_COLUMNS)
                    hierarchy_counts[code][hierarchy] += 1
        finally:
            raw.close()
            zf.close()
    raw_n = int(audit["raw_transaction_rows"])
    audit["zero_spend_row_share"] = (
        float(audit["zero_spend_rows_removed"]) / raw_n if raw_n else 0.0
    )
    return counts, hierarchy_counts, audit


def read_week_baskets(
    zip_path: Path,
    entry: str,
    node_map: dict[str, int],
) -> tuple[str, dict[str, set[int]], int, int, int, int]:
    baskets: dict[str, set[int]] = defaultdict(set)
    n_rows = 0
    n_kept_rows = 0
    n_zero_spend_rows = 0
    n_missing_cust_code_rows = 0
    week = ""
    zf, raw, reader = open_entry_reader(zip_path, entry)
    try:
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {zip_path.name}::{entry}: {reader.fieldnames}")
        for row in reader:
            n_rows += 1
            if not week:
                week = row.get("SHOP_WEEK", "")
            customer = (row.get("CUST_CODE") or "").strip()
            if not customer:
                # Retain anonymous/non-loyalty transactions. CUST_CODE is not
                # used in basket-level product co-purchase construction.
                n_missing_cust_code_rows += 1
            spend = parse_spend(row, f"{zip_path.name}::{entry}")
            if spend < 0:
                raise RuntimeError(f"Negative SPEND in {zip_path.name}::{entry}")
            if spend == 0:
                n_zero_spend_rows += 1
                continue
            node = node_map.get(row.get("PROD_CODE_10", ""))
            if node is None:
                continue
            basket_id = row.get("BASKET_ID", "")
            if not basket_id:
                continue
            baskets[basket_id].add(node)
            n_kept_rows += 1
    finally:
        raw.close()
        zf.close()
    if not week:
        week = Path(entry).stem.replace("transactions_", "")
    return (
        week,
        baskets,
        n_rows,
        n_kept_rows,
        n_zero_spend_rows,
        n_missing_cust_code_rows,
    )


def basket_edges(baskets: dict[str, set[int]]) -> tuple[dict[tuple[int, int], float], Counter[int]]:
    co_counts: Counter[tuple[int, int]] = Counter()
    node_counts: Counter[int] = Counter()
    for nodes in baskets.values():
        for node in nodes:
            node_counts[node] += 1
        if len(nodes) < 2:
            continue
        for a, b in itertools.combinations(sorted(nodes), 2):
            co_counts[(a, b)] += 1

    edges: dict[tuple[int, int], float] = {}
    for (a, b), co_count in co_counts.items():
        denom = math.sqrt(node_counts[a] * node_counts[b])
        edges[(a, b)] = co_count / denom if denom else 0.0
    return edges, node_counts


def write_edges(path: Path, edges: dict[tuple[int, int], float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "weight"])
        for (source, target), weight in sorted(edges.items()):
            writer.writerow([source, target, f"{weight:.12g}"])


def write_node_map(
    path: Path,
    hierarchy_path: Path,
    top_codes: list[tuple[str, int]],
    hierarchy_counts: dict[str, Counter],
) -> tuple[dict[str, int], list[dict]]:
    node_map = {code: i for i, (code, _) in enumerate(top_codes)}
    hierarchy_rows = []
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "node_id",
                "PROD_CODE_10",
                "PROD_CODE_20",
                "PROD_CODE_30",
                "PROD_CODE_40",
                "transaction_row_count",
                "hierarchy_variant_count",
                "hierarchy_consistency_share",
            ]
        )
        for node_id, (code, count) in enumerate(top_codes):
            variants = hierarchy_counts.get(code, Counter())
            if variants:
                hierarchy, hierarchy_n = sorted(
                    variants.items(),
                    key=lambda item: (-item[1], item[0]),
                )[0]
            else:
                hierarchy, hierarchy_n = ("", "", ""), 0
            consistency = hierarchy_n / count if count else 0.0
            row = {
                "node_id": node_id,
                "PROD_CODE_10": code,
                "PROD_CODE_20": hierarchy[0],
                "PROD_CODE_30": hierarchy[1],
                "PROD_CODE_40": hierarchy[2],
                "transaction_row_count": count,
                "hierarchy_variant_count": len(variants),
                "hierarchy_consistency_share": f"{consistency:.12g}",
            }
            hierarchy_rows.append(row)
            writer.writerow(list(row.values()))

    with hierarchy_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hierarchy_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hierarchy_rows)
    return node_map, hierarchy_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-dir", required=True, help="Directory containing dunnhumby full-part zip files")
    parser.add_argument("--output-dir", required=True, help="Output graph directory")
    parser.add_argument("--scenario-id", default="real_retail_250")
    parser.add_argument("--top-n", type=int, default=250)
    parser.add_argument("--max-weeks", type=int, default=117)
    parser.add_argument(
        "--expected-zero-spend-rows",
        type=int,
        default=1045,
        help="Frozen full-data audit count; use -1 only for a reduced smoke test.",
    )
    parser.add_argument("--report-dir", default="03_experiments/phase2_real_graphs/reports")
    args = parser.parse_args()

    started = time.time()
    zip_dir = Path(args.zip_dir)
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    zip_paths = iter_zip_paths(zip_dir)
    sources = all_transaction_sources(zip_paths)
    if args.max_weeks is not None:
        sources = sources[: args.max_weeks]

    print(f"zip files: {len(zip_paths)}")
    print(f"transaction week files selected: {len(sources)}")

    counts, hierarchy_counts, preprocessing_audit = count_prod_code_10(
        sources,
        max_weeks=None,
    )
    if preprocessing_audit["negative_spend_rows"] != 0:
        raise RuntimeError(
            "Frozen preprocessing gate failed: negative SPEND rows found: "
            f"{preprocessing_audit['negative_spend_rows']}"
        )
    if (
        args.expected_zero_spend_rows >= 0
        and preprocessing_audit["zero_spend_rows_removed"]
        != args.expected_zero_spend_rows
    ):
        raise RuntimeError(
            "Frozen preprocessing gate failed: expected "
            f"{args.expected_zero_spend_rows} SPEND=0 rows, found "
            f"{preprocessing_audit['zero_spend_rows_removed']}"
        )
    top_codes = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )[: args.top_n]
    if len(top_codes) < args.top_n:
        raise RuntimeError(f"Only found {len(top_codes)} PROD_CODE_10 values, requested top {args.top_n}")

    node_map_path = output_dir / f"{args.scenario_id}_node_map.csv"
    hierarchy_path = output_dir / f"{args.scenario_id}_product_hierarchy.csv"
    node_map, hierarchy_rows = write_node_map(
        node_map_path,
        hierarchy_path,
        top_codes,
        hierarchy_counts,
    )

    week_rows = []
    for week_index, (zip_path, entry) in enumerate(sources):
        print(f"[edges] week_index={week_index:03d} {zip_path.name}::{entry}", flush=True)
        (
            shop_week,
            baskets,
            n_rows,
            n_kept_rows,
            n_zero_spend_rows,
            n_missing_cust_code_rows,
        ) = read_week_baskets(zip_path, entry, node_map)
        edges, node_counts = basket_edges(baskets)
        edge_path = output_dir / f"{args.scenario_id}_week{week_index:02d}_edges.csv"
        write_edges(edge_path, edges)
        weights = list(edges.values())
        week_rows.append(
            {
                "week_index": week_index,
                "shop_week": shop_week,
                "zip_file": zip_path.name,
                "entry": entry,
                "transaction_rows": n_rows,
                "zero_spend_rows_removed": n_zero_spend_rows,
                "missing_cust_code_rows_retained": n_missing_cust_code_rows,
                "kept_rows_top_nodes": n_kept_rows,
                "baskets_with_top_nodes": len(baskets),
                "nodes_with_top_baskets": len(node_counts),
                "edges": len(edges),
                "weight_type": "basket_cosine",
                "weight_min": min(weights) if weights else 0.0,
                "weight_mean": sum(weights) / len(weights) if weights else 0.0,
                "weight_max": max(weights) if weights else 0.0,
                "edge_path": str(edge_path),
            }
        )

    weekly_zero_total = sum(
        int(row["zero_spend_rows_removed"]) for row in week_rows
    )
    weekly_missing_cust_total = sum(
        int(row["missing_cust_code_rows_retained"]) for row in week_rows
    )
    if weekly_zero_total != int(
        preprocessing_audit["zero_spend_rows_removed"]
    ):
        raise RuntimeError(
            "Weekly zero-SPEND total does not match preprocessing audit: "
            f"{weekly_zero_total} != "
            f"{preprocessing_audit['zero_spend_rows_removed']}"
        )
    if weekly_missing_cust_total != int(
        preprocessing_audit["missing_cust_code_rows"]
    ):
        raise RuntimeError(
            "Weekly missing-CUST_CODE total does not match preprocessing "
            f"audit: {weekly_missing_cust_total} != "
            f"{preprocessing_audit['missing_cust_code_rows']}"
        )

    week_summary_path = output_dir / f"{args.scenario_id}_week_summary.csv"
    with week_summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(week_rows[0].keys()))
        writer.writeheader()
        writer.writerows(week_rows)

    report = {
        "status": "PASS",
        "scenario_id": args.scenario_id,
        "zip_dir": str(zip_dir),
        "output_dir": str(output_dir),
        "n_zip_files": len(zip_paths),
        "n_weeks": len(sources),
        "top_n": args.top_n,
        "edge_weight_type": "basket_cosine",
        "edge_weight_formula": "co_count / sqrt(category_i_basket_count * category_j_basket_count)",
        "preprocessing_rule": (
            "remove SPEND=0; fail on SPEND<0; retain and disclose "
            "missing CUST_CODE because it is unused in basket-level "
            "product co-purchase construction"
        ),
        "missing_cust_code_policy": "retained_not_used_in_graph_construction",
        "preprocessing_audit": preprocessing_audit,
        "expected_zero_spend_rows": args.expected_zero_spend_rows,
        "weekly_zero_spend_crosscheck": weekly_zero_total,
        "weekly_missing_cust_code_crosscheck": weekly_missing_cust_total,
        "node_map_path": str(node_map_path),
        "product_hierarchy_path": str(hierarchy_path),
        "n_nodes_with_multiple_hierarchy_variants": sum(
            int(row["hierarchy_variant_count"] > 1) for row in hierarchy_rows
        ),
        "min_hierarchy_consistency_share": min(
            float(row["hierarchy_consistency_share"]) for row in hierarchy_rows
        ),
        "week_summary_path": str(week_summary_path),
        "first_edge_file": str(output_dir / f"{args.scenario_id}_week00_edges.csv"),
        "last_edge_file": str(output_dir / f"{args.scenario_id}_week{len(sources)-1:02d}_edges.csv"),
        "runtime_seconds": time.time() - started,
    }
    report_path = report_dir / f"{args.scenario_id}_real_weekly_graph_build_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
