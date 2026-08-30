#!/usr/bin/env python3
"""Build and audit fixed-N weighted inputs for the synthetic sensitivity track.

Synthetic weights are copied from the planted benchmark edge CSVs. They are
not cosine transformed; cosine weighting is reserved for the real-data track.
The builder also verifies that weighted and binary inputs share exactly the
same undirected topology.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_v4_protocol as protocol


OUT_ROOT = protocol.PHASE2_ROOT / "weighted_inputs"
TABLE_DIR = protocol.PHASE2_ROOT / "tables"
BINARY_ROOT = protocol.PHASE2_ROOT / "binary_inputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed-N weighted synthetic inputs.")
    parser.add_argument("--split", choices=["calibrate", "test", "all"], default="calibrate")
    parser.add_argument("--limit", type=int, default=None, help="Optional scenario limit for smoke tests.")
    parser.add_argument(
        "--allow-missing-binary-parity",
        action="store_true",
        help="Do not fail when the corresponding binary NPZ is absent.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(split: str, limit: int | None) -> pd.DataFrame:
    manifest_path = protocol.DATA_DIR / "scenario_manifest_v4.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing scenario manifest: {manifest_path}. Run "
            "01_data_preparation/phase2_step01_protocol_manifest.py first."
        )
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest["status"].eq("PASS")].copy()
    if split != "all":
        manifest = manifest[manifest["split"].eq(split)].copy()
    manifest = manifest.sort_values(
        ["split", "condition_id", "seed_num", "scenario_id"]
    ).reset_index(drop=True)
    if limit is not None:
        manifest = manifest.head(limit).copy()
    return manifest


def load_truth(split: str, scenario_id: str) -> pd.DataFrame:
    path = protocol.CASE_ROOT / split / "ground_truth" / f"{scenario_id}_node_labels.csv"
    truth = pd.read_csv(path, usecols=["week", "node_id", "true_community"])
    truth["week"] = truth["week"].astype(int)
    truth["node_id"] = truth["node_id"].astype(int)
    if len(truth) != protocol.N_NODES * protocol.T_WEEKS:
        raise RuntimeError(f"Unexpected node-label row count in {path}: {len(truth)}")
    return truth


def binary_npz_path(split: str, scenario_id: str, week: int) -> Path:
    return (
        BINARY_ROOT
        / split
        / scenario_id
        / f"{scenario_id}_week{week:02d}_binary_edges.npz"
    )


def canonical_pairs(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    lo = np.minimum(source, target)
    hi = np.maximum(source, target)
    return np.column_stack([lo, hi])


def verify_binary_parity(
    split: str,
    scenario_id: str,
    week: int,
    pairs: np.ndarray,
    allow_missing: bool,
) -> tuple[bool, str]:
    path = binary_npz_path(split, scenario_id, week)
    if not path.exists():
        if allow_missing:
            return False, "MISSING_ALLOWED"
        raise FileNotFoundError(f"Binary topology parity input not found: {path}")
    with np.load(path) as binary:
        binary_pairs = canonical_pairs(
            binary["source"].astype(np.int64), binary["target"].astype(np.int64)
        )
    lhs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    rhs = binary_pairs[np.lexsort((binary_pairs[:, 1], binary_pairs[:, 0]))]
    if lhs.shape != rhs.shape or not np.array_equal(lhs, rhs):
        raise RuntimeError(f"Weighted/binary topology mismatch: {scenario_id} week {week}")
    return True, sha256_file(path)


def build_week(
    row: pd.Series,
    week: int,
    truth: pd.DataFrame,
    allow_missing_binary: bool,
) -> dict:
    scenario_id = str(row["scenario_id"])
    split = str(row["split"])
    edge_path = (
        protocol.CASE_ROOT
        / split
        / "graphs"
        / f"{scenario_id}_week{week:02d}_edges.csv"
    )
    edges = pd.read_csv(edge_path, usecols=["week", "source", "target", "weight"])
    if edges.empty:
        raise RuntimeError(f"Empty edge file: {edge_path}")
    if not edges["week"].astype(int).eq(week).all():
        raise RuntimeError(f"Week column mismatch in {edge_path}")

    source = edges["source"].to_numpy(dtype=np.int64)
    target = edges["target"].to_numpy(dtype=np.int64)
    weight = edges["weight"].to_numpy(dtype=np.float64)
    if source.min() < 0 or target.min() < 0 or source.max() >= protocol.N_NODES or target.max() >= protocol.N_NODES:
        raise RuntimeError(f"Node ID outside 0..{protocol.N_NODES - 1}: {edge_path}")
    if np.any(source == target):
        raise RuntimeError(f"Self-loop found: {edge_path}")
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise RuntimeError(f"Non-finite or non-positive weight found: {edge_path}")

    pairs = canonical_pairs(source, target)
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise RuntimeError(f"Duplicate undirected edge found: {edge_path}")

    week_truth = truth[truth["week"].eq(week)].set_index("node_id")["true_community"]
    if len(week_truth) != protocol.N_NODES:
        raise RuntimeError(f"Incomplete truth labels: {scenario_id} week {week}")
    same = week_truth.loc[source].to_numpy() == week_truth.loc[target].to_numpy()
    intra_ok = bool(((weight[same] >= 0.6) & (weight[same] <= 1.0)).all())
    inter_ok = bool(((weight[~same] >= 0.05) & (weight[~same] <= 0.35)).all())
    if not intra_ok or not inter_ok:
        raise RuntimeError(
            f"Planted weight-range validation failed: {scenario_id} week {week}; "
            f"intra_ok={intra_ok}, inter_ok={inter_ok}"
        )

    parity_pass, binary_sha = verify_binary_parity(
        split, scenario_id, week, pairs, allow_missing_binary
    )
    out_dir = OUT_ROOT / split / scenario_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario_id}_week{week:02d}_weighted_edges.npz"
    np.savez_compressed(
        out_path,
        source=pairs[:, 0].astype(np.int32),
        target=pairs[:, 1].astype(np.int32),
        weight=weight.astype(np.float64),
        n_nodes=np.array([protocol.N_NODES], dtype=np.int32),
        week=np.array([week], dtype=np.int32),
    )

    return {
        "scenario_id": scenario_id,
        "condition_id": row["condition_id"],
        "split": split,
        "mu": row["mu"],
        "sparsity": row["sparsity"],
        "seed": row["seed"],
        "seed_num": int(row["seed_num"]),
        "week": week,
        "n_nodes": protocol.N_NODES,
        "n_edges": int(len(edges)),
        "n_nonisolated_nodes": int(np.unique(np.concatenate([source, target])).size),
        "min_weight": float(weight.min()),
        "median_weight": float(np.median(weight)),
        "mean_weight": float(weight.mean()),
        "max_weight": float(weight.max()),
        "n_intra_edges": int(same.sum()),
        "n_inter_edges": int((~same).sum()),
        "intra_weight_range_pass": intra_ok,
        "inter_weight_range_pass": inter_ok,
        "binary_topology_parity_pass": parity_pass,
        "source_edge_path": str(edge_path.relative_to(protocol.PROJECT_ROOT)),
        "source_edge_sha256": sha256_file(edge_path),
        "binary_input_sha256": binary_sha,
        "weighted_input_path": str(out_path.relative_to(protocol.PROJECT_ROOT)),
        "weighted_input_sha256": sha256_file(out_path),
        "overall_status": "PASS",
    }


def main() -> None:
    args = parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.split, args.limit)
    expected_scenarios = {"calibrate": 126, "test": 54, "all": 180}[args.split]
    if args.limit is None and len(manifest) != expected_scenarios:
        raise RuntimeError(
            f"Expected {expected_scenarios} {args.split} scenarios, found {len(manifest)}"
        )

    records: list[dict] = []
    for row in manifest.itertuples(index=False):
        row_series = pd.Series(row._asdict())
        truth = load_truth(str(row.split), str(row.scenario_id))
        for week in range(protocol.T_WEEKS):
            records.append(
                build_week(
                    row_series,
                    week,
                    truth,
                    allow_missing_binary=args.allow_missing_binary_parity,
                )
            )

    audit = pd.DataFrame(records)
    label = args.split if args.limit is None else f"{args.split}_smoke_limit{args.limit}"
    audit_path = TABLE_DIR / f"step13_weighted_input_audit_{label}.csv"
    audit.to_csv(audit_path, index=False)
    expected_weeks = len(manifest) * protocol.T_WEEKS
    full_gate = (
        len(audit) == expected_weeks
        and audit["overall_status"].eq("PASS").all()
        and audit["intra_weight_range_pass"].all()
        and audit["inter_weight_range_pass"].all()
        and (
            args.allow_missing_binary_parity
            or audit["binary_topology_parity_pass"].all()
        )
    )
    report = {
        "status": "PASS" if full_gate else "FAIL",
        "stage": "synthetic_weighted_input_build_qc",
        "split": args.split,
        "weight_semantics": "original_planted_uniform_weights_not_cosine",
        "n_scenarios": int(audit["scenario_id"].nunique()),
        "n_week_inputs": int(len(audit)),
        "expected_week_inputs": int(expected_weeks),
        "n_nodes": protocol.N_NODES,
        "all_positive_finite": bool((audit["min_weight"] > 0).all()),
        "all_planted_ranges_pass": bool(
            audit["intra_weight_range_pass"].all()
            and audit["inter_weight_range_pass"].all()
        ),
        "all_binary_topology_parity_pass": bool(
            audit["binary_topology_parity_pass"].all()
        ),
        "audit_path": str(audit_path.relative_to(protocol.PROJECT_ROOT)),
    }
    report_path = TABLE_DIR / f"step13_weighted_input_summary_{label}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
