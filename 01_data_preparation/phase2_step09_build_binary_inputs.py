"""
Step 09: build fixed-N binary inputs for CSF method calibration.

This converts weekly edge CSVs into compressed sparse adjacency matrices with
all 1,000 synthetic nodes retained, including isolates. It is deliberately
representation-only: method fitting scripts can consume these binary NPZ files
without re-reading the raw weighted edge CSVs.

Run from project root:
    python tools/run_with_repo_paths.py \
        01_data_preparation/phase2_step09_build_binary_inputs.py --split calibrate
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_v4_protocol as protocol


OUT_ROOT = protocol.PHASE2_ROOT / "binary_inputs"
TABLE_DIR = protocol.PHASE2_ROOT / "tables"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed-N binary sparse inputs.")
    parser.add_argument("--split", choices=["calibrate", "test", "all"], default="calibrate")
    parser.add_argument("--limit", type=int, default=None, help="Optional scenario limit for smoke tests.")
    return parser.parse_args()


def ensure_dirs() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    manifest = manifest.sort_values(["split", "condition_id", "seed_num", "scenario_id"]).reset_index(drop=True)
    if limit is not None:
        manifest = manifest.head(limit).copy()
    return manifest


def build_week_binary_arrays(edge_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    edges = pd.read_csv(edge_path, usecols=["week", "source", "target", "weight"])
    if edges.empty:
        raise RuntimeError(f"{edge_path} is empty")
    source = edges["source"].to_numpy(dtype=np.int64)
    target = edges["target"].to_numpy(dtype=np.int64)
    if source.min() < 0 or target.min() < 0 or source.max() >= protocol.N_NODES or target.max() >= protocol.N_NODES:
        raise RuntimeError(f"Node ID outside 0..{protocol.N_NODES - 1}: {edge_path}")
    if np.any(source == target):
        raise RuntimeError(f"Self-loop found: {edge_path}")
    lo = np.minimum(source, target)
    hi = np.maximum(source, target)
    pairs = np.unique(np.column_stack([lo, hi]), axis=0)
    return {
        "n_edges_raw": int(len(edges)),
        "n_edges_binary_undirected": int(len(pairs)),
        "nnz_symmetric": int(len(pairs) * 2),
        "n_nonisolated_nodes": int(np.unique(np.concatenate([source, target])).size),
        "raw_sha256": sha256_file(edge_path),
    }, {
        "source": pairs[:, 0].astype(np.int32),
        "target": pairs[:, 1].astype(np.int32),
        "n_nodes": np.array([protocol.N_NODES], dtype=np.int32),
        "week": np.array([int(edges["week"].iloc[0])], dtype=np.int32),
    }


def build_scenario(row: pd.Series) -> list[dict]:
    scenario_id = str(row["scenario_id"])
    split = str(row["split"])
    in_root = protocol.CASE_ROOT / split / "graphs"
    out_dir = OUT_ROOT / split / scenario_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for week in range(protocol.T_WEEKS):
        edge_path = in_root / f"{scenario_id}_week{week:02d}_edges.csv"
        if not edge_path.exists():
            raise FileNotFoundError(edge_path)
        stats, arrays = build_week_binary_arrays(edge_path)
        out_path = out_dir / f"{scenario_id}_week{week:02d}_binary_edges.npz"
        np.savez_compressed(out_path, **arrays)
        records.append(
            {
                "scenario_id": scenario_id,
                "condition_id": row["condition_id"],
                "split": split,
                "mu": row["mu"],
                "sparsity": row["sparsity"],
                "seed": row["seed"],
                "seed_num": row["seed_num"],
                "week": week,
                "n_nodes": protocol.N_NODES,
                "binary_input_path": str(out_path.relative_to(protocol.PROJECT_ROOT)),
                "binary_input_sha256": sha256_file(out_path),
                **stats,
            }
        )
    return records


def main() -> None:
    args = parse_args()
    ensure_dirs()
    manifest = load_manifest(args.split, args.limit)
    if args.split == "calibrate" and args.limit is None and len(manifest) != 126:
        raise RuntimeError(f"Expected 126 calibration scenarios, found {len(manifest)}")

    all_records: list[dict] = []
    for row in manifest.itertuples(index=False):
        all_records.extend(build_scenario(pd.Series(row._asdict())))

    audit = pd.DataFrame(all_records)
    split_label = args.split if args.split != "all" else "all"
    audit_path = TABLE_DIR / f"step09_binary_input_audit_{split_label}.csv"
    audit.to_csv(audit_path, index=False)

    summary = {
        "status": "PASS",
        "split": args.split,
        "n_scenarios": int(audit["scenario_id"].nunique()),
        "n_week_matrices": int(len(audit)),
        "n_nodes": protocol.N_NODES,
        "all_symmetric_nnz_even": bool((audit["nnz_symmetric"] % 2 == 0).all()),
        "min_nonisolated_nodes": int(audit["n_nonisolated_nodes"].min()),
        "max_nonisolated_nodes": int(audit["n_nonisolated_nodes"].max()),
        "audit_path": str(audit_path.relative_to(protocol.PROJECT_ROOT)),
    }
    summary_path = TABLE_DIR / f"step09_binary_input_summary_{split_label}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
