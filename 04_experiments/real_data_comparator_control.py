#!/usr/bin/env python3
"""Fail-closed real-data Louvain/Mucha exploratory comparator control.

This pipeline derives a comparator v2 protocol lock from the immutable dSBM
real-data v1 lock.  It never overwrites the parent lock.  Real-data results are
descriptive robustness evidence only: there is no ground-truth scoring and no
confirmatory method-superiority claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(".")
GRAPH_DIR = Path(
    os.environ.get("ERP_REAL_GRAPH_DIR", "01_data/real/real_retail_250_graphs")
)
GRAPH_REPORT = Path(
    os.environ.get(
        "ERP_REAL_GRAPH_REPORT",
        "03_experiments/phase2_real_graphs/reports/"
        "real_retail_250_real_weekly_graph_build_report.json",
    )
)
SCENARIO_ID = "real_retail_250"
N_NODES = 250
T_WEEKS = 117

PARENT_ROOT = Path("03_experiments/phase2_dsbm_real_production")
PARENT_LOCK = PARENT_ROOT / "configs/locked_protocol_real.yaml"
EXPECTED_PARENT_LOCK_SHA256 = (
    "4fe688a307856c428b48d11c0e4b4c8e99545da74c25653a9e86b67d37d846bb"
)
DSBM_FINAL_REPORT = (
    PARENT_ROOT / "reports/dsbm_real_final_selection_report.json"
)
DSBM_BASE_TASKS = (
    PARENT_ROOT / "configs/dsbm_real_production_q_tasks.csv"
)
DSBM_EXTENSION_TASKS = Path(
    "03_experiments/phase2_dsbm_real_q21_q25_extension/"
    "configs/dsbm_real_q21_q25_tasks.csv"
)

INTEGRATED_LOCK = Path(
    "03_experiments/phase2_integrated_protocol_lock/reports/"
    "integrated_protocol_lock.json"
)
WEIGHTED_LOCK_SOURCE = Path("04_experiments/weighted_heldout_locked_pipeline.py")
INTEGRATED_FREEZE_SOURCE = Path("04_experiments/integrated_protocol_freeze.py")

COMP_ROOT = Path("03_experiments/phase2_real_exploratory_comparator")
CONFIG_DIR = COMP_ROOT / "configs"
RESULT_DIR = COMP_ROOT / "task_results"
MEMBERSHIP_DIR = COMP_ROOT / "memberships"
TABLE_DIR = COMP_ROOT / "tables"
REPORT_DIR = COMP_ROOT / "reports"
LOG_DIR = COMP_ROOT / "logs"

LOCK_PATH = CONFIG_DIR / "locked_protocol_real_comparator_v2.yaml"
LOCK_SHA_PATH = CONFIG_DIR / "locked_protocol_real_comparator_v2.sha256"
TASK_PATH = CONFIG_DIR / "real_comparator_tasks.csv"
ARRAY_PATH = TABLE_DIR / "real_comparator_array_spec.txt"
RETRY_PATH = TABLE_DIR / "real_comparator_retry_spec.txt"
PREPARE_REPORT = REPORT_DIR / "real_comparator_prepare_report.json"
COLLECT_REPORT = REPORT_DIR / "real_comparator_collect_report.json"
RUN_SUMMARY_PATH = TABLE_DIR / "real_comparator_run_summary.csv"
MEMBERSHIP_REGISTRY_PATH = TABLE_DIR / "real_comparator_membership_registry.csv"

LOUVAIN_GAMMA = 0.55
LOUVAIN_RUNS = list(range(1, 11))
MUCHA_GAMMA = 1.75
MUCHA_ALPHA = 0.05
MUCHA_RUNS = list(range(1, 6))
DSBM_SEEDS = {900_000 + 100 * run for run in range(1, 6)}

FROZEN_NEW_FILES = [
    Path("04_experiments/real_data_comparator_control.py"),
    Path("02_methods/mucha/run_mucha_real_comparator_task.m"),
    Path("04_experiments/real_data_comparator_analysis.py"),
    Path("04_experiments/dunnhumby_real_case_study_analysis.py"),
    Path("tools/run_with_repo_paths.py"),
]


def ensure_dirs() -> None:
    for path in (
        CONFIG_DIR,
        RESULT_DIR,
        MEMBERSHIP_DIR,
        TABLE_DIR,
        REPORT_DIR,
        LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(
        f"Object of type {value.__class__.__name__} is not JSON serializable"
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(a: Any, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)


def graph_artifacts() -> list[Path]:
    paths = [
        GRAPH_REPORT,
        GRAPH_DIR / f"{SCENARIO_ID}_node_map.csv",
        GRAPH_DIR / f"{SCENARIO_ID}_product_hierarchy.csv",
        GRAPH_DIR / f"{SCENARIO_ID}_week_summary.csv",
    ]
    paths.extend(
        GRAPH_DIR / f"{SCENARIO_ID}_week{week:02d}_edges.csv"
        for week in range(T_WEEKS)
    )
    return paths


def validate_graph_contract() -> dict:
    report = read_json(GRAPH_REPORT)
    audit = report.get("preprocessing_audit", {})
    parallel = report.get("parallel_execution", {})
    checks = {
        "status_PASS": report.get("status") == "PASS",
        "scenario_id": report.get("scenario_id") == SCENARIO_ID,
        "n_weeks_117": int(report.get("n_weeks", -1)) == T_WEEKS,
        "top_n_250": int(report.get("top_n", -1)) == N_NODES,
        "edge_weight_basket_cosine": report.get("edge_weight_type")
        == "basket_cosine",
        "zero_spend_1045": int(
            audit.get("zero_spend_rows_removed", -1)
        )
        == 1045,
        "negative_spend_0": int(audit.get("negative_spend_rows", -1))
        == 0,
        "missing_cust_59534209": int(
            audit.get("missing_cust_code_rows", -1)
        )
        == 59_534_209,
        "missing_policy": report.get("missing_cust_code_policy")
        == "retained_not_used_in_graph_construction",
        "weekly_zero_crosscheck": int(
            parallel.get("weekly_zero_spend_crosscheck", -1)
        )
        == 1045,
        "weekly_missing_crosscheck": int(
            parallel.get("weekly_missing_cust_code_crosscheck", -1)
        )
        == 59_534_209,
    }
    missing = [str(p) for p in graph_artifacts() if not p.exists()]
    checks["all_121_graph_artifacts_exist"] = not missing
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(
            "R1 graph contract failed: "
            + json.dumps(
                {"checks": checks, "missing": missing[:10]}, indent=2
            )
        )
    return checks


def validate_parent_lock() -> dict:
    parent = read_json(PARENT_LOCK)
    recorded = str(parent.get("lock_sha256", ""))
    observed = canonical_sha256(
        {k: v for k, v in parent.items() if k != "lock_sha256"}
    )
    checks = {
        "status_PASS": parent.get("status") == "PASS",
        "internal_hash_valid": recorded == observed,
        "expected_parent_sha": recorded == EXPECTED_PARENT_LOCK_SHA256,
        "scenario_preserved": parent.get("scenario_id") == SCENARIO_ID,
        "weighted_preserved": parent.get("representation") == "weighted",
    }
    if not all(checks.values()):
        raise RuntimeError(
            "Immutable dSBM parent lock mismatch: "
            + json.dumps(checks, indent=2)
        )
    for item in parent.get("artifact_inventory", []):
        path = Path(item["path"])
        if sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Parent-frozen artifact changed: {path}")
    return parent


def validate_weighted_synthetic_lock() -> dict:
    lock = read_json(INTEGRATED_LOCK)
    weighted = lock.get("method_locks", {}).get("weighted", {})
    louvain = weighted.get("louvain", {})
    mucha = weighted.get("mucha", {})
    checks = {
        "status_PASS": lock.get("status") == "PASS",
        "louvain_gamma_0_55": close(louvain.get("gamma"), LOUVAIN_GAMMA),
        "louvain_repeats_10": int(louvain.get("repeats", -1))
        == len(LOUVAIN_RUNS),
        "mucha_gamma_1_75": close(mucha.get("gamma"), MUCHA_GAMMA),
        "mucha_alpha_0_05": close(mucha.get("alpha"), MUCHA_ALPHA),
        "mucha_repeats_5": int(mucha.get("repeats", -1))
        == len(MUCHA_RUNS),
    }
    if not all(checks.values()):
        raise RuntimeError(
            "Weighted synthetic method lock mismatch: "
            + json.dumps(checks, indent=2)
        )
    return checks


def comparator_outputs() -> list[str]:
    out = [str(p) for p in RESULT_DIR.glob("task_*_summary.csv")]
    out.extend(str(p) for p in MEMBERSHIP_DIR.glob("task_*_membership.csv"))
    out.extend(
        str(p) for p in MEMBERSHIP_DIR.glob("task_*_membership.csv.gz")
    )
    return sorted(out)


def inventory(paths: list[Path]) -> list[dict]:
    unique: list[Path] = []
    seen = set()
    for path in paths:
        key = str(path).replace("\\", "/")
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return [
        {
            "path": str(path).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size),
        }
        for path in unique
    ]


def freeze_v2(_: argparse.Namespace) -> None:
    ensure_dirs()
    if LOCK_PATH.exists():
        raise RuntimeError(
            f"Comparator v2 lock already exists; refusing to rewrite: {LOCK_PATH}"
        )
    parent = validate_parent_lock()
    r1_checks = validate_graph_contract()
    weighted_checks = validate_weighted_synthetic_lock()
    if DSBM_FINAL_REPORT.exists():
        raise RuntimeError(
            "dSBM final report already exists. Comparator design must be "
            "frozen before final dSBM results are available."
        )
    existing = comparator_outputs()
    if existing:
        raise RuntimeError(
            "Comparator results exist before freeze: " + repr(existing[:5])
        )

    new_inventory = inventory(
        graph_artifacts()
        + [
            PARENT_LOCK,
            INTEGRATED_LOCK,
            WEIGHTED_LOCK_SOURCE,
            INTEGRATED_FREEZE_SOURCE,
            *FROZEN_NEW_FILES,
        ]
    )
    payload = {
        "status": "PASS",
        "stage": "real_protocol_comparator_v2_freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parent_lock_path": str(PARENT_LOCK),
        "parent_lock_sha256": EXPECTED_PARENT_LOCK_SHA256,
        "parent_protocol_lock_preserved_verbatim": parent,
        "parent_lock_overwritten": False,
        "dsbm_final_results_existed_before_comparator_freeze": False,
        "comparator_results_existed_before_freeze": False,
        "r1_graph_contract": r1_checks,
        "weighted_synthetic_lock_contract": weighted_checks,
        "comparator_scope": {
            "role": (
                "post-freeze exploratory real-data robustness comparator; "
                "not confirmatory superiority evidence"
            ),
            "scenario_id": SCENARIO_ID,
            "representation": "weighted",
            "n_nodes": N_NODES,
            "n_weeks": T_WEEKS,
            "louvain": {
                "gamma": LOUVAIN_GAMMA,
                "runs": len(LOUVAIN_RUNS),
                "external_run_ids": LOUVAIN_RUNS,
                "fit_seed_rule": "910000 + 100 * external_run_id",
            },
            "mucha": {
                "gamma": MUCHA_GAMMA,
                "alpha": MUCHA_ALPHA,
                "omega_rule": (
                    "alpha * median positive basket-cosine edge weight"
                ),
                "runs": len(MUCHA_RUNS),
                "external_run_ids": MUCHA_RUNS,
                "fit_seed_rule": "920000 + 100 * external_run_id",
                "randmove": "moverandw",
            },
            "n_new_fits": 15,
            "ground_truth_metrics_prohibited": [
                "Event-F1",
                "precision",
                "recall",
                "symmetric aligned F1",
                "NMI versus truth",
            ],
            "permitted_outputs": [
                "K over time",
                "Jaccard continuity",
                "lineage turnover",
                "SCC candidates",
                "event candidates with hierarchy annotation",
                "within-method stability",
                "cross-method partition agreement",
                "runtime",
            ],
            "cross_method_interpretation": (
                "robustness evidence, not evidence of correctness"
            ),
        },
        "interpretation_gate": {
            "comparator_interpretation_permitted_before_dsbm_final": False,
            "requires_dsbm_final_report_PASS": True,
            "requires_15_comparator_fits_PASS": True,
        },
        "new_artifact_inventory": new_inventory,
    }
    lock_sha = canonical_sha256(payload)
    locked = {**payload, "lock_sha256": lock_sha}
    write_json(LOCK_PATH, locked)
    LOCK_SHA_PATH.write_text(
        f"{lock_sha}  {LOCK_PATH}\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "lock_path": str(LOCK_PATH),
                "lock_sha256": lock_sha,
                "parent_lock_sha256": EXPECTED_PARENT_LOCK_SHA256,
                "parent_lock_overwritten": False,
                "n_frozen_artifacts": len(new_inventory),
                "n_new_fits": 15,
                "dsbm_final_results_existed_before_comparator_freeze": False,
            },
            indent=2,
        )
    )


def load_v2_lock() -> dict:
    lock = read_json(LOCK_PATH)
    recorded = str(lock.get("lock_sha256", ""))
    observed = canonical_sha256(
        {k: v for k, v in lock.items() if k != "lock_sha256"}
    )
    if lock.get("status") != "PASS" or recorded != observed:
        raise RuntimeError("Comparator v2 lock status/hash mismatch")
    parent = validate_parent_lock()
    if lock.get("parent_protocol_lock_preserved_verbatim") != parent:
        raise RuntimeError("Parent lock snapshot differs from immutable parent")
    for item in lock.get("new_artifact_inventory", []):
        path = Path(item["path"])
        if sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Frozen comparator artifact changed: {path}")
    return lock


def edge_path(week: int) -> Path:
    return GRAPH_DIR / f"{SCENARIO_ID}_week{week:02d}_edges.csv"


def weight_stats() -> dict:
    positive: list[np.ndarray] = []
    total = 0.0
    degrees = []
    for week in range(T_WEEKS):
        path = edge_path(week)
        edges = pd.read_csv(path, usecols=["source", "target", "weight"])
        if edges.empty:
            raise RuntimeError(f"Empty real weighted graph: {path}")
        source = edges["source"].astype(int).to_numpy()
        target = edges["target"].astype(int).to_numpy()
        weight = edges["weight"].astype(float).to_numpy()
        if (
            (source == target).any()
            or source.min() < 0
            or target.min() < 0
            or source.max() >= N_NODES
            or target.max() >= N_NODES
            or not np.isfinite(weight).all()
            or (weight <= 0).any()
        ):
            raise RuntimeError(f"Invalid graph rows: {path}")
        pairs = np.sort(np.column_stack([source, target]), axis=1)
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise RuntimeError(f"Duplicate undirected edges: {path}")
        positive.append(weight)
        total += float(weight.sum())
        degrees.append(2.0 * len(edges) / N_NODES)
    values = np.concatenate(positive)
    return {
        "scenario_weight_scale": float(np.median(values)),
        "total_intralayer_weight": float(total),
        "mean_intralayer_degree": float(np.mean(degrees)),
        "n_positive_edges_all_weeks": int(len(values)),
    }


def dsbm_seed_audit() -> dict:
    paths = [DSBM_BASE_TASKS, DSBM_EXTENSION_TASKS]
    frames = [pd.read_csv(path) for path in paths]
    tasks = pd.concat(frames, ignore_index=True)
    observed = set(tasks["fit_seed"].astype(int))
    if len(tasks) != 120 or observed != DSBM_SEEDS:
        raise RuntimeError(
            f"Expected 120 dSBM Q tasks using five run-level seeds; "
            f"found rows={len(tasks)}, seeds={sorted(observed)}"
        )
    return {
        "n_dsbm_tasks": len(tasks),
        "n_unique_dsbm_run_seeds": len(observed),
        "dsbm_run_seeds": sorted(observed),
    }


def build_manifest(stats: dict) -> pd.DataFrame:
    rows = []
    for run in LOUVAIN_RUNS:
        rows.append(
            {
                "task_index": len(rows) + 1,
                "method": "louvain",
                "method_variant": "networkx_weighted_snapshot_louvain",
                "scenario_id": SCENARIO_ID,
                "representation": "weighted",
                "external_run_id": run,
                "fit_seed": 910_000 + 100 * run,
                "gamma": LOUVAIN_GAMMA,
                "alpha": np.nan,
                "omega": np.nan,
                "randmove": "",
                "n_nodes": N_NODES,
                "t_weeks": T_WEEKS,
                "input_graph_dir": str(GRAPH_DIR),
                "output_dir": str(COMP_ROOT),
                **stats,
            }
        )
    for run in MUCHA_RUNS:
        rows.append(
            {
                "task_index": len(rows) + 1,
                "method": "mucha",
                "method_variant": "genlouvain_22_weighted_ordinal",
                "scenario_id": SCENARIO_ID,
                "representation": "weighted",
                "external_run_id": run,
                "fit_seed": 920_000 + 100 * run,
                "gamma": MUCHA_GAMMA,
                "alpha": MUCHA_ALPHA,
                "omega": MUCHA_ALPHA * stats["scenario_weight_scale"],
                "randmove": "moverandw",
                "n_nodes": N_NODES,
                "t_weeks": T_WEEKS,
                "input_graph_dir": str(GRAPH_DIR),
                "output_dir": str(COMP_ROOT),
                **stats,
            }
        )
    return pd.DataFrame(rows)


def validate_manifest(tasks: pd.DataFrame) -> None:
    if len(tasks) != 15:
        raise RuntimeError(f"Expected 15 comparator tasks, found {len(tasks)}")
    if tasks["task_index"].astype(int).tolist() != list(range(1, 16)):
        raise RuntimeError("Comparator task_index must be exactly 1..15")
    louvain = tasks[tasks["method"].eq("louvain")]
    mucha = tasks[tasks["method"].eq("mucha")]
    checks = {
        "louvain_rows_10": len(louvain) == 10,
        "mucha_rows_5": len(mucha) == 5,
        "louvain_runs": sorted(
            louvain["external_run_id"].astype(int).tolist()
        )
        == LOUVAIN_RUNS,
        "mucha_runs": sorted(
            mucha["external_run_id"].astype(int).tolist()
        )
        == MUCHA_RUNS,
        "louvain_gamma": np.isclose(
            louvain["gamma"].astype(float), LOUVAIN_GAMMA
        ).all(),
        "mucha_gamma": np.isclose(
            mucha["gamma"].astype(float), MUCHA_GAMMA
        ).all(),
        "mucha_alpha": np.isclose(
            mucha["alpha"].astype(float), MUCHA_ALPHA
        ).all(),
        "mucha_omega": np.isclose(
            mucha["omega"].astype(float),
            MUCHA_ALPHA
            * mucha["scenario_weight_scale"].astype(float),
        ).all(),
        "n_nodes": tasks["n_nodes"].astype(int).eq(N_NODES).all(),
        "t_weeks": tasks["t_weeks"].astype(int).eq(T_WEEKS).all(),
        "weighted": tasks["representation"].astype(str).eq("weighted").all(),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(
            "Comparator manifest contract failed: "
            + json.dumps(checks, indent=2)
        )
    expected_louvain = {910_000 + 100 * r for r in LOUVAIN_RUNS}
    expected_mucha = {920_000 + 100 * r for r in MUCHA_RUNS}
    observed_louvain = set(louvain["fit_seed"].astype(int))
    observed_mucha = set(mucha["fit_seed"].astype(int))
    if observed_louvain != expected_louvain:
        raise RuntimeError("Louvain real seed rule mismatch")
    if observed_mucha != expected_mucha:
        raise RuntimeError("Mucha real seed rule mismatch")
    if (
        observed_louvain & observed_mucha
        or observed_louvain & DSBM_SEEDS
        or observed_mucha & DSBM_SEEDS
    ):
        raise RuntimeError("Cross-method seed namespace collision")


def prepare(_: argparse.Namespace) -> None:
    lock = load_v2_lock()
    ensure_dirs()
    if comparator_outputs():
        raise RuntimeError(
            "Comparator outputs already exist; do not regenerate manifest"
        )
    stats = weight_stats()
    dsbm = dsbm_seed_audit()
    tasks = build_manifest(stats)
    validate_manifest(tasks)
    tasks.to_csv(TASK_PATH, index=False)
    ARRAY_PATH.write_text("1-15\n", encoding="utf-8")
    report = {
        "status": "PASS",
        "stage": "real_exploratory_comparator_manifest",
        "comparator_v2_lock_sha256": lock["lock_sha256"],
        "n_tasks": len(tasks),
        "methods": {"louvain": 10, "mucha": 5},
        "array_spec": "1-15",
        "seed_namespace_collision": False,
        "dsbm_seed_audit": dsbm,
        "weight_stats": stats,
        "interpretation_permitted_now": False,
        "task_path": str(TASK_PATH),
    }
    write_json(PREPARE_REPORT, report)
    print(json.dumps(report, indent=2))


def load_tasks() -> pd.DataFrame:
    load_v2_lock()
    if not TASK_PATH.exists():
        raise FileNotFoundError(TASK_PATH)
    tasks = pd.read_csv(TASK_PATH)
    validate_manifest(tasks)
    return tasks


def task_row(task_index: int) -> pd.Series:
    tasks = load_tasks()
    hit = tasks[tasks["task_index"].astype(int).eq(int(task_index))]
    if len(hit) != 1:
        raise RuntimeError(
            f"Expected one comparator task {task_index}, found {len(hit)}"
        )
    return hit.iloc[0]


def result_path(task_index: int) -> Path:
    return RESULT_DIR / f"task_{task_index:04d}_summary.csv"


def membership_path(task_index: int) -> Path:
    return MEMBERSHIP_DIR / f"task_{task_index:04d}_membership.csv"


def load_graph(week: int):
    import networkx as nx

    path = edge_path(week)
    edges = pd.read_csv(path, usecols=["source", "target", "weight"])
    graph = nx.Graph()
    graph.add_nodes_from(range(N_NODES))
    graph.add_weighted_edges_from(
        zip(
            edges["source"].astype(int),
            edges["target"].astype(int),
            edges["weight"].astype(float),
        )
    )
    return graph


def variation_of_information(labels_a, labels_b) -> float:
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    contingency = np.zeros((ai.max() + 1, bi.max() + 1), dtype=float)
    np.add.at(contingency, (ai, bi), 1.0)
    pxy = contingency / len(ai)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    mi = float(
        np.sum(
            pxy[nz]
            * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])
        )
    )
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return hx + hy - 2.0 * mi


def normalized_mutual_information(labels_a, labels_b) -> float:
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    contingency = np.zeros((ai.max() + 1, bi.max() + 1), dtype=float)
    np.add.at(contingency, (ai, bi), 1.0)
    pxy = contingency / len(ai)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    mi = float(
        np.sum(
            pxy[nz]
            * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])
        )
    )
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return 1.0 if hx + hy == 0 else 2.0 * mi / (hx + hy)


def run_louvain(task: pd.Series) -> None:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    if str(task["method"]) != "louvain":
        raise RuntimeError("run-task only handles a Louvain manifest row")
    if not close(task["gamma"], LOUVAIN_GAMMA):
        raise RuntimeError("Louvain gamma differs from comparator lock")
    task_index = int(task["task_index"])
    seed = int(task["fit_seed"])
    expected_seed = 910_000 + 100 * int(task["external_run_id"])
    if seed != expected_seed:
        raise RuntimeError("Louvain fit seed rule mismatch")

    started = time.time()
    columns: dict[str, list[int]] = {"node_id": list(range(N_NODES))}
    k_values = []
    singleton_rates = []
    largest_shares = []
    modularities = []
    consecutive_nmi = []
    consecutive_vi = []
    previous = None
    for week in range(T_WEEKS):
        graph = load_graph(week)
        if graph.number_of_edges() == 0:
            communities = [{int(node)} for node in graph.nodes()]
        else:
            communities = louvain_communities(
                graph,
                weight="weight",
                resolution=LOUVAIN_GAMMA,
                seed=seed,
            )
        communities = [set(map(int, group)) for group in communities]
        labels = [-1] * N_NODES
        for label, members in enumerate(communities):
            for node in members:
                labels[node] = label
        if any(value < 0 for value in labels):
            raise RuntimeError(f"Unassigned Louvain node in week {week}")
        columns[f"week_{week:02d}"] = labels
        counts = [len(group) for group in communities]
        k_values.append(len(communities))
        singleton_rates.append(
            sum(count == 1 for count in counts) / max(len(counts), 1)
        )
        largest_shares.append(max(counts) / N_NODES)
        modularities.append(
            nx.algorithms.community.modularity(
                graph,
                communities,
                weight="weight",
                resolution=LOUVAIN_GAMMA,
            )
        )
        if previous is not None:
            consecutive_nmi.append(
                normalized_mutual_information(previous, labels)
            )
            consecutive_vi.append(variation_of_information(previous, labels))
        previous = labels

    mpath = membership_path(task_index)
    pd.DataFrame(columns).to_csv(mpath, index=False)
    summary = pd.DataFrame(
        [
            {
                "task_index": task_index,
                "method": "louvain",
                "method_variant": task["method_variant"],
                "scenario_id": SCENARIO_ID,
                "representation": "weighted",
                "external_run_id": int(task["external_run_id"]),
                "fit_seed": seed,
                "gamma": LOUVAIN_GAMMA,
                "alpha": np.nan,
                "omega": np.nan,
                "mean_k": float(np.mean(k_values)),
                "min_k": int(min(k_values)),
                "max_k": int(max(k_values)),
                "mean_singleton_rate": float(np.mean(singleton_rates)),
                "mean_largest_community_share": float(
                    np.mean(largest_shares)
                ),
                "mean_objective_within_method": float(
                    np.mean(modularities)
                ),
                "objective_name": "weighted_snapshot_modularity",
                "median_consecutive_nmi": float(
                    np.median(consecutive_nmi)
                ),
                "median_consecutive_vi": float(
                    np.median(consecutive_vi)
                ),
                "runtime_seconds": float(time.time() - started),
                "python_version": platform.python_version(),
                "networkx_version": str(nx.__version__),
                "slurm_array_job_id": os.environ.get(
                    "SLURM_ARRAY_JOB_ID", ""
                ),
                "slurm_array_task_id": os.environ.get(
                    "SLURM_ARRAY_TASK_ID", ""
                ),
                "membership_path": str(mpath),
                "validation_status": "PASS",
                "overall_status": "PASS",
            }
        ]
    )
    out = result_path(task_index)
    summary.to_csv(out, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_index": task_index,
                "method": "louvain",
                "runtime_seconds": summary.iloc[0]["runtime_seconds"],
                "out": str(out),
            },
            indent=2,
            default=json_default,
        )
    )


def validate_membership(path: Path) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size == 0:
        return False, "membership_missing"
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        return False, f"membership_read:{type(exc).__name__}"
    week_cols = [f"week_{week:02d}" for week in range(T_WEEKS)]
    if (
        len(frame) != N_NODES
        or "node_id" not in frame
        or not set(week_cols).issubset(frame.columns)
        or frame["node_id"].astype(int).tolist() != list(range(N_NODES))
    ):
        return False, "membership_shape_or_node_ids"
    values = frame[week_cols].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or (values < 0).any().any():
        return False, "membership_invalid_labels"
    return True, "PASS"


def validate_one(task: pd.Series, deep: bool = False) -> dict:
    task_index = int(task["task_index"])
    out = {
        "task_index": task_index,
        "method": str(task["method"]),
        "external_run_id": int(task["external_run_id"]),
        "reusable": False,
        "reason": "",
    }
    path = result_path(task_index)
    if not path.exists():
        out["reason"] = "summary_missing"
        return out
    try:
        summary = pd.read_csv(path)
    except Exception as exc:
        out["reason"] = f"summary_read:{type(exc).__name__}"
        return out
    if len(summary) != 1:
        out["reason"] = f"summary_rows_{len(summary)}"
        return out
    row = summary.iloc[0]
    checks = {
        "task": int(row.get("task_index", -1)) == task_index,
        "method": str(row.get("method", "")) == str(task["method"]),
        "scenario": str(row.get("scenario_id", "")) == SCENARIO_ID,
        "representation": str(row.get("representation", "")) == "weighted",
        "run": int(row.get("external_run_id", -1))
        == int(task["external_run_id"]),
        "seed": int(row.get("fit_seed", -1)) == int(task["fit_seed"]),
        "gamma": close(row.get("gamma"), float(task["gamma"])),
        "status": str(row.get("overall_status", "")) == "PASS",
        "validation": str(row.get("validation_status", "")) == "PASS",
    }
    if str(task["method"]) == "mucha":
        checks["alpha"] = close(row.get("alpha"), MUCHA_ALPHA)
        checks["omega"] = close(row.get("omega"), float(task["omega"]))
        checks["genlouvain_commit_recorded"] = str(
            row.get("genlouvain_commit", "")
        ) not in {"", "UNAVAILABLE", "nan"}
        mex_record = str(row.get("genlouvain_mex_sha256", ""))
        checks["genlouvain_mex_hash_recorded"] = (
            mex_record not in {"", "nan"} and "UNAVAILABLE" not in mex_record
        )
    else:
        checks["python_version_recorded"] = str(
            row.get("python_version", "")
        ) not in {"", "nan"}
        checks["networkx_version_recorded"] = str(
            row.get("networkx_version", "")
        ) not in {"", "nan"}
    if not all(checks.values()):
        out["reason"] = "metadata_or_status_mismatch"
        out["checks"] = checks
        return out
    mpath = Path(str(row.get("membership_path", "")))
    if mpath != membership_path(task_index):
        out["reason"] = "membership_path_mismatch"
        return out
    if deep:
        valid, reason = validate_membership(mpath)
        if not valid:
            out["reason"] = reason
            return out
    out["reusable"] = True
    out["reason"] = "PASS_MATCH"
    out["summary_path"] = str(path)
    out["membership_path"] = str(mpath)
    return out


def status(_: argparse.Namespace) -> None:
    tasks = load_tasks()
    audits = pd.DataFrame(
        [validate_one(task, deep=False) for _, task in tasks.iterrows()]
    )
    reusable = audits["reusable"].astype(bool)
    missing = audits.loc[~reusable, "task_index"].astype(int).tolist()
    RETRY_PATH.write_text(
        ",".join(map(str, missing)) + ("\n" if missing else ""),
        encoding="utf-8",
    )
    report = {
        "status": "PASS" if not missing else "IN_PROGRESS_OR_RETRY_REQUIRED",
        "completed_PASS": int(reusable.sum()),
        "expected": len(tasks),
        "remaining_or_invalid": len(missing),
        "completion_pct": round(100 * reusable.mean(), 2),
        "retry_array_spec": ",".join(map(str, missing)),
        "by_method": (
            audits.groupby("method")["reusable"]
            .agg(["sum", "count"])
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    print(json.dumps(report, indent=2, default=json_default))


def task_method(args: argparse.Namespace) -> None:
    task = task_row(args.task_index)
    print(str(task["method"]))


def run_task(args: argparse.Namespace) -> None:
    ensure_dirs()
    task = task_row(args.task_index)
    if str(task["method"]) != "louvain":
        raise RuntimeError(
            "Python run-task is Louvain-only; Mucha uses the frozen MATLAB worker"
        )
    run_louvain(task)


def collect(_: argparse.Namespace) -> None:
    lock = load_v2_lock()
    tasks = load_tasks()
    rows = []
    failures = []
    registry = []
    for _, task in tasks.iterrows():
        audit = validate_one(task, deep=True)
        if not audit["reusable"]:
            failures.append(audit)
            continue
        row = pd.read_csv(audit["summary_path"]).iloc[0].to_dict()
        rows.append(row)
        registry.append(
            {
                "method": str(task["method"]),
                "external_run_id": int(task["external_run_id"]),
                "fit_seed": int(task["fit_seed"]),
                "membership_path": audit["membership_path"],
                "fit_task_index": int(task["task_index"]),
            }
        )
    if failures:
        pd.DataFrame(failures).to_csv(
            TABLE_DIR / "invalid_or_missing_tasks.csv", index=False
        )
        raise RuntimeError(
            f"{len(failures)} comparator tasks missing/invalid; "
            f"see {TABLE_DIR / 'invalid_or_missing_tasks.csv'}"
        )
    summary = pd.DataFrame(rows).sort_values(
        ["method", "external_run_id"]
    )
    registry_frame = pd.DataFrame(registry).sort_values(
        ["method", "external_run_id"]
    )
    summary.to_csv(RUN_SUMMARY_PATH, index=False)
    registry_frame.to_csv(MEMBERSHIP_REGISTRY_PATH, index=False)
    louvain = summary[summary["method"].eq("louvain")]
    mucha = summary[summary["method"].eq("mucha")]
    environment_checks = {
        "louvain_one_python_version": louvain["python_version"]
        .dropna()
        .astype(str)
        .nunique()
        == 1,
        "louvain_one_networkx_version": louvain["networkx_version"]
        .dropna()
        .astype(str)
        .nunique()
        == 1,
        "mucha_one_matlab_version": mucha["matlab_version"]
        .dropna()
        .astype(str)
        .nunique()
        == 1,
        "mucha_one_genlouvain_commit": mucha["genlouvain_commit"]
        .dropna()
        .astype(str)
        .nunique()
        == 1,
        "mucha_one_mex_hash_inventory": mucha["genlouvain_mex_sha256"]
        .dropna()
        .astype(str)
        .nunique()
        == 1,
    }
    environment_checks = {
        key: bool(value) for key, value in environment_checks.items()
    }
    if not all(environment_checks.values()):
        raise RuntimeError(
            "Comparator execution environments differ across runs: "
            + json.dumps(environment_checks, indent=2)
        )
    final_available = False
    if DSBM_FINAL_REPORT.exists():
        final_available = read_json(DSBM_FINAL_REPORT).get("status") == "PASS"
    report = {
        "status": "PASS",
        "stage": "real_exploratory_comparator_fit_collection",
        "comparator_v2_lock_sha256": lock["lock_sha256"],
        "n_fits_PASS": len(summary),
        "fits_by_method": {
            str(method): int(count)
            for method, count in summary["method"].value_counts().items()
        },
        "seed_collision": False,
        "all_memberships_valid_250x117": True,
        "execution_environment_consistency": environment_checks,
        "ground_truth_metrics_computed": False,
        "dsbm_final_report_PASS_at_collection": final_available,
        "interpretation_permitted_now": final_available,
        "next_action": (
            "RUN_REAL_COMPARATOR_ANALYSIS"
            if final_available
            else "WAIT_FOR_DSBM_FINAL_THEN_RUN_REAL_COMPARATOR_ANALYSIS"
        ),
        "run_summary_path": str(RUN_SUMMARY_PATH),
        "membership_registry_path": str(MEMBERSHIP_REGISTRY_PATH),
    }
    write_json(COLLECT_REPORT, report)
    print(json.dumps(report, indent=2))


def self_test(_: argparse.Namespace) -> None:
    missing_sources = [str(path) for path in FROZEN_NEW_FILES if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(
            "Curated real-comparator source files are missing: "
            + ", ".join(missing_sources)
        )
    stats = {
        "scenario_weight_scale": 0.2,
        "total_intralayer_weight": 100.0,
        "mean_intralayer_degree": 20.0,
        "n_positive_edges_all_weeks": 1000,
    }
    tasks = build_manifest(stats)
    validate_manifest(tasks)
    assert len(tasks) == 15
    assert set(tasks["fit_seed"].astype(int)).isdisjoint(DSBM_SEEDS)
    assert close(
        tasks[tasks["method"].eq("mucha")]["omega"].iloc[0], 0.01
    )
    assert abs(
        variation_of_information([0, 0, 1], [4, 4, 9])
    ) < 1e-12
    print(
        json.dumps(
            {
                "status": "PASS",
                "n_tasks": 15,
                "louvain_runs": 10,
                "mucha_runs": 5,
                "seed_collision": False,
                "parent_lock_overwrite": False,
                "source_paths_validated": True,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze-v2")
    sub.add_parser("prepare")
    run = sub.add_parser("run-task")
    run.add_argument("--task-index", type=int, required=True)
    method = sub.add_parser("task-method")
    method.add_argument("--task-index", type=int, required=True)
    sub.add_parser("status")
    sub.add_parser("collect")
    sub.add_parser("self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = {
        "freeze-v2": freeze_v2,
        "prepare": prepare,
        "run-task": run_task,
        "task-method": task_method,
        "status": status,
        "collect": collect,
        "self-test": self_test,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
