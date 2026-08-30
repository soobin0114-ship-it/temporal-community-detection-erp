#!/usr/bin/env python3
"""Fail-closed control plane for the Dunnhumby weighted dSBM case study.

Execution order
---------------
1. ``freeze`` validates R1 and the *current* R2 feasibility job and writes the
   real-data protocol lock before any production result is created.
2. ``prepare-base`` creates the frozen Q=2..20 x R=5 manifest (95 fits).
3. Array workers call ``task-complete --scope base`` before fitting so only a
   metadata-matched PASS result can be reused.
4. ``collect-base`` performs native ICL selection and the predeclared Q=20
   boundary gate.
5. ``prepare-extension`` is permitted only when that gate fires and creates
   Q=21..25 x R=5 (25 fits).
6. ``collect-final`` freezes the final Q selection and the medoid repeat before
   any community or event interpretation begins.

The product hierarchy is a range/interpretation anchor only.  It is never used
as ground truth and never enters ICL selection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(".")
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
FEAS_ROOT = Path("03_experiments/phase2_dsbm_real_feasibility")
FEAS_REPORT = FEAS_ROOT / "reports/dsbm_real_feasibility_summary_report.json"
FEAS_TASK_SUMMARY = FEAS_ROOT / "tables/dsbm_real_feasibility_task_summary.csv"
FEAS_RESULT_DIR = FEAS_ROOT / "q_task_results"

BASE_ROOT = Path("03_experiments/phase2_dsbm_real_production")
EXT_ROOT = Path("03_experiments/phase2_dsbm_real_q21_q25_extension")

LOCK_PATH = BASE_ROOT / "configs/locked_protocol_real.yaml"
LOCK_SHA_PATH = BASE_ROOT / "configs/locked_protocol_real.sha256"
BASE_TASK_PATH = BASE_ROOT / "configs/dsbm_real_production_q_tasks.csv"
BASE_ARRAY_PATH = BASE_ROOT / "tables/dsbm_real_production_array_spec.txt"
BASE_RETRY_PATH = BASE_ROOT / "tables/dsbm_real_production_retry_spec.txt"
BASE_PREPARE_REPORT = BASE_ROOT / "reports/dsbm_real_production_prepare_report.json"
BASE_COLLECT_REPORT = BASE_ROOT / "reports/dsbm_real_production_collect_report.json"
BASE_CURVE_PATH = BASE_ROOT / "tables/dsbm_real_production_icl_curve.csv"
BASE_SELECTED_PATH = BASE_ROOT / "tables/dsbm_real_production_selected_Q.csv"

EXT_TASK_PATH = EXT_ROOT / "configs/dsbm_real_q21_q25_tasks.csv"
EXT_ARRAY_PATH = EXT_ROOT / "tables/dsbm_real_q21_q25_array_spec.txt"
EXT_RETRY_PATH = EXT_ROOT / "tables/dsbm_real_q21_q25_retry_spec.txt"
EXT_PREPARE_REPORT = EXT_ROOT / "reports/dsbm_real_q21_q25_prepare_report.json"
EXT_COLLECT_REPORT = EXT_ROOT / "reports/dsbm_real_q21_q25_collect_report.json"

FINAL_CURVE_PATH = BASE_ROOT / "tables/dsbm_real_final_icl_curve.csv"
FINAL_SELECTED_PATH = BASE_ROOT / "tables/dsbm_real_final_selected_Q.csv"
PAIRWISE_PATH = BASE_ROOT / "tables/dsbm_real_selected_membership_pairwise.csv"
FINAL_REPORT = BASE_ROOT / "reports/dsbm_real_final_selection_report.json"

SCENARIO_ID = "real_retail_250"
REPRESENTATION = "weighted"
N_NODES = 250
T_WEEKS = 117
BASE_Q_VALUES = list(range(2, 21))
EXT_Q_VALUES = list(range(21, 26))
RUNS = list(range(1, 6))
NSTART = 5
ITER_MAX = 50
PERTURBATION_RATE = 0.2
BOUNDARY_Q = 20
BOUNDARY_SELECTION_RATE_TRIGGER = 0.05

FROZEN_SOURCE_FILES = [
    Path("02_methods/dsbm/dsbm_binary_stability_pilot.R"),
    Path("03_evaluation/evaluator_v9_C3_C7/phase2_step06_pilot5_v9_gate_FF.py"),
    Path("02_methods/dsbm/dsbm_real_production_control.py"),
    Path("04_experiments/dunnhumby_real_case_study_analysis.py"),
    Path("tools/run_with_repo_paths.py"),
]


@dataclass(frozen=True)
class ScopePaths:
    name: str
    root: Path
    task_path: Path
    result_dir: Path
    membership_dir: Path
    transition_dir: Path
    array_path: Path
    retry_path: Path
    q_values: tuple[int, ...]


def scope_paths(scope: str) -> ScopePaths:
    if scope == "base":
        root = BASE_ROOT
        return ScopePaths(
            name=scope,
            root=root,
            task_path=BASE_TASK_PATH,
            result_dir=root / "q_task_results",
            membership_dir=root / "q_memberships",
            transition_dir=root / "q_transition_matrices",
            array_path=BASE_ARRAY_PATH,
            retry_path=BASE_RETRY_PATH,
            q_values=tuple(BASE_Q_VALUES),
        )
    if scope == "extension":
        root = EXT_ROOT
        return ScopePaths(
            name=scope,
            root=root,
            task_path=EXT_TASK_PATH,
            result_dir=root / "q_task_results",
            membership_dir=root / "q_memberships",
            transition_dir=root / "q_transition_matrices",
            array_path=EXT_ARRAY_PATH,
            retry_path=EXT_RETRY_PATH,
            q_values=tuple(EXT_Q_VALUES),
        )
    raise RuntimeError(f"Unknown scope: {scope}")


def ensure_dirs(root: Path) -> None:
    for name in (
        "configs",
        "tables",
        "reports",
        "logs",
        "q_task_results",
        "q_memberships",
        "q_transition_matrices",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def json_default(value):
    """Convert pandas/numpy scalar values to JSON-native Python scalars."""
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
            sort_keys=False,
            allow_nan=False,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compact_array_spec(values: Iterable[int]) -> str:
    values = sorted(set(int(value) for value in values))
    if not values:
        return ""
    out: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        out.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    out.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(out)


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
        "zero_spend_1045": int(audit.get("zero_spend_rows_removed", -1)) == 1045,
        "negative_spend_0": int(audit.get("negative_spend_rows", -1)) == 0,
        "missing_cust_59534209": int(audit.get("missing_cust_code_rows", -1))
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
    missing = [str(path) for path in graph_artifacts() if not path.exists()]
    checks["all_graph_artifacts_exist"] = not missing
    if not all(checks.values()):
        raise RuntimeError(
            "R1 graph contract failed: "
            + json.dumps(
                {"checks": checks, "missing_examples": missing[:10]}, indent=2
            )
        )
    return {"checks": checks, "report": report}


def feasibility_summary_paths() -> list[Path]:
    return sorted(FEAS_RESULT_DIR.glob("task_*_summary.csv"))


def validate_feasibility_contract(array_job_id: str) -> dict:
    if not array_job_id or not str(array_job_id).isdigit():
        raise RuntimeError("--feasibility-array-job-id must be a numeric job id")
    report = read_json(FEAS_REPORT)
    if report.get("status") != "PASS" or int(report.get("n_pass", -1)) != 3:
        raise RuntimeError("R2 summary report is not 3/3 PASS")
    files = feasibility_summary_paths()
    if len(files) != 3:
        raise RuntimeError(f"Expected exactly 3 R2 summary files, found {len(files)}")
    rows = []
    for path in files:
        one = pd.read_csv(path)
        if len(one) != 1:
            raise RuntimeError(f"Expected one row in {path}")
        row = one.iloc[0].to_dict()
        row["summary_path"] = str(path)
        rows.append(row)
    frame = pd.DataFrame(rows)
    expected_q = [2, 8, 15]
    checks = {
        "q_values": sorted(frame["Q"].astype(int).tolist()) == expected_q,
        "all_PASS": frame["overall_status"].astype(str).eq("PASS").all(),
        "current_array_job": frame["slurm_array_job_id"]
        .astype(str)
        .eq(str(array_job_id))
        .all(),
        "weighted": frame["representation"].astype(str).eq(REPRESENTATION).all(),
        "external_run_1": frame["external_run_id"].astype(int).eq(1).all(),
        "fit_seed_900100": frame["fit_seed"].astype(int).eq(900100).all(),
        "nstart_5": frame["nstart"].astype(int).eq(NSTART).all(),
        "nb_cores_1": frame["nb_cores"].astype(int).eq(1).all(),
    }
    # pandas reductions return numpy.bool_, which must be normalized before the
    # checks are hashed, written, or printed as part of the protocol lock.
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(
            "R2 feasibility provenance mismatch: "
            + json.dumps(checks, indent=2)
        )
    return {
        "checks": checks,
        "rows": frame.sort_values("Q").to_dict(orient="records"),
        "summary_report": report,
    }


def production_results_exist() -> list[str]:
    paths = []
    for root in (BASE_ROOT, EXT_ROOT):
        paths.extend(str(path) for path in (root / "q_task_results").glob("*.csv"))
        paths.extend(str(path) for path in (root / "q_memberships").glob("*.csv.gz"))
    return sorted(paths)


def freeze(args: argparse.Namespace) -> None:
    ensure_dirs(BASE_ROOT)
    graph = validate_graph_contract()
    feasibility = validate_feasibility_contract(args.feasibility_array_job_id)
    existing = production_results_exist()
    if existing:
        raise RuntimeError(
            "Production results already exist; protocol freeze must precede fitting. "
            f"Examples: {existing[:5]}"
        )

    artifact_inventory = []
    for path in graph_artifacts() + [
        FEAS_REPORT,
        FEAS_TASK_SUMMARY,
        *FROZEN_SOURCE_FILES,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
        artifact_inventory.append(
            {
                "path": str(path).replace("\\", "/"),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    payload = {
        "status": "PASS",
        "stage": "real_protocol_freeze_before_production",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "feasibility_array_job_id": str(args.feasibility_array_job_id),
        "production_results_inspected_or_created_before_freeze": False,
        "scenario_id": SCENARIO_ID,
        "representation": REPRESENTATION,
        "graph_scope": {
            "n_nodes": N_NODES,
            "n_weeks": T_WEEKS,
            "edge_weight": "basket_cosine",
            "top_n": 250,
        },
        "preprocessing_amendment": {
            "zero_spend_rows_removed": 1045,
            "negative_spend_rows": 0,
            "missing_cust_code_rows": 59_534_209,
            "missing_cust_code_share": 0.193587,
            "policy": "retained_not_used_in_graph_construction",
            "reason": (
                "CUST_CODE is not used in basket-level product co-purchase "
                "construction; the full count is reconciled in R1B and R1D."
            ),
        },
        "model_scope": {
            "method": "dSBM-ICL",
            "q_values_base": BASE_Q_VALUES,
            "external_runs": RUNS,
            "nstart": NSTART,
            "iter_max": ITER_MAX,
            "fit_seed_rule": "900000 + 100 * external_run_id; invariant across Q",
            "real_qcal": False,
        },
        "boundary_rule": {
            "boundary_q": BOUNDARY_Q,
            "trigger_if_selection_rate_gte": BOUNDARY_SELECTION_RATE_TRIGGER,
            "trigger_if_median_ICL20_minus_ICL19_gt": 0.0,
            "conditional_extension_q_values": EXT_Q_VALUES,
            "interpretation_before_boundary_decision": False,
            "expansion_beyond_q25_permitted": False,
        },
        "hierarchy_rule": {
            "role": "range_and_interpretation_anchor_only_not_ground_truth",
            "prod_code_40_expected_levels": 9,
            "prod_code_30_expected_levels": 31,
        },
        "event_candidate_rules": {
            "tau_event": 0.30,
            "min_event_size": 3,
            "growth_contraction_cumulative_change_gt": 0.10,
            "growth_contraction_min_transitions": 2,
            "seasonal_outlier_shop_weeks": [200643, 200644, 200743, 200744],
            "no_precision_recall_without_ground_truth": True,
        },
        "r1_contract": graph["checks"],
        "r2_contract": feasibility["checks"],
        "artifact_inventory": artifact_inventory,
    }
    lock_sha = canonical_sha256(payload)
    locked = {**payload, "lock_sha256": lock_sha}
    # JSON is valid YAML 1.2 and avoids an undeclared PyYAML dependency.
    write_json(LOCK_PATH, locked)
    LOCK_SHA_PATH.write_text(f"{lock_sha}  {LOCK_PATH}\n", encoding="utf-8")
    print(json.dumps(locked, indent=2))


def load_and_validate_lock() -> dict:
    lock = read_json(LOCK_PATH)
    recorded = lock.get("lock_sha256", "")
    payload = {key: value for key, value in lock.items() if key != "lock_sha256"}
    observed = canonical_sha256(payload)
    if lock.get("status") != "PASS" or recorded != observed:
        raise RuntimeError("Real protocol lock status/hash mismatch")
    for item in lock.get("artifact_inventory", []):
        path = Path(item["path"])
        if not path.exists():
            raise FileNotFoundError(path)
        if sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Frozen source/input hash changed: {path}")
    return lock


def build_tasks(q_values: list[int], output_root: Path, stage: str) -> pd.DataFrame:
    rows = []
    for run in RUNS:
        fit_seed = 900_000 + 100 * run
        for q in q_values:
            rows.append(
                {
                    "task_index": len(rows) + 1,
                    "repeat_task_index": run,
                    "scenario_id": SCENARIO_ID,
                    "condition_id": "real-dunnhumby",
                    "condition_index": 1,
                    "split": "real",
                    "mu": "",
                    "sparsity": "real",
                    "seed": "real",
                    "seed_num": 0,
                    "representation": REPRESENTATION,
                    "method": "dsbm",
                    "method_variant": "dsbm_icl",
                    "calibration_stage": stage,
                    "external_run_id": run,
                    "base_fit_seed": 900_000,
                    "fit_seed": fit_seed,
                    "Q": q,
                    "Qmin": q,
                    "Qmax": q,
                    "nstart": NSTART,
                    "perturbation_rate": PERTURBATION_RATE,
                    "iter_max": ITER_MAX,
                    "nb_cores": 1,
                    "input_graph_dir": str(GRAPH_DIR).replace("\\", "/"),
                    "output_dir": str(output_root).replace("\\", "/"),
                }
            )
    return pd.DataFrame(rows)


def validate_task_manifest(
    tasks: pd.DataFrame, q_values: list[int], expected_stage: str
) -> None:
    expected = len(RUNS) * len(q_values)
    if len(tasks) != expected:
        raise RuntimeError(f"Expected {expected} tasks, found {len(tasks)}")
    if tasks["task_index"].astype(int).tolist() != list(range(1, expected + 1)):
        raise RuntimeError("task_index is not exactly 1..N")
    if sorted(tasks["external_run_id"].astype(int).unique()) != RUNS:
        raise RuntimeError("external_run_id is not exactly 1..5")
    if sorted(tasks["Q"].astype(int).unique()) != q_values:
        raise RuntimeError("Unexpected Q grid")
    counts = tasks.groupby("external_run_id")["Q"].nunique()
    if not counts.eq(len(q_values)).all():
        raise RuntimeError("Each external run must contain the complete Q grid")
    expected_seeds = {run: 900_000 + 100 * run for run in RUNS}
    for run, group in tasks.groupby("external_run_id"):
        if set(group["fit_seed"].astype(int)) != {expected_seeds[int(run)]}:
            raise RuntimeError(f"fit_seed is not invariant across Q for run {run}")
    checks = {
        "weighted": tasks["representation"].astype(str).eq(REPRESENTATION).all(),
        "nstart": tasks["nstart"].astype(int).eq(NSTART).all(),
        "iter_max": tasks["iter_max"].astype(int).eq(ITER_MAX).all(),
        "nb_cores": tasks["nb_cores"].astype(int).eq(1).all(),
        "stage": tasks["calibration_stage"].astype(str).eq(expected_stage).all(),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Manifest lock mismatch: {checks}")


def prepare_base(_: argparse.Namespace) -> None:
    lock = load_and_validate_lock()
    ensure_dirs(BASE_ROOT)
    if production_results_exist():
        raise RuntimeError(
            "Production outputs already exist. Use status/retry; do not regenerate "
            "the manifest after fitting begins."
        )
    tasks = build_tasks(
        BASE_Q_VALUES, BASE_ROOT, "real_production_Q2_Q20_R5"
    )
    validate_task_manifest(tasks, BASE_Q_VALUES, "real_production_Q2_Q20_R5")
    tasks.to_csv(BASE_TASK_PATH, index=False)
    spec = compact_array_spec(tasks["task_index"])
    BASE_ARRAY_PATH.write_text(spec + "\n", encoding="utf-8")
    report = {
        "status": "PASS",
        "stage": "real_production_manifest",
        "protocol_lock_sha256": lock["lock_sha256"],
        "n_tasks": len(tasks),
        "q_values": BASE_Q_VALUES,
        "external_runs": RUNS,
        "fit_seeds": {str(run): 900_000 + 100 * run for run in RUNS},
        "seed_invariant_across_Q": True,
        "task_path": str(BASE_TASK_PATH),
        "array_spec_path": str(BASE_ARRAY_PATH),
        "array_spec": spec,
    }
    write_json(BASE_PREPARE_REPORT, report)
    print(json.dumps(report, indent=2))


def load_tasks(scope: str) -> pd.DataFrame:
    paths = scope_paths(scope)
    if not paths.task_path.exists():
        raise FileNotFoundError(paths.task_path)
    tasks = pd.read_csv(paths.task_path)
    stage = (
        "real_production_Q2_Q20_R5"
        if scope == "base"
        else "real_boundary_extension_Q21_Q25_R5"
    )
    validate_task_manifest(tasks, list(paths.q_values), stage)
    return tasks


def task_summary_path(task: pd.Series, paths: ScopePaths) -> Path:
    return paths.result_dir / (
        f"task_{int(task['task_index']):04d}_"
        f"repeat_{int(task['repeat_task_index']):04d}_"
        f"Q{int(task['Q']):02d}_summary.csv"
    )


def _integer(value, fallback: int = -1) -> int:
    try:
        return int(float(value))
    except Exception:
        return fallback


def validate_membership(path: Path, q: int) -> tuple[bool, str]:
    if not path.exists():
        return False, "membership_missing"
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        return False, f"membership_read_error:{type(exc).__name__}"
    week_cols = [f"week_{week:02d}" for week in range(T_WEEKS)]
    if len(frame) != N_NODES or not set(week_cols).issubset(frame.columns):
        return False, "membership_shape_or_columns"
    if frame["node_id"].astype(int).tolist() != list(range(N_NODES)):
        return False, "membership_node_order"
    values = frame[week_cols].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        return False, "membership_non_numeric"
    if int(values.min().min()) < 1 or int(values.max().max()) > int(q):
        return False, "membership_label_range"
    return True, "PASS"


def validate_one(task: pd.Series, scope: str, deep: bool = False) -> dict:
    paths = scope_paths(scope)
    path = task_summary_path(task, paths)
    result = {
        "scope": scope,
        "task_index": int(task["task_index"]),
        "external_run_id": int(task["external_run_id"]),
        "Q": int(task["Q"]),
        "summary_path": str(path),
        "exists": path.exists(),
        "reusable": False,
        "reason": "missing",
    }
    if not path.exists():
        return result
    try:
        one = pd.read_csv(path)
    except Exception as exc:
        result["reason"] = f"read_error:{type(exc).__name__}"
        return result
    if len(one) != 1:
        result["reason"] = f"rows={len(one)}"
        return result
    row = one.iloc[0]
    checks = {
        "scenario": str(row.get("scenario_id", "")) == SCENARIO_ID,
        "condition": str(row.get("condition_id", "")) == "real-dunnhumby",
        "representation": str(row.get("representation", "")) == REPRESENTATION,
        "run": _integer(row.get("external_run_id")) == int(task["external_run_id"]),
        "fit_seed": _integer(row.get("fit_seed")) == int(task["fit_seed"]),
        "Q": _integer(row.get("Q")) == int(task["Q"]),
        "nstart": _integer(row.get("nstart")) == NSTART,
        "iter_max": _integer(row.get("iter_max")) == ITER_MAX,
        "nb_cores": _integer(row.get("nb_cores")) == 1,
        "overall_status": str(row.get("overall_status", "")) == "PASS",
        "validation_status": str(row.get("validation_status", "")) == "PASS",
    }
    if not all(checks.values()):
        result["reason"] = "metadata_or_status_mismatch"
        result["checks"] = checks
        return result
    membership = Path(str(row.get("membership_path", "")))
    transition = Path(str(row.get("transition_path", "")))
    checksum = Path(str(row.get("input_checksums_path", "")))
    if not membership.exists() or not transition.exists() or not checksum.exists():
        result["reason"] = "referenced_artifact_missing"
        return result
    if deep:
        ok, reason = validate_membership(membership, int(task["Q"]))
        if not ok:
            result["reason"] = reason
            return result
        checksums = pd.read_csv(checksum)
        if len(checksums) != T_WEEKS:
            result["reason"] = "input_checksum_week_count"
            return result
    result["reusable"] = True
    result["reason"] = "PASS_MATCH"
    result["slurm_array_job_id"] = str(row.get("slurm_array_job_id", ""))
    return result


def status(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.scope)
    audits = pd.DataFrame(
        [validate_one(task, args.scope, deep=False) for _, task in tasks.iterrows()]
    )
    reusable = audits["reusable"].astype(bool)
    retry_ids = audits.loc[~reusable, "task_index"].astype(int).tolist()
    paths = scope_paths(args.scope)
    spec = compact_array_spec(retry_ids)
    paths.retry_path.parent.mkdir(parents=True, exist_ok=True)
    paths.retry_path.write_text(spec + "\n", encoding="utf-8")
    by_q = (
        audits.groupby("Q")["reusable"]
        .agg(["sum", "count"])
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "status": "PASS" if not retry_ids else "IN_PROGRESS_OR_RETRY_REQUIRED",
        "scope": args.scope,
        "completed_PASS": int(reusable.sum()),
        "expected": len(tasks),
        "remaining_or_invalid": len(retry_ids),
        "completion_pct": round(100 * reusable.mean(), 2),
        "retry_array_spec": spec,
        "retry_spec_path": str(paths.retry_path),
        "by_Q": by_q,
    }
    print(json.dumps(report, indent=2))


def task_complete(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.scope)
    subset = tasks[tasks["task_index"].astype(int).eq(args.task_index)]
    if len(subset) != 1:
        raise RuntimeError(
            f"Expected one task_index={args.task_index}, found {len(subset)}"
        )
    audit = validate_one(subset.iloc[0], args.scope, deep=True)
    print(json.dumps(audit, indent=2))
    raise SystemExit(0 if audit["reusable"] else 1)


def collect_scope(scope: str) -> pd.DataFrame:
    tasks = load_tasks(scope)
    rows = []
    failures = []
    for _, task in tasks.iterrows():
        audit = validate_one(task, scope, deep=True)
        if not audit["reusable"]:
            failures.append(audit)
            continue
        one = pd.read_csv(audit["summary_path"])
        rows.append(one.iloc[0].to_dict())
    if failures:
        paths = scope_paths(scope)
        failure_path = paths.root / "tables/invalid_or_missing_tasks.csv"
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        raise RuntimeError(
            f"{len(failures)} {scope} tasks are missing/invalid; see {failure_path}"
        )
    frame = pd.DataFrame(rows)
    if len(frame) != len(tasks):
        raise RuntimeError("Collector row count mismatch")
    frame["Q"] = pd.to_numeric(frame["Q"], errors="raise").astype(int)
    frame["external_run_id"] = pd.to_numeric(
        frame["external_run_id"], errors="raise"
    ).astype(int)
    frame["ICL"] = pd.to_numeric(frame["ICL"], errors="raise")
    if not frame["overall_status"].eq("PASS").all():
        raise RuntimeError("Non-PASS result reached collector")
    return frame.sort_values(["external_run_id", "Q"]).reset_index(drop=True)


def select_by_icl(curve: pd.DataFrame, q_values: list[int]) -> pd.DataFrame:
    rows = []
    for run, group in curve.groupby("external_run_id", sort=True):
        observed = sorted(group["Q"].astype(int).unique())
        if observed != q_values:
            raise RuntimeError(
                f"Run {run} Q coverage mismatch: {observed}; expected {q_values}"
            )
        ranked = group.sort_values(
            ["ICL", "Q"], ascending=[False, True]
        ).reset_index(drop=True)
        best, second = ranked.iloc[0], ranked.iloc[1]
        rows.append(
            {
                "external_run_id": int(run),
                "fit_seed": int(best["fit_seed"]),
                "selected_Q": int(best["Q"]),
                "second_best_Q": int(second["Q"]),
                "ICL_best": float(best["ICL"]),
                "ICL_second": float(second["ICL"]),
                "ICL_gap_best_minus_second": float(
                    best["ICL"] - second["ICL"]
                ),
                "selected_task_index": int(best["task_index"]),
                "selected_membership_path": str(best["membership_path"]),
                "selected_transition_path": str(best["transition_path"]),
                "selected_slurm_array_job_id": str(
                    best.get("slurm_array_job_id", "")
                ),
            }
        )
    selected = pd.DataFrame(rows).sort_values("external_run_id")
    if len(selected) != len(RUNS):
        raise RuntimeError("Expected five ICL selections")
    return selected


def read_membership_vector(path: str) -> list[int]:
    frame = pd.read_csv(path)
    week_cols = [f"week_{week:02d}" for week in range(T_WEEKS)]
    if len(frame) != N_NODES or not set(week_cols).issubset(frame.columns):
        raise RuntimeError(f"Invalid selected membership shape: {path}")
    return [
        int(value)
        for row in frame[week_cols].itertuples(index=False, name=None)
        for value in row
    ]


def entropy(counts: Iterable[int]) -> float:
    values = [int(value) for value in counts if int(value) > 0]
    total = sum(values)
    if total == 0:
        return 0.0
    return -sum((value / total) * math.log(value / total) for value in values)


def nmi_vi(a: list[int], b: list[int]) -> tuple[float, float]:
    if len(a) != len(b) or not a:
        raise RuntimeError("Membership vectors must have equal non-zero length")
    ac = Counter(a)
    bc = Counter(b)
    joint = Counter(zip(a, b))
    n = len(a)
    ha = entropy(ac.values())
    hb = entropy(bc.values())
    mi = 0.0
    for (av, bv), count in joint.items():
        pxy = count / n
        mi += pxy * math.log(pxy / ((ac[av] / n) * (bc[bv] / n)))
    nmi = 1.0 if ha + hb == 0 else 2.0 * mi / (ha + hb)
    vi = ha + hb - 2.0 * mi
    return float(nmi), float(vi)


def selected_membership_stability(
    selected: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    vectors = {
        int(row.external_run_id): read_membership_vector(
            row.selected_membership_path
        )
        for row in selected.itertuples(index=False)
    }
    pair_rows = []
    for i, run_a in enumerate(RUNS):
        for run_b in RUNS[i + 1 :]:
            nmi, vi = nmi_vi(vectors[run_a], vectors[run_b])
            pair_rows.append(
                {
                    "external_run_id_a": run_a,
                    "external_run_id_b": run_b,
                    "nmi": nmi,
                    "vi": vi,
                }
            )
    pairs = pd.DataFrame(pair_rows)
    mean_vi = {
        run: float(
            pairs.loc[
                pairs["external_run_id_a"].eq(run)
                | pairs["external_run_id_b"].eq(run),
                "vi",
            ].mean()
        )
        for run in RUNS
    }
    medoid_run = min(RUNS, key=lambda run: (mean_vi[run], run))
    summary = {
        "n_pairs": len(pairs),
        "median_pairwise_nmi": float(pairs["nmi"].median()),
        "min_pairwise_nmi": float(pairs["nmi"].min()),
        "median_pairwise_vi": float(pairs["vi"].median()),
        "max_pairwise_vi": float(pairs["vi"].max()),
        "medoid_external_run_id": medoid_run,
        "medoid_rule": "lowest mean pairwise VI; lower external_run_id tie-break",
        "mean_vi_by_run": {str(k): v for k, v in mean_vi.items()},
    }
    return pairs, summary


def collect_base(_: argparse.Namespace) -> None:
    load_and_validate_lock()
    curve = collect_scope("base")
    curve.to_csv(BASE_CURVE_PATH, index=False)
    selected = select_by_icl(curve, BASE_Q_VALUES)
    selected.to_csv(BASE_SELECTED_PATH, index=False)
    q20 = curve[curve["Q"].eq(20)].set_index("external_run_id")["ICL"]
    q19 = curve[curve["Q"].eq(19)].set_index("external_run_id")["ICL"]
    delta = (q20 - q19).sort_index()
    selected_q20 = int(selected["selected_Q"].eq(20).sum())
    selection_rate = selected_q20 / len(RUNS)
    median_delta = float(delta.median())
    triggered_by_rate = selection_rate >= BOUNDARY_SELECTION_RATE_TRIGGER
    triggered_by_delta = median_delta > 0
    triggered = triggered_by_rate or triggered_by_delta
    report = {
        "status": "PASS",
        "stage": "real_production_Q2_Q20_native_ICL_selection",
        "n_tasks_PASS": len(curve),
        "n_selections": len(selected),
        "selected_Q_by_run": selected[
            [
                "external_run_id",
                "fit_seed",
                "selected_Q",
                "second_best_Q",
                "ICL_gap_best_minus_second",
            ]
        ].to_dict(orient="records"),
        "selected_Q_distribution": {
            str(int(q)): int(count)
            for q, count in selected["selected_Q"]
            .value_counts()
            .sort_index()
            .items()
        },
        "boundary_gate": {
            "boundary_Q": 20,
            "selected_Q20_count": selected_q20,
            "boundary_selection_rate": selection_rate,
            "selection_rate_trigger_gte": BOUNDARY_SELECTION_RATE_TRIGGER,
            "ICL20_minus_ICL19_by_run": {
                str(int(run)): float(value) for run, value in delta.items()
            },
            "median_ICL20_minus_ICL19": median_delta,
            "median_delta_trigger_gt": 0.0,
            "triggered_by_selection_rate": triggered_by_rate,
            "triggered_by_median_delta": triggered_by_delta,
            "boundary_extension_required": triggered,
        },
        "interpretation_permitted_now": not triggered,
        "next_action": (
            "PREPARE_Q21_Q25_EXTENSION"
            if triggered
            else "COLLECT_FINAL_WITHOUT_EXTENSION"
        ),
        "base_curve_path": str(BASE_CURVE_PATH),
        "base_selected_path": str(BASE_SELECTED_PATH),
    }
    write_json(BASE_COLLECT_REPORT, report)
    print(json.dumps(report, indent=2))


def prepare_extension(_: argparse.Namespace) -> None:
    lock = load_and_validate_lock()
    base = read_json(BASE_COLLECT_REPORT)
    gate = base.get("boundary_gate", {})
    if base.get("status") != "PASS":
        raise RuntimeError("Base collector is not PASS")
    if not gate.get("boundary_extension_required", False):
        raise RuntimeError(
            "Q21..25 extension is not triggered; post-hoc expansion is prohibited"
        )
    ensure_dirs(EXT_ROOT)
    existing = list((EXT_ROOT / "q_task_results").glob("*.csv"))
    if existing:
        raise RuntimeError(
            "Extension outputs already exist; use status/retry, not prepare"
        )
    tasks = build_tasks(
        EXT_Q_VALUES, EXT_ROOT, "real_boundary_extension_Q21_Q25_R5"
    )
    validate_task_manifest(
        tasks, EXT_Q_VALUES, "real_boundary_extension_Q21_Q25_R5"
    )
    tasks.to_csv(EXT_TASK_PATH, index=False)
    spec = compact_array_spec(tasks["task_index"])
    EXT_ARRAY_PATH.write_text(spec + "\n", encoding="utf-8")
    report = {
        "status": "PASS",
        "stage": "real_boundary_extension_manifest",
        "protocol_lock_sha256": lock["lock_sha256"],
        "trigger_evidence": gate,
        "q_values": EXT_Q_VALUES,
        "external_runs": RUNS,
        "n_tasks": len(tasks),
        "task_path": str(EXT_TASK_PATH),
        "array_spec_path": str(EXT_ARRAY_PATH),
        "array_spec": spec,
        "interpretation_started_before_extension": False,
    }
    write_json(EXT_PREPARE_REPORT, report)
    print(json.dumps(report, indent=2))


def collect_final(_: argparse.Namespace) -> None:
    lock = load_and_validate_lock()
    base_report = read_json(BASE_COLLECT_REPORT)
    if base_report.get("status") != "PASS":
        raise RuntimeError("Base collector is not PASS")
    base_curve = pd.read_csv(BASE_CURVE_PATH)
    extension_required = bool(
        base_report["boundary_gate"]["boundary_extension_required"]
    )
    if extension_required:
        extension = collect_scope("extension")
        extension.to_csv(
            EXT_ROOT / "tables/dsbm_real_q21_q25_icl_curve.csv", index=False
        )
        curve = pd.concat([base_curve, extension], ignore_index=True)
        q_values = BASE_Q_VALUES + EXT_Q_VALUES
    else:
        if list((EXT_ROOT / "q_task_results").glob("*.csv")):
            raise RuntimeError(
                "Extension results exist even though the locked gate did not fire"
            )
        curve = base_curve.copy()
        q_values = BASE_Q_VALUES
    curve["Q"] = pd.to_numeric(curve["Q"], errors="raise").astype(int)
    curve["ICL"] = pd.to_numeric(curve["ICL"], errors="raise")
    curve = curve.sort_values(["external_run_id", "Q"])
    selected = select_by_icl(curve, q_values)
    pairs, stability = selected_membership_stability(selected)
    final_qmax = max(q_values)
    qmax_icl = curve[curve["Q"].eq(final_qmax)].set_index(
        "external_run_id"
    )["ICL"]
    qprev_icl = curve[curve["Q"].eq(final_qmax - 1)].set_index(
        "external_run_id"
    )["ICL"]
    qmax_delta = (qmax_icl - qprev_icl).sort_index()
    qmax_selected_count = int(selected["selected_Q"].eq(final_qmax).sum())
    qmax_selected_rate = qmax_selected_count / len(RUNS)
    qmax_median_delta = float(qmax_delta.median())
    unresolved_q25_pressure = bool(
        extension_required
        and (
            qmax_selected_rate >= BOUNDARY_SELECTION_RATE_TRIGGER
            or qmax_median_delta > 0
        )
    )
    curve.to_csv(FINAL_CURVE_PATH, index=False)
    selected.to_csv(FINAL_SELECTED_PATH, index=False)
    pairs.to_csv(PAIRWISE_PATH, index=False)
    medoid_run = stability["medoid_external_run_id"]
    medoid = selected[
        selected["external_run_id"].astype(int).eq(int(medoid_run))
    ].iloc[0]
    report = {
        "status": "PASS",
        "stage": "real_final_native_ICL_selection_before_interpretation",
        "protocol_lock_sha256": lock["lock_sha256"],
        "boundary_extension_required": extension_required,
        "q_search_max_final": final_qmax,
        "n_tasks_combined": len(curve),
        "n_complete_selections": len(selected),
        "selected_Q_by_run": selected[
            [
                "external_run_id",
                "fit_seed",
                "selected_Q",
                "second_best_Q",
                "ICL_gap_best_minus_second",
                "selected_membership_path",
            ]
        ].to_dict(orient="records"),
        "selected_Q_distribution": {
            str(int(q)): int(count)
            for q, count in selected["selected_Q"]
            .value_counts()
            .sort_index()
            .items()
        },
        "membership_stability": stability,
        "final_upper_boundary_audit": {
            "Qmax": final_qmax,
            "selected_Qmax_count": qmax_selected_count,
            "selected_Qmax_rate": qmax_selected_rate,
            "ICL_Qmax_minus_previous_by_run": {
                str(int(run)): float(value)
                for run, value in qmax_delta.items()
            },
            "median_ICL_Qmax_minus_previous": qmax_median_delta,
            "unresolved_Q25_pressure_descriptive": unresolved_q25_pressure,
            "further_expansion_permitted": False,
            "interpretation": (
                "If Q25 pressure remains, disclose it as a limitation; the "
                "predeclared protocol permits no expansion beyond Q25."
            ),
        },
        "representative_sequence": {
            "rule": "medoid selected sequence by minimum mean pairwise VI",
            "external_run_id": int(medoid_run),
            "selected_Q": int(medoid["selected_Q"]),
            "membership_path": str(medoid["selected_membership_path"]),
        },
        "interpretation_permitted_now": True,
        "no_expansion_beyond_Q25": True,
        "paths": {
            "final_curve": str(FINAL_CURVE_PATH),
            "final_selected_Q": str(FINAL_SELECTED_PATH),
            "pairwise_membership": str(PAIRWISE_PATH),
        },
    }
    write_json(FINAL_REPORT, report)
    if extension_required:
        write_json(
            EXT_COLLECT_REPORT,
            {
                "status": "PASS",
                "n_extension_tasks_PASS": len(curve)
                - len(BASE_Q_VALUES) * len(RUNS),
                "final_selection_report": str(FINAL_REPORT),
            },
        )
    print(json.dumps(report, indent=2))


def self_test(_: argparse.Namespace) -> None:
    missing_sources = [str(path) for path in FROZEN_SOURCE_FILES if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(
            "Curated real-dSBM source files are missing: "
            + ", ".join(missing_sources)
        )
    base = build_tasks(
        BASE_Q_VALUES, BASE_ROOT, "real_production_Q2_Q20_R5"
    )
    validate_task_manifest(base, BASE_Q_VALUES, "real_production_Q2_Q20_R5")
    assert len(base) == 95
    assert base.groupby("external_run_id")["fit_seed"].nunique().eq(1).all()
    assert compact_array_spec(range(1, 96)) == "1-95"

    # Boundary gate arithmetic: one Q20 selection among five must trigger 20%.
    assert 1 / 5 >= BOUNDARY_SELECTION_RATE_TRIGGER

    # Pure-Python label-invariant information metrics.
    a = [1, 1, 2, 2]
    b = [2, 2, 1, 1]
    nmi, vi = nmi_vi(a, b)
    assert abs(nmi - 1.0) < 1e-12
    assert abs(vi) < 1e-12
    print(
        json.dumps(
            {
                "status": "PASS",
                "base_tasks": len(base),
                "seed_invariant_across_Q": True,
                "boundary_rate_one_of_five": 0.2,
                "permutation_invariant_nmi": nmi,
                "permutation_invariant_vi": vi,
                "source_paths_validated": True,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dunnhumby real dSBM production control"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--feasibility-array-job-id", required=True)

    sub.add_parser("prepare-base")

    status_parser = sub.add_parser("status")
    status_parser.add_argument("--scope", choices=["base", "extension"], required=True)

    complete = sub.add_parser("task-complete")
    complete.add_argument("--scope", choices=["base", "extension"], required=True)
    complete.add_argument("--task-index", type=int, required=True)

    sub.add_parser("collect-base")
    sub.add_parser("prepare-extension")
    sub.add_parser("collect-final")
    sub.add_parser("self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = {
        "freeze": freeze,
        "prepare-base": prepare_base,
        "status": status,
        "task-complete": task_complete,
        "collect-base": collect_base,
        "prepare-extension": prepare_extension,
        "collect-final": collect_final,
        "self-test": self_test,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
