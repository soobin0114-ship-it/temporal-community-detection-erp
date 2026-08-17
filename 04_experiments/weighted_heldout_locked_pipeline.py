#!/usr/bin/env python3
"""Blind weighted held-out fitting and corrected scoring at frozen locks.

Fit commands never read ground truth.  Scoring is enabled only by the
integrated protocol lock and reuses the common corrected C6/C7, D3.13 and
diagnostic implementation used for the binary held-out track.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import binary_heldout_corrected_scoring as scoring
import c6_corrected_six_profile_diagnostics as common
import phase2_v4_protocol as protocol


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "03_experiments" / "phase2_weighted_heldout_locked"
CONFIGS = BASE / "configs"
LOUVAIN_ROOT = BASE / "louvain"
MUCHA_ROOT = BASE / "mucha"
DSBM_ROOT = BASE / "dsbm"
SCORING_ROOT = BASE / "corrected_scoring"
TABLES = SCORING_ROOT / "tables"
REPORTS = SCORING_ROOT / "reports"
RUNS = SCORING_ROOT / "runs"
LOGS = BASE / "logs"

FREEZE = ROOT / "03_experiments/phase2_integrated_protocol_lock/reports/integrated_protocol_lock.json"
TEST_MANIFEST = protocol.DATA_DIR / "scenario_manifest_v4.csv"
LOUVAIN_TASKS = CONFIGS / "weighted_heldout_louvain_tasks.csv"
MUCHA_TASKS = CONFIGS / "weighted_heldout_mucha_tasks.csv"
DSBM_TASKS = CONFIGS / "weighted_heldout_dsbm_q_tasks.csv"
SCORING_MANIFEST = CONFIGS / "weighted_heldout_locked_memberships.csv"
PREP_REPORT = REPORTS / "weighted_heldout_fit_manifest_report.json"
SCORING_PREFLIGHT = REPORTS / "weighted_heldout_scoring_preflight.json"
FINAL_REPORT = REPORTS / "weighted_heldout_corrected_scoring_report.json"

GAMMA_LOUVAIN = 0.55
GAMMA_MUCHA = 1.75
ALPHA_MUCHA = 0.05
Q_VALUES = list(range(2, 15))
LOUVAIN_SEEDS = list(protocol.LOUVAIN_SEEDS)
MUCHA_REPEATS = [1, 2, 3, 4, 5]
DSBM_RUNS = [1, 2, 3]


def ensure_dirs() -> None:
    for path in (
        CONFIGS,
        LOUVAIN_ROOT / "task_results",
        LOUVAIN_ROOT / "memberships",
        MUCHA_ROOT / "task_results",
        MUCHA_ROOT / "memberships",
        DSBM_ROOT / "q_task_results",
        DSBM_ROOT / "q_memberships",
        DSBM_ROOT / "q_transition_matrices",
        TABLES,
        REPORTS,
        RUNS,
        LOGS,
    ):
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> Path:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with require(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for name in (
        "weighted_heldout_locked_pipeline.py",
        "binary_heldout_corrected_scoring.py",
        "phase2_supervisor_diagnostics.py",
        "phase2_symmetric_node_f1.py",
        "phase2_step06_pilot5_v9_gate_FF.py",
        "phase2_c7_adapter_v9_FF.py",
        "phase2_v9_event_f1_evaluator_FF.py",
    ):
        digest.update(name.encode())
        digest.update(require(ROOT / "02_code" / name).read_bytes())
    return digest.hexdigest()


def load_freeze() -> dict:
    lock = json.loads(require(FREEZE).read_text(encoding="utf-8"))
    if lock.get("status") != "PASS" or lock.get("held_out_open_authorized") is not True:
        raise RuntimeError("Integrated protocol lock does not authorize held-out")
    weighted = lock["method_locks"]["weighted"]
    if not math.isclose(float(weighted["louvain"]["gamma"]), GAMMA_LOUVAIN):
        raise RuntimeError("Weighted Louvain freeze mismatch")
    if not (
        math.isclose(float(weighted["mucha"]["gamma"]), GAMMA_MUCHA)
        and math.isclose(float(weighted["mucha"]["alpha"]), ALPHA_MUCHA)
    ):
        raise RuntimeError("Weighted Mucha freeze mismatch")
    dsbm = weighted["dsbm_native"]
    if int(dsbm["Q_min"]) != 2 or int(dsbm["Q_max"]) != 14:
        raise RuntimeError("Weighted dynSBM freeze mismatch")
    return lock


def test_scenarios() -> pd.DataFrame:
    frame = pd.read_csv(require(TEST_MANIFEST), low_memory=False)
    frame = frame.loc[
        frame["status"].eq("PASS") & frame["split"].eq("test")
    ].copy()
    if len(frame) != 54 or frame["condition_id"].nunique() != 9:
        raise RuntimeError("Expected 54 held-out scenarios across nine conditions")
    order = {
        name: index
        for index, name in enumerate(
            [
                "easy-sparse", "easy-mod", "easy-dense",
                "mid-sparse", "mid-mod", "mid-dense",
                "hard-sparse", "hard-mod", "hard-dense",
            ],
            start=1,
        )
    }
    frame["condition_index"] = frame["condition_id"].map(order)
    if frame["condition_index"].isna().any():
        raise RuntimeError("Unexpected held-out condition")
    return frame.sort_values(["condition_index", "seed_num"]).reset_index(drop=True)


def graph_path(split: str, scenario_id: str, week: int) -> Path:
    return ROOT / f"01_data/synthetic/case2/{split}/graphs/{scenario_id}_week{week:02d}_edges.csv"


def scenario_weight_stats(split: str, scenario_id: str) -> dict[str, float]:
    positive = []
    total = 0.0
    degree = []
    for week in range(protocol.T_WEEKS):
        edges = pd.read_csv(require(graph_path(split, scenario_id, week)))
        if "weight" not in edges:
            raise RuntimeError(f"Missing weight column: {scenario_id}, week {week}")
        weights = edges["weight"].astype(float).to_numpy()
        if len(weights) == 0 or not np.isfinite(weights).all() or (weights <= 0).any():
            raise RuntimeError(f"Invalid held-out weights: {scenario_id}, week {week}")
        positive.extend(weights.tolist())
        total += float(weights.sum())
        degree.append(2 * len(edges) / protocol.N_NODES)
    return {
        "scenario_weight_scale": float(np.median(positive)),
        "total_intralayer_weight": total,
        "mean_intralayer_degree": float(np.mean(degree)),
    }


def prepare() -> None:
    ensure_dirs()
    lock = load_freeze()
    scenarios = test_scenarios()
    stats = {
        str(row.scenario_id): scenario_weight_stats("test", str(row.scenario_id))
        for row in scenarios.itertuples(index=False)
    }

    louvain_rows = []
    for task_index, row in enumerate(scenarios.itertuples(index=False), start=1):
        louvain_rows.append(
            {
                "task_index": task_index,
                "scenario_id": row.scenario_id,
                "condition_id": row.condition_id,
                "condition_index": int(row.condition_index),
                "split": "test",
                "mu": float(row.mu),
                "sparsity": row.sparsity,
                "seed_num": int(row.seed_num),
                "representation": "weighted",
                "method": "louvain",
                "gamma": GAMMA_LOUVAIN,
                "n_repeats": len(LOUVAIN_SEEDS),
                "output_dir": str(LOUVAIN_ROOT),
                "blind_fit_only": True,
            }
        )
    pd.DataFrame(louvain_rows).to_csv(LOUVAIN_TASKS, index=False)

    mucha_rows = []
    task_index = 0
    for row in scenarios.itertuples(index=False):
        values = stats[str(row.scenario_id)]
        omega = ALPHA_MUCHA * values["scenario_weight_scale"]
        for repeat_id in MUCHA_REPEATS:
            task_index += 1
            algorithm_seed = (
                200_000_000
                + int(row.condition_index) * 1_000_000
                + int(row.seed_num) * 10_000
                + repeat_id
            )
            mucha_rows.append(
                {
                    "task_index": task_index,
                    "scenario_id": row.scenario_id,
                    "condition_id": row.condition_id,
                    "condition_index": int(row.condition_index),
                    "split": "test",
                    "mu": float(row.mu),
                    "sparsity": row.sparsity,
                    "data_seed": row.seed,
                    "data_seed_number": int(row.seed_num),
                    "representation": "weighted",
                    "representation_offset": 200_000_000,
                    "method": "mucha",
                    "method_variant": "genlouvain_22_weighted_locked_heldout",
                    "calibration_stage": "weighted_heldout_blind_fit",
                    "input_graph_dir": "01_data/synthetic/case2/test/graphs",
                    "output_dir": str(MUCHA_ROOT),
                    "gamma": GAMMA_MUCHA,
                    "gamma_index": 175,
                    "alpha": ALPHA_MUCHA,
                    "alpha_index": 5,
                    "omega": omega,
                    "repeat_id": repeat_id,
                    "algorithm_seed": algorithm_seed,
                    "randmove": "moverandw",
                    "mean_intralayer_degree": values["mean_intralayer_degree"],
                    "scenario_weight_scale": values["scenario_weight_scale"],
                    "total_intralayer_weight": values["total_intralayer_weight"],
                    "total_interslice_weight": omega * protocol.N_NODES * (protocol.T_WEEKS - 1),
                    "interslice_to_intralayer_ratio": (
                        omega * protocol.N_NODES * (protocol.T_WEEKS - 1)
                        / values["total_intralayer_weight"]
                    ),
                    "blind_fit_only": True,
                }
            )
    mucha = pd.DataFrame(mucha_rows)
    if mucha["algorithm_seed"].duplicated().any():
        raise RuntimeError("Weighted held-out Mucha seed collision")
    mucha.to_csv(MUCHA_TASKS, index=False)

    dsbm_rows = []
    task_index = repeat_task_index = 0
    for external_run_id in DSBM_RUNS:
        for row in scenarios.itertuples(index=False):
            repeat_task_index += 1
            base_seed = (
                700_000
                + int(row.condition_index) * 10_000
                + int(row.seed_num) * 100
                + external_run_id
            )
            for q in Q_VALUES:
                task_index += 1
                dsbm_rows.append(
                    {
                        "task_index": task_index,
                        "repeat_task_index": repeat_task_index,
                        "scenario_id": row.scenario_id,
                        "condition_id": row.condition_id,
                        "condition_index": int(row.condition_index),
                        "split": "test",
                        "mu": float(row.mu),
                        "sparsity": row.sparsity,
                        "seed": row.seed,
                        "seed_num": int(row.seed_num),
                        "representation": "weighted",
                        "method": "dsbm",
                        "method_variant": "dsbm_continuous_weighted_locked_heldout",
                        "calibration_stage": "weighted_heldout_blind_fit",
                        "external_run_id": external_run_id,
                        "base_fit_seed": base_seed,
                        "fit_seed": base_seed * 100 + q,
                        "Q": q,
                        "Qmin": q,
                        "Qmax": q,
                        "nstart": 5,
                        "perturbation_rate": 0.2,
                        "iter_max": 50,
                        "nb_cores": 1,
                        "input_graph_dir": "01_data/synthetic/case2/test/graphs",
                        "output_dir": str(DSBM_ROOT),
                        "blind_fit_only": True,
                    }
                )
    dsbm = pd.DataFrame(dsbm_rows)
    if dsbm["fit_seed"].duplicated().any() or len(dsbm) != 2106:
        raise RuntimeError("Weighted held-out dynSBM manifest/seed audit failed")
    dsbm.to_csv(DSBM_TASKS, index=False)

    report = {
        "status": "PASS",
        "scope": "Locked weighted held-out blind fit manifests",
        "integrated_lock_sha256": sha256(FREEZE),
        "held_out_ground_truth_metrics_computed": False,
        "weighted_role": lock["method_locks"]["weighted"]["role"],
        "louvain_array_tasks": 54,
        "louvain_fits": 540,
        "mucha_tasks_and_fits": 270,
        "dsbm_tasks_and_fits": 2106,
        "total_fits": 2916,
        "locks": {
            "louvain_gamma": GAMMA_LOUVAIN,
            "mucha_gamma": GAMMA_MUCHA,
            "mucha_alpha": ALPHA_MUCHA,
            "dsbm_Q": Q_VALUES,
        },
        "manifests": {
            "louvain": str(LOUVAIN_TASKS),
            "mucha": str(MUCHA_TASKS),
            "dsbm": str(DSBM_TASKS),
        },
        "manifest_sha256": {
            "louvain": sha256(LOUVAIN_TASKS),
            "mucha": sha256(MUCHA_TASKS),
            "dsbm": sha256(DSBM_TASKS),
        },
    }
    common.atomic_json(report, PREP_REPORT)
    print(json.dumps(report, indent=2))


def load_weighted_graph(scenario_id: str, week: int):
    import networkx as nx

    edges = pd.read_csv(require(graph_path("test", scenario_id, week)))
    graph = nx.Graph()
    graph.add_nodes_from(range(protocol.N_NODES))
    graph.add_weighted_edges_from(
        zip(
            edges["source"].astype(int),
            edges["target"].astype(int),
            edges["weight"].astype(float),
        )
    )
    return graph


def run_louvain_task(task_index: int) -> None:
    from networkx.algorithms.community import louvain_communities

    ensure_dirs()
    tasks = pd.read_csv(require(LOUVAIN_TASKS))
    hit = tasks.loc[tasks["task_index"].astype(int).eq(task_index)]
    if len(hit) != 1:
        raise RuntimeError(f"Expected one weighted Louvain task {task_index}")
    task = hit.iloc[0]
    if not math.isclose(float(task["gamma"]), GAMMA_LOUVAIN):
        raise RuntimeError("Weighted Louvain task lock mismatch")
    graphs = [
        load_weighted_graph(str(task["scenario_id"]), week)
        for week in range(protocol.T_WEEKS)
    ]
    rows = []
    started = time.time()
    for seed in LOUVAIN_SEEDS:
        columns = {"node_id": list(range(protocol.N_NODES))}
        for week, graph in enumerate(graphs):
            if graph.number_of_edges() == 0:
                communities = [{node} for node in graph.nodes()]
            else:
                communities = louvain_communities(
                    graph,
                    weight="weight",
                    resolution=GAMMA_LOUVAIN,
                    seed=int(seed),
                )
            labels = [-1] * protocol.N_NODES
            for label, members in enumerate(communities):
                for node in members:
                    labels[int(node)] = label
            columns[f"week_{week:02d}"] = labels
        membership = pd.DataFrame(columns)
        path = LOUVAIN_ROOT / "memberships" / f"task_{task_index:04d}_seed_{int(seed):03d}_membership.csv"
        membership.to_csv(path, index=False)
        rows.append(
            {
                "task_index": task_index,
                "scenario_id": task["scenario_id"],
                "condition_id": task["condition_id"],
                "split": "test",
                "representation": "weighted",
                "gamma": GAMMA_LOUVAIN,
                "algorithm_seed": int(seed),
                "membership_path": str(path),
                "overall_status": "PASS",
            }
        )
    summary = pd.DataFrame(rows)
    summary["runtime_task_seconds"] = time.time() - started
    out = LOUVAIN_ROOT / "task_results" / f"task_{task_index:04d}_summary.csv"
    summary.to_csv(out, index=False)
    print(json.dumps({"status": "PASS", "task_index": task_index, "n_fits": len(rows)}))


def task_summary(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(require(path), low_memory=False)
    if frame.empty:
        raise RuntimeError(f"Empty summary: {path}")
    return frame


def build_scoring_manifest() -> None:
    ensure_dirs()
    load_freeze()
    rows = []

    louvain = pd.read_csv(require(LOUVAIN_TASKS))
    for task in louvain.itertuples(index=False):
        summary = task_summary(
            LOUVAIN_ROOT / "task_results" / f"task_{int(task.task_index):04d}_summary.csv"
        )
        if len(summary) != 10 or not summary["overall_status"].eq("PASS").all():
            raise RuntimeError(f"Weighted Louvain output failed: task {task.task_index}")
        for item in summary.itertuples(index=False):
            rows.append(
                {
                    "profile": "weighted_louvain",
                    "condition_id": task.condition_id,
                    "scenario_id": task.scenario_id,
                    "split": "test",
                    "repeat_key": int(item.algorithm_seed),
                    "membership_path": item.membership_path,
                    "fit_task_index": int(task.task_index),
                    "selected_Q": np.nan,
                    "selection_value": np.nan,
                }
            )

    mucha = pd.read_csv(require(MUCHA_TASKS))
    for task in mucha.itertuples(index=False):
        summary = task_summary(
            MUCHA_ROOT / "task_results" / f"task_{int(task.task_index):04d}_summary.csv"
        )
        if len(summary) != 1 or str(summary.iloc[0]["overall_status"]) != "PASS":
            raise RuntimeError(f"Weighted Mucha output failed: task {task.task_index}")
        rows.append(
            {
                "profile": "weighted_mucha",
                "condition_id": task.condition_id,
                "scenario_id": task.scenario_id,
                "split": "test",
                "repeat_key": int(task.repeat_id),
                "membership_path": str(
                    MUCHA_ROOT / "memberships" / f"task_{int(task.task_index):04d}_membership.csv"
                ),
                "fit_task_index": int(task.task_index),
                "selected_Q": np.nan,
                "selection_value": np.nan,
            }
        )

    dsbm_tasks = pd.read_csv(require(DSBM_TASKS))
    summaries = []
    for task in dsbm_tasks.itertuples(index=False):
        path = DSBM_ROOT / "q_task_results" / (
            f"task_{int(task.task_index):04d}_repeat_{int(task.repeat_task_index):04d}_"
            f"Q{int(task.Q):02d}_summary.csv"
        )
        summary = task_summary(path)
        if len(summary) != 1 or str(summary.iloc[0]["overall_status"]) != "PASS":
            raise RuntimeError(f"Weighted dynSBM output failed: {path}")
        summaries.append(summary.iloc[0].to_dict())
    all_q = pd.DataFrame(summaries)
    q_audit = []
    for repeat_index, group in all_q.groupby("repeat_task_index"):
        if sorted(group["Q"].astype(int).unique()) != Q_VALUES:
            raise RuntimeError(f"Incomplete Q2..14 sweep: {repeat_index}")
        best = float(group["ICL"].max())
        selected = group.loc[
            (group["ICL"].astype(float) - best).abs().le(1e-8)
        ].sort_values("Q").iloc[0]
        rows.append(
            {
                "profile": "weighted_dsbm_native",
                "condition_id": selected["condition_id"],
                "scenario_id": selected["scenario_id"],
                "split": "test",
                "repeat_key": int(selected["external_run_id"]),
                "membership_path": selected["membership_path"],
                "fit_task_index": int(selected["task_index"]),
                "selected_Q": int(selected["Q"]),
                "selection_value": best,
            }
        )
        q_audit.append(
            {
                "repeat_task_index": int(repeat_index),
                "scenario_id": selected["scenario_id"],
                "condition_id": selected["condition_id"],
                "external_run_id": int(selected["external_run_id"]),
                "selected_Q": int(selected["Q"]),
                "selected_ICL": best,
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.insert(0, "row_id", np.arange(1, len(manifest) + 1))
    expected = {"weighted_louvain": 540, "weighted_mucha": 270, "weighted_dsbm_native": 162}
    for profile_name, count in expected.items():
        hit = manifest.loc[manifest["profile"].eq(profile_name)]
        if len(hit) != count or hit["scenario_id"].nunique() != 54:
            raise RuntimeError(f"{profile_name}: scoring coverage mismatch")
    if manifest.duplicated(["profile", "scenario_id", "repeat_key"]).any():
        raise RuntimeError("Duplicate weighted scoring membership")
    for value in manifest["membership_path"]:
        require(Path(str(value)))
    manifest["freeze_sha256"] = sha256(FREEZE)
    manifest["source_sha256"] = source_hash()
    common.atomic_csv(manifest, SCORING_MANIFEST)
    common.atomic_csv(pd.DataFrame(q_audit), TABLES / "weighted_heldout_dsbm_Q_selection.csv")
    report = {
        "status": "PASS",
        "scope": "Locked weighted held-out scoring preflight",
        "n_rows": len(manifest),
        "profile_counts": manifest["profile"].value_counts().to_dict(),
        "all_fit_outputs_PASS": True,
        "all_membership_paths_valid": True,
        "integrated_lock_sha256": sha256(FREEZE),
        "weighted_role": "robustness_sensitivity_track",
        "manifest": str(SCORING_MANIFEST),
        "manifest_sha256": sha256(SCORING_MANIFEST),
    }
    common.atomic_json(report, SCORING_PREFLIGHT)
    print(json.dumps(report, indent=2))


def configure_scoring() -> None:
    scoring.BASE = SCORING_ROOT
    scoring.CONFIGS = CONFIGS
    scoring.RUNS = RUNS
    scoring.TABLES = TABLES
    scoring.REPORTS = REPORTS
    scoring.LOGS = LOGS
    scoring.MANIFEST = SCORING_MANIFEST
    scoring.FREEZE_REPORT = FREEZE
    scoring.FINAL_REPORT = FINAL_REPORT
    scoring.PROFILES = ["weighted_louvain", "weighted_mucha", "weighted_dsbm_native"]
    scoring.PRIMARY_PROFILES = list(scoring.PROFILES)
    scoring.SECONDARY_PROFILES = []
    scoring.EXPECTED_COUNTS = {
        "weighted_louvain": 540,
        "weighted_mucha": 270,
        "weighted_dsbm_native": 162,
    }
    scoring.EXPECTED_REPEATS = {
        "weighted_louvain": 10,
        "weighted_mucha": 5,
        "weighted_dsbm_native": 3,
    }
    scoring.OUTPUT_PREFIX = "weighted_heldout"
    scoring.TRACK_LABEL = "weighted"
    scoring.PAIRED_CONTRASTS = (
        ("weighted_mucha", "weighted_louvain"),
        ("weighted_dsbm_native", "weighted_louvain"),
        ("weighted_dsbm_native", "weighted_mucha"),
    )
    scoring.source_hash = source_hash


def self_test() -> None:
    if len(Q_VALUES) != 13 or len(LOUVAIN_SEEDS) != 10:
        raise AssertionError("Weighted held-out fixed design changed")
    scoring.self_test()
    print("ALL WEIGHTED HELD-OUT LOCKED PIPELINE TESTS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "self-test",
            "prepare",
            "run-louvain-task",
            "scoring-preflight",
            "score-shard",
            "merge",
            "summarise",
        ],
    )
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--n-shards", type=int, default=120)
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "prepare":
        prepare()
    elif args.command == "run-louvain-task":
        if args.task_index is None:
            raise RuntimeError("--task-index required")
        run_louvain_task(args.task_index)
    elif args.command == "scoring-preflight":
        build_scoring_manifest()
    else:
        configure_scoring()
        if args.command == "score-shard":
            if args.run_id is None or args.shard_id is None:
                raise RuntimeError("--run-id/--shard-id required")
            scoring.score_shard(args.run_id, args.shard_id, args.n_shards)
        elif args.command == "merge":
            if args.run_id is None:
                raise RuntimeError("--run-id required")
            scoring.merge(args.run_id, args.n_shards)
        else:
            scoring.summarise()


if __name__ == "__main__":
    main()
