#!/usr/bin/env python3
"""Binary held-out blind fit preparation and fit-only workers.

This stage intentionally generates method predictions only. It does not read
held-out ground truth and it does not compute Event-F1, NMI, VI, ARI, rankings,
or any other held-out performance metric. Scoring is reserved for the integrated
protocol lock.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_v4_protocol as protocol


METHOD_ROOT = protocol.PROJECT_ROOT / "03_experiments" / "phase2_binary_heldout_blind_fit"
CONFIG_DIR = METHOD_ROOT / "configs"
TABLE_DIR = METHOD_ROOT / "tables"
REPORT_DIR = METHOD_ROOT / "reports"
LOG_DIR = METHOD_ROOT / "logs"

LOUVAIN_ROOT = METHOD_ROOT / "louvain"
LOUVAIN_RESULT_DIR = LOUVAIN_ROOT / "task_results"
LOUVAIN_MEMBERSHIP_DIR = LOUVAIN_ROOT / "memberships"

MUCHA_ROOT = METHOD_ROOT / "mucha"
MUCHA_RESULT_DIR = MUCHA_ROOT / "task_results"
MUCHA_MEMBERSHIP_DIR = MUCHA_ROOT / "memberships"

DSBM_ROOT = METHOD_ROOT / "dsbm"
DSBM_RESULT_DIR = DSBM_ROOT / "q_task_results"
DSBM_MEMBERSHIP_DIR = DSBM_ROOT / "q_memberships"
DSBM_TRANSITION_DIR = DSBM_ROOT / "q_transition_matrices"

LOUVAIN_TASK_PATH = CONFIG_DIR / "binary_heldout_louvain_fit_tasks.csv"
MUCHA_TASK_PATH = CONFIG_DIR / "binary_heldout_mucha_fit_tasks.csv"
DSBM_TASK_PATH = CONFIG_DIR / "binary_heldout_dsbm_q_tasks.csv"

LOUVAIN_SPEC_PATH = TABLE_DIR / "binary_heldout_louvain_array_spec.txt"
MUCHA_SPEC_PATH = TABLE_DIR / "binary_heldout_mucha_array_spec.txt"
DSBM_SPEC_PATH = TABLE_DIR / "binary_heldout_dsbm_array_spec.txt"
REPORT_PATH = REPORT_DIR / "binary_heldout_blind_fit_manifest_report.json"

CONDITION_ORDER = [
    "easy-sparse",
    "easy-mod",
    "easy-dense",
    "mid-sparse",
    "mid-mod",
    "mid-dense",
    "hard-sparse",
    "hard-mod",
    "hard-dense",
]

N_NODES = protocol.N_NODES
T_WEEKS = protocol.T_WEEKS
LOUVAIN_LOCKED_GAMMA = 0.60
MUCHA_LOCKED_GAMMA = 0.60
MUCHA_LOCKED_ALPHA = 0.25
MUCHA_LOCKED_GAMMA_INDEX = 7
MUCHA_LOCKED_ALPHA_INDEX = 2
MUCHA_REPEATS = [1, 2, 3, 4, 5]
DSBM_Q_VALUES = list(range(2, 13))
DSBM_EXTERNAL_RUNS = [1, 2, 3]
DSBM_NSTART = 5
DSBM_ITER_MAX = 50
DSBM_PERTURBATION_RATE = 0.2


def ensure_dirs() -> None:
    for path in (
        CONFIG_DIR,
        TABLE_DIR,
        REPORT_DIR,
        LOG_DIR,
        LOUVAIN_RESULT_DIR,
        LOUVAIN_MEMBERSHIP_DIR,
        MUCHA_RESULT_DIR,
        MUCHA_MEMBERSHIP_DIR,
        DSBM_RESULT_DIR,
        DSBM_MEMBERSHIP_DIR,
        DSBM_TRANSITION_DIR,
        DSBM_ROOT / "logs",
    ):
        path.mkdir(parents=True, exist_ok=True)
    marker = METHOD_ROOT / "DO_NOT_OPEN_OUTPUTS_UNTIL_INTEGRATED_PROTOCOL_LOCK.txt"
    if not marker.exists():
        marker.write_text(
            "\n".join(
                [
                    "Binary held-out blind fit-only outputs.",
                    "",
                    "Do not open membership files, task summaries, ICL curves,",
                    "method outputs, or any derived held-out prediction content until",
                    "the integrated binary+weighted protocol lock is recorded.",
                    "",
                    "Allowed before lock:",
                    "- Slurm state checks",
                    "- runtime / memory / failure monitoring via sacct/squeue",
                    "- file-count completion checks only",
                    "",
                    "Forbidden before lock:",
                    "- Event-F1, NMI, VI, ARI, or method-ranking summaries",
                    "- inspecting prediction memberships or task summary contents",
                    "- selecting, changing, or interpreting parameters using held-out outputs",
                ]
            )
            + "\n",
            encoding="utf-8",
        )


def compact_array_spec(values: list[int]) -> str:
    if not values:
        return ""
    values = sorted(set(int(v) for v in values))
    ranges: list[str] = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = value
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def load_test_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(protocol.DATA_DIR / "scenario_manifest_v4.csv")
    manifest = manifest[manifest["status"].eq("PASS") & manifest["split"].eq("test")].copy()
    if len(manifest) != 54:
        raise RuntimeError(f"Expected 54 held-out test scenarios, found {len(manifest)}")
    missing_conditions = sorted(set(manifest["condition_id"]) - set(CONDITION_ORDER))
    if missing_conditions:
        raise RuntimeError(f"Unexpected condition_id values: {missing_conditions}")
    manifest["condition_index"] = manifest["condition_id"].map(
        {condition: i + 1 for i, condition in enumerate(CONDITION_ORDER)}
    )
    return manifest.sort_values(["condition_index", "seed_num", "scenario_id"]).reset_index(drop=True)


def binary_npz_path(split: str, scenario_id: str, week: int) -> Path:
    return (
        protocol.PHASE2_ROOT
        / "binary_inputs"
        / split
        / scenario_id
        / f"{scenario_id}_week{week:02d}_binary_edges.npz"
    )


def binary_inputs_complete(manifest: pd.DataFrame) -> tuple[int, int]:
    total = len(manifest) * T_WEEKS
    existing = 0
    for row in manifest.itertuples(index=False):
        for week in range(T_WEEKS):
            if binary_npz_path(str(row.split), str(row.scenario_id), week).exists():
                existing += 1
    return existing, total


def scenario_binary_stats(sparsity: str) -> dict[str, float]:
    avg_degree_by_sparsity = {
        "sparse": 5.0,
        "moderate": 10.0,
        "dense": 20.0,
    }
    if sparsity not in avg_degree_by_sparsity:
        raise RuntimeError(f"Unexpected sparsity value for held-out metadata: {sparsity}")
    avg_degree = avg_degree_by_sparsity[sparsity]
    target_edges_per_week = int(round(N_NODES * avg_degree / 2.0))
    total_edges = target_edges_per_week * T_WEEKS
    return {
        "mean_intralayer_degree": float(avg_degree),
        "total_intralayer_binary_weight": float(total_edges),
    }


def mucha_seed(condition_index: int, data_seed_number: int, repeat_id: int) -> int:
    seed = (
        2_000_000
        + int(condition_index) * 100_000
        + int(data_seed_number) * 1_000
        + MUCHA_LOCKED_GAMMA_INDEX * 100
        + MUCHA_LOCKED_ALPHA_INDEX * 10
        + (int(repeat_id) - 1)
    )
    if not (0 <= seed < 2**32):
        raise RuntimeError(f"Mucha seed outside MATLAB rng range: {seed}")
    return seed


def prepare() -> None:
    ensure_dirs()
    manifest = load_test_manifest()
    binary_existing, binary_total = binary_inputs_complete(manifest)

    louvain_rows = []
    for task_index, row in enumerate(manifest.itertuples(index=False), start=1):
        louvain_rows.append(
            {
                "task_index": task_index,
                "scenario_id": row.scenario_id,
                "condition_id": row.condition_id,
                "condition_index": int(row.condition_index),
                "split": row.split,
                "mu": float(row.mu),
                "sparsity": row.sparsity,
                "seed": row.seed,
                "seed_num": int(row.seed_num),
                "representation": "binary",
                "method": "louvain",
                "method_variant": "static_louvain_binary_blind_heldout",
                "calibration_stage": "heldout_blind_fit_only",
                "gamma": LOUVAIN_LOCKED_GAMMA,
                "n_louvain_seeds": len(protocol.LOUVAIN_SEEDS),
                "output_dir": str(LOUVAIN_ROOT).replace("\\", "/"),
                "blind_fit_only": True,
                "no_ground_truth_metrics": True,
            }
        )
    louvain = pd.DataFrame(louvain_rows)
    louvain.to_csv(LOUVAIN_TASK_PATH, index=False)
    LOUVAIN_SPEC_PATH.write_text(compact_array_spec(louvain["task_index"].tolist()), encoding="utf-8")

    mucha_rows = []
    stats_cache: dict[str, dict[str, float]] = {}
    task_index = 0
    for row in manifest.itertuples(index=False):
        key = str(row.sparsity)
        if key not in stats_cache:
            stats_cache[key] = scenario_binary_stats(key)
        intralayer_total = stats_cache[key]["total_intralayer_binary_weight"]
        for repeat_id in MUCHA_REPEATS:
            task_index += 1
            omega = MUCHA_LOCKED_ALPHA
            interslice_total = omega * N_NODES * (T_WEEKS - 1)
            mucha_rows.append(
                {
                    "task_index": task_index,
                    "scenario_id": row.scenario_id,
                    "condition_id": row.condition_id,
                    "condition_index": int(row.condition_index),
                    "split": row.split,
                    "mu": float(row.mu),
                    "sparsity": row.sparsity,
                    "data_seed": row.seed,
                    "data_seed_number": int(row.seed_num),
                    "representation": "binary",
                    "representation_offset": 0,
                    "method": "mucha",
                    "method_variant": "genlouvain_22_binary_blind_heldout",
                    "calibration_stage": "heldout_blind_fit_only",
                    "input_graph_dir": str(Path("01_data") / "synthetic" / "case2" / str(row.split) / "graphs"),
                    "output_dir": str(MUCHA_ROOT).replace("\\", "/"),
                    "gamma": MUCHA_LOCKED_GAMMA,
                    "gamma_index": MUCHA_LOCKED_GAMMA_INDEX,
                    "alpha": MUCHA_LOCKED_ALPHA,
                    "alpha_index": MUCHA_LOCKED_ALPHA_INDEX,
                    "omega": omega,
                    "repeat_id": int(repeat_id),
                    "algorithm_seed": mucha_seed(int(row.condition_index), int(row.seed_num), int(repeat_id)),
                    "randmove": "moverandw",
                    "mean_intralayer_degree": stats_cache[key]["mean_intralayer_degree"],
                    "total_intralayer_binary_weight": intralayer_total,
                    "total_interslice_weight": interslice_total,
                    "interslice_to_intralayer_ratio": interslice_total / intralayer_total if intralayer_total else np.nan,
                    "blind_fit_only": True,
                    "no_ground_truth_metrics": True,
                }
            )
    mucha = pd.DataFrame(mucha_rows)
    mucha.to_csv(MUCHA_TASK_PATH, index=False)
    MUCHA_SPEC_PATH.write_text(compact_array_spec(mucha["task_index"].tolist()), encoding="utf-8")

    dsbm_rows = []
    repeat_task_index = 0
    task_index = 0
    for external_run_id in DSBM_EXTERNAL_RUNS:
        for row in manifest.itertuples(index=False):
            repeat_task_index += 1
            base_fit_seed = (
                300000
                + int(row.condition_index) * 10000
                + int(row.seed_num) * 100
                + int(external_run_id)
            )
            for q in DSBM_Q_VALUES:
                task_index += 1
                dsbm_rows.append(
                    {
                        "task_index": task_index,
                        "repeat_task_index": repeat_task_index,
                        "scenario_id": row.scenario_id,
                        "condition_id": row.condition_id,
                        "condition_index": int(row.condition_index),
                        "split": row.split,
                        "mu": float(row.mu),
                        "sparsity": row.sparsity,
                        "seed": row.seed,
                        "seed_num": int(row.seed_num),
                        "representation": "binary",
                        "method": "dsbm",
                        "method_variant": "dsbm_icl_blind_heldout",
                        "calibration_stage": "heldout_blind_fit_only",
                        "external_run_id": int(external_run_id),
                        "base_fit_seed": base_fit_seed,
                        "fit_seed": base_fit_seed * 100 + q,
                        "Q": q,
                        "Qmin": q,
                        "Qmax": q,
                        "nstart": DSBM_NSTART,
                        "perturbation_rate": DSBM_PERTURBATION_RATE,
                        "iter_max": DSBM_ITER_MAX,
                        "nb_cores": 1,
                        "input_graph_dir": str(Path("01_data/synthetic/case2") / str(row.split) / "graphs").replace("\\", "/"),
                        "output_dir": str(DSBM_ROOT).replace("\\", "/"),
                        "blind_fit_only": True,
                        "no_ground_truth_metrics": True,
                    }
                )
    dsbm = pd.DataFrame(dsbm_rows)
    dsbm.to_csv(DSBM_TASK_PATH, index=False)
    DSBM_SPEC_PATH.write_text(compact_array_spec(dsbm["task_index"].tolist()), encoding="utf-8")

    report = {
        "status": "PASS",
        "stage": "binary_heldout_blind_fit_manifest",
        "blind_fit_only": True,
        "scoring_disabled": True,
        "no_ground_truth_metrics": True,
        "allowed_before_integrated_protocol_lock": "fit prediction files only; do not score or inspect held-out performance",
        "n_test_scenarios": int(manifest["scenario_id"].nunique()),
        "binary_inputs_existing": int(binary_existing),
        "binary_inputs_expected": int(binary_total),
        "binary_inputs_ready": bool(binary_existing == binary_total),
        "louvain_tasks": int(len(louvain)),
        "louvain_locked_gamma": LOUVAIN_LOCKED_GAMMA,
        "mucha_tasks": int(len(mucha)),
        "mucha_locked_gamma": MUCHA_LOCKED_GAMMA,
        "mucha_locked_alpha": MUCHA_LOCKED_ALPHA,
        "mucha_repeats": MUCHA_REPEATS,
        "dsbm_tasks": int(len(dsbm)),
        "dsbm_q_values": DSBM_Q_VALUES,
        "dsbm_external_runs": DSBM_EXTERNAL_RUNS,
        "dsbm_nstart": DSBM_NSTART,
        "paths": {
            "louvain_task_path": str(LOUVAIN_TASK_PATH),
            "mucha_task_path": str(MUCHA_TASK_PATH),
            "dsbm_task_path": str(DSBM_TASK_PATH),
            "louvain_array_spec": str(LOUVAIN_SPEC_PATH),
            "mucha_array_spec": str(MUCHA_SPEC_PATH),
            "dsbm_array_spec": str(DSBM_SPEC_PATH),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def load_graph(split: str, scenario_id: str, week: int) -> nx.Graph:
    import networkx as nx

    path = binary_npz_path(split, scenario_id, week)
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path)
    graph = nx.Graph()
    graph.add_nodes_from(range(N_NODES))
    graph.add_edges_from(zip(arr["source"].astype(int), arr["target"].astype(int)))
    return graph


def run_louvain_week(graph: nx.Graph, gamma: float, seed: int) -> list[set[int]]:
    from networkx.algorithms.community import louvain_communities

    if graph.number_of_edges() == 0:
        return [{int(node)} for node in graph.nodes()]
    return [set(map(int, c)) for c in louvain_communities(graph, weight=None, resolution=gamma, seed=seed)]


def communities_to_labels(communities: list[set[int]]) -> list[int]:
    labels = [-1] * N_NODES
    for cid, members in enumerate(communities):
        for node in members:
            labels[int(node)] = cid
    return labels


def louvain_membership_path(task_index: int, seed: int) -> Path:
    return LOUVAIN_MEMBERSHIP_DIR / f"task_{task_index:04d}_seed_{seed:03d}_membership.csv"


def louvain_summary_path(task_index: int) -> Path:
    return LOUVAIN_RESULT_DIR / f"task_{task_index:04d}_summary.csv"


def run_louvain_task(task_index: int) -> None:
    ensure_dirs()
    tasks = pd.read_csv(LOUVAIN_TASK_PATH)
    row = tasks[tasks["task_index"].astype(int).eq(int(task_index))]
    if len(row) != 1:
        raise RuntimeError(f"Expected one Louvain task for task_index={task_index}, found {len(row)}")
    task = row.iloc[0]
    scenario_id = str(task["scenario_id"])
    split = str(task["split"])
    gamma = float(task["gamma"])
    graphs = [load_graph(split, scenario_id, week) for week in range(T_WEEKS)]

    start = time.time()
    summary_rows: list[dict] = []
    for seed in protocol.LOUVAIN_SEEDS:
        seed_start = time.time()
        week_labels: list[list[int]] = []
        k_values: list[int] = []
        singleton_rates: list[float] = []
        largest_shares: list[float] = []
        for graph in graphs:
            communities = run_louvain_week(graph, gamma, int(seed))
            labels = communities_to_labels(communities)
            week_labels.append(labels)
            counts = [len(c) for c in communities]
            k_values.append(len(communities))
            singleton_rates.append(sum(1 for c in counts if c == 1) / max(len(communities), 1))
            largest_shares.append((max(counts) if counts else 0) / N_NODES)

        membership = pd.DataFrame({"node_id": list(range(N_NODES))})
        for week in range(T_WEEKS):
            membership[f"week_{week:02d}"] = [week_labels[week][node] for node in range(N_NODES)]
        mpath = louvain_membership_path(int(task_index), int(seed))
        membership.to_csv(mpath, index=False)
        summary_rows.append(
            {
                "task_index": int(task_index),
                "scenario_id": scenario_id,
                "condition_id": task["condition_id"],
                "split": split,
                "mu": float(task["mu"]),
                "sparsity": task["sparsity"],
                "seed_num": int(task["seed_num"]),
                "representation": "binary",
                "method": "louvain",
                "method_variant": "static_louvain_binary_blind_heldout",
                "calibration_stage": "heldout_blind_fit_only",
                "gamma": gamma,
                "algorithm_seed": int(seed),
                "mean_k_detected": float(np.mean(k_values)),
                "mean_singleton_rate": float(np.mean(singleton_rates)),
                "mean_largest_community_share": float(np.mean(largest_shares)),
                "runtime_seed_seconds": float(time.time() - seed_start),
                "membership_path": str(mpath),
                "blind_fit_only": True,
                "no_ground_truth_metrics": True,
                "overall_status": "PASS",
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["runtime_task_seconds"] = float(time.time() - start)
    out_path = louvain_summary_path(int(task_index))
    summary.to_csv(out_path, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_index": int(task_index),
                "scenario_id": scenario_id,
                "gamma": gamma,
                "n_seed_rows": int(len(summary)),
                "blind_fit_only": True,
                "no_ground_truth_metrics": True,
                "runtime_seconds": float(summary["runtime_task_seconds"].iloc[0]),
                "out": str(out_path),
            },
            indent=2,
        )
    )


def status() -> None:
    tasks = {
        "louvain": (LOUVAIN_TASK_PATH, LOUVAIN_RESULT_DIR, 54),
        "mucha": (MUCHA_TASK_PATH, MUCHA_RESULT_DIR, 270),
        "dsbm": (DSBM_TASK_PATH, DSBM_RESULT_DIR, 1782),
    }
    print("================ binary held-out blind fit status ================")
    total_done = 0
    total_expected = 0
    for name, (task_path, result_dir, fallback_expected) in tasks.items():
        expected = len(pd.read_csv(task_path)) if task_path.exists() else fallback_expected
        # Blind-run monitoring must not inspect held-out task summary contents.
        # Completion here is a file-count proxy; final pass/fail is checked only
        # via Slurm state before the integrated protocol lock.
        done = len(list(result_dir.glob("task_*_summary.csv"))) if result_dir.exists() else 0
        total_done += min(done, expected)
        total_expected += expected
        pct = 100 * done / expected if expected else 0
        print(f"{name:<8} {done:>5}/{expected:<5} {pct:>7.2f}%")
    overall = 100 * total_done / total_expected if total_expected else 0
    print(f"TOTAL    {total_done:>5}/{total_expected:<5} {overall:>7.2f}%")
    print("Held-out scoring remains disabled; do not run Event-F1/NMI/VI summaries before protocol lock.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Binary held-out blind fit-only control")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    run_louvain = sub.add_parser("run-louvain-task")
    run_louvain.add_argument("--task-index", type=int, required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run-louvain-task":
        run_louvain_task(args.task_index)
    elif args.command == "status":
        status()


if __name__ == "__main__":
    main()
