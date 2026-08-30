"""
Static Louvain v9 binary calibration with node-level membership output.

This supersedes the earlier proxy-only Louvain calibration outputs for final
gamma locking.  It reruns the full coarse+local gamma set and stores every
seed-level partition so the common v9 C3-C7 evaluator can score the output.

Typical CSF use:

    python tools/run_with_repo_paths.py 02_methods/louvain/phase2_louvain_v9_membership.py prepare-v9
    python tools/run_with_repo_paths.py 02_methods/louvain/phase2_louvain_v9_membership.py run-task --task-index 1
    python tools/run_with_repo_paths.py 02_methods/louvain/phase2_louvain_v9_membership.py score-v9
    python tools/run_with_repo_paths.py 02_methods/louvain/phase2_louvain_v9_membership.py summarise-v9
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities
from sklearn.metrics import normalized_mutual_info_score

import phase2_v4_protocol as protocol
from phase2_step06_pilot5_v9_gate_FF import run_evaluator
from phase2_c7_adapter_v9_FF import predicted_episodes_to_c7, ground_truth_to_c7
from phase2_v9_event_f1_evaluator_FF import score_scenario, SEVEN_CATEGORIES


METHOD_ROOT = protocol.PROJECT_ROOT / "03_experiments" / "phase2_louvain_v9_binary"
CONFIG_DIR = METHOD_ROOT / "configs"
TASK_RESULT_DIR = METHOD_ROOT / "task_results"
MEMBERSHIP_DIR = METHOD_ROOT / "memberships"
TABLE_DIR = METHOD_ROOT / "tables"
REPORT_DIR = METHOD_ROOT / "reports"
SHARD_DIR = TABLE_DIR / "louvain_v9_event_f1_shards"

TASK_PATH = CONFIG_DIR / "louvain_v9_binary_tasks.csv"
TASK_SCORE_PATH = TABLE_DIR / "louvain_v9_event_f1_task_scores.csv"
PER_TYPE_PATH = TABLE_DIR / "louvain_v9_event_f1_per_type.csv"
GAMMA_SUMMARY_PATH = TABLE_DIR / "louvain_v9_gamma_summary.csv"
SCENARIO_GAMMA_PATH = TABLE_DIR / "louvain_v9_scenario_gamma.csv"
CONDITION_GAMMA_PATH = TABLE_DIR / "louvain_v9_condition_gamma.csv"
REPORT_PATH = REPORT_DIR / "louvain_v9_binary_lock_report.json"

GAMMAS = sorted(set(protocol.LOUVAIN_GAMMA_COARSE + [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]))
SEEDS = protocol.LOUVAIN_SEEDS
N_NODES = protocol.N_NODES
T_WEEKS = protocol.T_WEEKS
EXPECTED_N_GAMMA = 13
EXPECTED_N_TASKS = 126 * EXPECTED_N_GAMMA


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, TASK_RESULT_DIR, MEMBERSHIP_DIR, TABLE_DIR, REPORT_DIR, SHARD_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(protocol.DATA_DIR / "scenario_manifest_v4.csv")
    manifest = manifest[manifest["status"].eq("PASS") & manifest["split"].eq("calibrate")].copy()
    manifest = manifest.sort_values(["condition_id", "seed_num", "scenario_id"]).reset_index(drop=True)
    if len(manifest) != 126:
        raise RuntimeError(f"Expected 126 calibration scenarios, found {len(manifest)}")
    return manifest


def prepare_v9() -> None:
    ensure_dirs()
    manifest = load_manifest()
    rows: list[dict] = []
    task_index = 1
    for row in manifest.itertuples(index=False):
        for gamma_index, gamma in enumerate(GAMMAS):
            rows.append(
                {
                    "task_index": task_index,
                    "scenario_id": row.scenario_id,
                    "condition_id": row.condition_id,
                    "split": row.split,
                    "mu": float(row.mu),
                    "sparsity": row.sparsity,
                    "seed": row.seed,
                    "seed_num": int(row.seed_num),
                    "representation": "binary",
                    "method": "louvain",
                    "method_variant": "static_louvain_binary_v9_membership",
                    "calibration_stage": "v9_gamma_lock",
                    "gamma": float(gamma),
                    "gamma_index": int(gamma_index),
                    "n_louvain_seeds": len(SEEDS),
                    "output_dir": str(METHOD_ROOT),
                }
            )
            task_index += 1
    tasks = pd.DataFrame(rows)
    if len(GAMMAS) != EXPECTED_N_GAMMA:
        raise RuntimeError(f"Expected {EXPECTED_N_GAMMA} gamma values, got {len(GAMMAS)}: {GAMMAS}")
    if len(tasks) != EXPECTED_N_TASKS:
        raise RuntimeError(f"Expected {EXPECTED_N_TASKS} tasks, got {len(tasks)}")
    tasks.to_csv(TASK_PATH, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_path": str(TASK_PATH),
                "n_tasks": int(len(tasks)),
                "n_scenarios": int(tasks["scenario_id"].nunique()),
                "n_gamma": int(tasks["gamma"].nunique()),
                "gamma_values": ",".join(f"{g:g}" for g in sorted(tasks["gamma"].unique())),
                "n_louvain_seeds": len(SEEDS),
            },
            indent=2,
        )
    )


def binary_npz_path(split: str, scenario_id: str, week: int) -> Path:
    return (
        protocol.PHASE2_ROOT
        / "binary_inputs"
        / split
        / scenario_id
        / f"{scenario_id}_week{week:02d}_binary_edges.npz"
    )


def labels_path(split: str, scenario_id: str) -> Path:
    return protocol.CASE_ROOT / split / "ground_truth" / f"{scenario_id}_node_labels.csv"


def gt_path(split: str, scenario_id: str, suffix: str) -> Path:
    return protocol.CASE_ROOT / split / "ground_truth" / f"{scenario_id}_{suffix}.csv"


def load_true_labels(split: str, scenario_id: str) -> list[list[str]]:
    labels = pd.read_csv(labels_path(split, scenario_id))
    out: list[list[str]] = []
    for week in range(T_WEEKS):
        wk = labels[labels["week"].eq(week)].sort_values("node_id")
        if len(wk) != N_NODES:
            raise RuntimeError(f"{scenario_id} week {week}: labels={len(wk)}, expected={N_NODES}")
        out.append(wk["true_community"].astype(str).tolist())
    return out


def load_graph(split: str, scenario_id: str, week: int) -> nx.Graph:
    path = binary_npz_path(split, scenario_id, week)
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path)
    graph = nx.Graph()
    graph.add_nodes_from(range(N_NODES))
    graph.add_edges_from(zip(arr["source"].astype(int), arr["target"].astype(int)))
    return graph


def run_louvain_week(graph: nx.Graph, gamma: float, seed: int) -> list[set[int]]:
    if graph.number_of_edges() == 0:
        return [{int(node)} for node in graph.nodes()]
    return [set(map(int, c)) for c in louvain_communities(graph, weight=None, resolution=gamma, seed=seed)]


def communities_to_labels(communities: list[set[int]]) -> list[int]:
    labels = [-1] * N_NODES
    for cid, members in enumerate(communities):
        for node in members:
            labels[int(node)] = cid
    return labels


def variation_of_information(labels_a, labels_b) -> float:
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    n = len(a_inv)
    contingency = np.zeros((a_inv.max() + 1, b_inv.max() + 1), dtype=float)
    np.add.at(contingency, (a_inv, b_inv), 1.0)
    pxy = contingency / n
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return hx + hy - 2.0 * mi


def membership_path(task_index: int, seed: int) -> Path:
    return MEMBERSHIP_DIR / f"task_{task_index:04d}_seed_{seed:03d}_membership.csv"


def task_summary_path(task_index: int) -> Path:
    return TASK_RESULT_DIR / f"task_{task_index:04d}_summary.csv"


def run_task(task_index: int) -> None:
    ensure_dirs()
    tasks = pd.read_csv(TASK_PATH)
    row = tasks[tasks["task_index"].astype(int).eq(int(task_index))]
    if len(row) != 1:
        raise RuntimeError(f"Expected one task for task_index={task_index}, found {len(row)}")
    task = row.iloc[0]
    scenario_id = str(task["scenario_id"])
    split = str(task["split"])
    gamma = float(task["gamma"])

    true_labels = load_true_labels(split, scenario_id)
    graphs = [load_graph(split, scenario_id, week) for week in range(T_WEEKS)]

    summary_rows: list[dict] = []
    start = time.time()
    for seed in SEEDS:
        week_labels: list[list[int]] = []
        k_values: list[int] = []
        singleton_rates: list[float] = []
        largest_shares: list[float] = []
        nmis: list[float] = []
        vis: list[float] = []
        k_errors: list[int] = []
        seed_start = time.time()
        for week, graph in enumerate(graphs):
            communities = run_louvain_week(graph, gamma, seed)
            labels = communities_to_labels(communities)
            week_labels.append(labels)
            true_week = true_labels[week]
            k_detected = len(communities)
            k_true = len(set(true_week))
            counts = [len(c) for c in communities]
            k_values.append(k_detected)
            singleton_rates.append(sum(1 for c in counts if c == 1) / max(k_detected, 1))
            largest_shares.append((max(counts) if counts else 0) / N_NODES)
            nmis.append(normalized_mutual_info_score(true_week, labels))
            vis.append(variation_of_information(true_week, labels))
            k_errors.append(abs(k_detected - k_true))

        membership = pd.DataFrame({"node_id": list(range(N_NODES))})
        for week in range(T_WEEKS):
            membership[f"week_{week:02d}"] = [week_labels[week][node] for node in range(N_NODES)]
        mpath = membership_path(task_index, seed)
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
                "method_variant": "static_louvain_binary_v9_membership",
                "calibration_stage": "v9_gamma_lock",
                "gamma": gamma,
                "gamma_index": int(task["gamma_index"]),
                "algorithm_seed": int(seed),
                "mean_nmi": float(np.mean(nmis)),
                "mean_vi": float(np.mean(vis)),
                "mean_k_error": float(np.mean(k_errors)),
                "mean_k_detected": float(np.mean(k_values)),
                "mean_singleton_rate": float(np.mean(singleton_rates)),
                "mean_largest_community_share": float(np.mean(largest_shares)),
                "runtime_seed_seconds": float(time.time() - seed_start),
                "membership_path": str(mpath),
                "overall_status": "PASS",
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary["runtime_task_seconds"] = float(time.time() - start)
    out_path = task_summary_path(task_index)
    summary.to_csv(out_path, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_index": int(task_index),
                "scenario_id": scenario_id,
                "gamma": gamma,
                "n_seed_rows": int(len(summary)),
                "runtime_seconds": float(summary["runtime_task_seconds"].iloc[0]),
                "out": str(out_path),
            },
            indent=2,
        )
    )


def load_membership_as_communities(path: Path) -> list[dict[str, set[int]]]:
    if not path.exists():
        raise FileNotFoundError(path)
    membership = pd.read_csv(path)
    week_cols = sorted([c for c in membership.columns if c.startswith("week_")])
    if len(week_cols) != T_WEEKS:
        raise RuntimeError(f"Expected {T_WEEKS} week columns, found {len(week_cols)} in {path}")
    communities_by_week: list[dict[str, set[int]]] = []
    for col in week_cols:
        week_map: dict[str, set[int]] = {}
        for node_id, label in zip(membership["node_id"], membership[col]):
            label_int = int(label)
            community_id = f"isolated_{int(node_id)}" if label_int == -1 else str(label_int)
            week_map.setdefault(community_id, set()).add(int(node_id))
        communities_by_week.append(week_map)
    return communities_by_week


def load_truth_episodes(split: str, scenario_id: str):
    events = pd.read_csv(gt_path(split, scenario_id, "events"))
    lineage = pd.read_csv(gt_path(split, scenario_id, "lineage"))
    labels = pd.read_csv(gt_path(split, scenario_id, "node_labels"))
    truth = ground_truth_to_c7(events, lineage, labels)
    if len(truth) != 8:
        raise RuntimeError(f"Expected 8 GT episodes for {scenario_id}, got {len(truth)}")
    return truth


def score_one_seed(task_row: pd.Series, seed_row: pd.Series, truth_cache: dict[tuple[str, str], list]) -> tuple[dict, list[dict]]:
    task_index = int(task_row["task_index"])
    seed = int(seed_row["algorithm_seed"])
    scenario_id = str(task_row["scenario_id"])
    split = str(task_row["split"])
    key = (split, scenario_id)
    if key not in truth_cache:
        truth_cache[key] = load_truth_episodes(split, scenario_id)

    communities = load_membership_as_communities(Path(seed_row["membership_path"]))
    engine_result = run_evaluator(communities)
    predicted = predicted_episodes_to_c7(communities, engine_result)
    scored = score_scenario(predicted, truth_cache[key])

    per_type_rows = []
    for _, row in scored["event_type_metrics"].iterrows():
        per_type_rows.append(
            {
                "task_index": task_index,
                "scenario_id": scenario_id,
                "condition_id": task_row["condition_id"],
                "gamma": float(task_row["gamma"]),
                "gamma_index": int(task_row["gamma_index"]),
                "algorithm_seed": seed,
                **row.to_dict(),
            }
        )

    event_counts = engine_result["episodes"]["event_type"].value_counts().to_dict() if not engine_result["episodes"].empty else {}
    out = {
        "task_index": task_index,
        "scenario_id": scenario_id,
        "condition_id": task_row["condition_id"],
        "split": split,
        "mu": float(task_row["mu"]),
        "sparsity": task_row["sparsity"],
        "seed_num": int(task_row["seed_num"]),
        "gamma": float(task_row["gamma"]),
        "gamma_index": int(task_row["gamma_index"]),
        "algorithm_seed": seed,
        "macro_event_f1": scored["macro_event_f1"],
        "n_defined_types": int(scored["n_defined_types"]),
        "n_predicted_episodes": int(len(predicted)),
        "n_truth_episodes": int(len(truth_cache[key])),
        "mean_nmi": float(seed_row["mean_nmi"]),
        "mean_vi": float(seed_row["mean_vi"]),
        "mean_k_error": float(seed_row["mean_k_error"]),
        "mean_singleton_rate": float(seed_row["mean_singleton_rate"]),
        "mean_largest_community_share": float(seed_row["mean_largest_community_share"]),
        "evaluator_rule_version": "v9_C3_C7_FF",
        "overall_status": "PASS",
    }
    for et in SEVEN_CATEGORIES:
        out[f"n_pred_{et}"] = int(event_counts.get(et, 0))
        m = scored["per_type"][et]
        out[f"f1_{et}"] = m["f1"]
        out[f"tp_{et}"] = int(m["tp"])
        out[f"fp_{et}"] = int(m["fp"])
        out[f"fn_{et}"] = int(m["fn"])
    if out["n_defined_types"] != len(SEVEN_CATEGORIES):
        out["overall_status"] = "WARN_DEFINED_TYPES_LT_7"
    return out, per_type_rows


def task_indices_for_scoring(limit: int | None = None) -> list[int]:
    tasks = pd.read_csv(TASK_PATH).sort_values("task_index")
    if limit is not None:
        tasks = tasks.head(int(limit))
    return [int(x) for x in tasks["task_index"].tolist()]


def write_scores(task_ids: list[int], score_path: Path, per_type_path: Path) -> dict:
    tasks = pd.read_csv(TASK_PATH).set_index("task_index", drop=False)
    rows: list[dict] = []
    per_type_rows: list[dict] = []
    truth_cache: dict[tuple[str, str], list] = {}
    for i, task_index in enumerate(task_ids, start=1):
        task_row = tasks.loc[int(task_index)]
        summary_path = task_summary_path(int(task_index))
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summary = pd.read_csv(summary_path)
        if len(summary) != len(SEEDS):
            raise RuntimeError(f"Expected {len(SEEDS)} seed rows in {summary_path}, found {len(summary)}")
        for _, seed_row in summary.iterrows():
            scored, per_type = score_one_seed(task_row, seed_row, truth_cache)
            rows.append(scored)
            per_type_rows.extend(per_type)
        if i % 25 == 0 or i == len(task_ids):
            print(json.dumps({"status": "progress", "tasks_scored": i, "total_tasks": len(task_ids)}, indent=None))

    scores = pd.DataFrame(rows)
    per_type = pd.DataFrame(per_type_rows)
    scores.to_csv(score_path, index=False)
    per_type.to_csv(per_type_path, index=False)
    return {
        "status": "PASS" if scores["overall_status"].eq("PASS").all() else "WARN",
        "n_task_indices": int(len(task_ids)),
        "n_seed_scores": int(len(scores)),
        "n_warn_defined_types_lt_7": int(scores["overall_status"].ne("PASS").sum()),
        "task_score_path": str(score_path),
        "per_type_path": str(per_type_path),
    }


def score_v9(limit: int | None = None) -> None:
    ensure_dirs()
    task_ids = task_indices_for_scoring(limit)
    report = write_scores(task_ids, TASK_SCORE_PATH, PER_TYPE_PATH)
    print(json.dumps(report, indent=2))


def score_v9_shard(shard_id: int, n_shards: int, limit_tasks: int | None = None) -> None:
    ensure_dirs()
    if shard_id < 1 or shard_id > n_shards:
        raise RuntimeError(f"shard_id must be in 1..n_shards; got {shard_id}/{n_shards}")
    task_ids = task_indices_for_scoring(limit_tasks)
    shard = [task_id for pos, task_id in enumerate(task_ids) if (pos % int(n_shards)) + 1 == int(shard_id)]
    if not shard:
        raise RuntimeError(f"Shard {shard_id}/{n_shards} is empty")
    score_path = SHARD_DIR / f"louvain_v9_task_scores_shard_{shard_id:03d}_of_{n_shards:03d}.csv"
    per_type_path = SHARD_DIR / f"louvain_v9_per_type_shard_{shard_id:03d}_of_{n_shards:03d}.csv"
    report = write_scores(shard, score_path, per_type_path)
    report.update({"shard_id": int(shard_id), "n_shards": int(n_shards), "limit_tasks": limit_tasks})
    print(json.dumps(report, indent=2))


def merge_shards(n_shards: int) -> None:
    ensure_dirs()
    score_files = [SHARD_DIR / f"louvain_v9_task_scores_shard_{i:03d}_of_{n_shards:03d}.csv" for i in range(1, n_shards + 1)]
    per_type_files = [SHARD_DIR / f"louvain_v9_per_type_shard_{i:03d}_of_{n_shards:03d}.csv" for i in range(1, n_shards + 1)]
    missing = [str(p) for p in score_files + per_type_files if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing shard files:\n" + "\n".join(missing[:40]))
    scores = pd.concat((pd.read_csv(p) for p in score_files), ignore_index=True)
    per_type = pd.concat((pd.read_csv(p) for p in per_type_files), ignore_index=True)
    if scores.duplicated(["task_index", "algorithm_seed"]).any():
        raise RuntimeError("Duplicate task_index/algorithm_seed values after shard merge")
    scores = scores.sort_values(["task_index", "algorithm_seed"])
    per_type = per_type.sort_values(["task_index", "algorithm_seed", "event_type"])
    scores.to_csv(TASK_SCORE_PATH, index=False)
    per_type.to_csv(PER_TYPE_PATH, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "n_shards": int(n_shards),
                "n_seed_scores": int(len(scores)),
                "task_score_path": str(TASK_SCORE_PATH),
                "per_type_path": str(PER_TYPE_PATH),
            },
            indent=2,
        )
    )


def summarise_v9() -> None:
    ensure_dirs()
    if not TASK_SCORE_PATH.exists():
        raise FileNotFoundError(TASK_SCORE_PATH)
    scores = pd.read_csv(TASK_SCORE_PATH)
    n_warn = int(scores["overall_status"].ne("PASS").sum())
    if n_warn:
        raise RuntimeError(f"{n_warn} Louvain v9 score rows have warnings/non-PASS status")

    scenario_gamma = (
        scores.groupby(["scenario_id", "condition_id", "gamma", "gamma_index"], as_index=False)
        .agg(
            scenario_macro_event_f1=("macro_event_f1", "median"),
            scenario_macro_event_f1_sd_run=("macro_event_f1", "std"),
            scenario_nmi=("mean_nmi", "median"),
            scenario_vi=("mean_vi", "median"),
            scenario_k_error=("mean_k_error", "median"),
            scenario_singleton_rate=("mean_singleton_rate", "median"),
            scenario_largest_share=("mean_largest_community_share", "median"),
            n_runs=("algorithm_seed", "nunique"),
        )
    )
    condition_gamma = (
        scenario_gamma.groupby(["condition_id", "gamma", "gamma_index"], as_index=False)
        .agg(
            condition_macro_event_f1=("scenario_macro_event_f1", "mean"),
            condition_nmi=("scenario_nmi", "mean"),
            condition_vi=("scenario_vi", "mean"),
            condition_k_error=("scenario_k_error", "mean"),
            condition_singleton_rate=("scenario_singleton_rate", "mean"),
            condition_largest_share=("scenario_largest_share", "mean"),
            condition_run_variance=("scenario_macro_event_f1_sd_run", "mean"),
            min_runs_per_scenario=("n_runs", "min"),
            n_scenarios=("scenario_id", "nunique"),
        )
    )
    gamma_summary = (
        condition_gamma.groupby(["gamma", "gamma_index"], as_index=False)
        .agg(
            macro_event_f1=("condition_macro_event_f1", "mean"),
            macro_nmi=("condition_nmi", "mean"),
            macro_vi=("condition_vi", "mean"),
            macro_k_error=("condition_k_error", "mean"),
            macro_singleton_rate=("condition_singleton_rate", "mean"),
            macro_largest_share=("condition_largest_share", "mean"),
            macro_run_variance=("condition_run_variance", "mean"),
            worst_condition_event_f1=("condition_macro_event_f1", "min"),
            best_condition_event_f1=("condition_macro_event_f1", "max"),
            min_runs_per_scenario=("min_runs_per_scenario", "min"),
            n_conditions=("condition_id", "nunique"),
            total_scenarios=("n_scenarios", "sum"),
        )
    )
    gamma_summary["stable_period_false_event_rate"] = np.nan
    gamma_summary["gamma_distance_from_1"] = (gamma_summary["gamma"].astype(float) - 1.0).abs()
    gamma_summary = gamma_summary.sort_values(
        [
            "macro_event_f1",
            "macro_nmi",
            "macro_vi",
            "macro_k_error",
            "macro_run_variance",
            "gamma_distance_from_1",
        ],
        ascending=[False, False, True, True, True, True],
    ).reset_index(drop=True)
    gamma_summary["rank"] = np.arange(1, len(gamma_summary) + 1)
    gamma_summary["selected_final"] = gamma_summary["rank"].eq(1)
    gamma_summary["selection_rule"] = (
        "WI_C9_run_median_scenario_condition_mean_macro_condition_mean;"
        "tie_event_f1_nmi_vi_k_error_run_variance_gamma_closest_to_1;"
        "stable_period_false_event_rate_not_computed_in_this_runner"
    )

    scenario_gamma.to_csv(SCENARIO_GAMMA_PATH, index=False)
    condition_gamma.to_csv(CONDITION_GAMMA_PATH, index=False)
    gamma_summary.to_csv(GAMMA_SUMMARY_PATH, index=False)
    report = {
        "status": "PASS",
        "aggregation_rule": "WI_C9: median Louvain seeds -> mean seeds within condition -> mean nine conditions",
        "n_seed_scores": int(len(scores)),
        "n_expected_seed_scores": 126 * len(GAMMAS) * len(SEEDS),
        "n_scenarios": int(scores["scenario_id"].nunique()),
        "n_conditions": int(scores["condition_id"].nunique()),
        "n_gamma": int(scores["gamma"].nunique()),
        "selected_gamma": float(gamma_summary.loc[0, "gamma"]),
        "selected_macro_event_f1": float(gamma_summary.loc[0, "macro_event_f1"]),
        "gamma_summary_path": str(GAMMA_SUMMARY_PATH),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static Louvain v9 binary membership calibration and scoring.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-v9")
    run = sub.add_parser("run-task")
    run.add_argument("--task-index", type=int, default=None)
    score = sub.add_parser("score-v9")
    score.add_argument("--limit", type=int, default=None)
    shard = sub.add_parser("score-v9-shard")
    shard.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "1")))
    shard.add_argument("--n-shards", type=int, default=int(os.environ.get("N_SHARDS", "1")))
    shard.add_argument("--limit-tasks", type=int, default=(int(os.environ["LIMIT_TASKS"]) if os.environ.get("LIMIT_TASKS") else None))
    merge = sub.add_parser("merge-shards")
    merge.add_argument("--n-shards", type=int, required=True)
    sub.add_parser("summarise-v9")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "prepare-v9":
        prepare_v9()
    elif args.cmd == "run-task":
        task_index = args.task_index or int(os.environ["SLURM_ARRAY_TASK_ID"])
        run_task(int(task_index))
    elif args.cmd == "score-v9":
        score_v9(args.limit)
    elif args.cmd == "score-v9-shard":
        score_v9_shard(args.shard_id, args.n_shards, args.limit_tasks)
    elif args.cmd == "merge-shards":
        merge_shards(args.n_shards)
    elif args.cmd == "summarise-v9":
        summarise_v9()


if __name__ == "__main__":
    main()
