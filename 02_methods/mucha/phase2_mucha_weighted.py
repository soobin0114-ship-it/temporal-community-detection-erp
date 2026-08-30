"""Mucha multislice weighted Pilot 4 / M1 / M2 helpers.

This script prepares small, WI v9.1-compatible manifests and summarises the
MATLAB GenLouvain worker output.  The first runnable gate is Pilot 4:

    python tools/run_with_repo_paths.py 02_methods/mucha/phase2_mucha_weighted.py prepare-pilot4
    python tools/run_with_repo_paths.py 02_methods/mucha/phase2_mucha_weighted.py summarise-pilot4

M1 manifest generation is included, but M1 should only be submitted after
Pilot 4 passes the alpha-direction and schema/runtime gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_v4_protocol as protocol


METHOD_ROOT = protocol.PROJECT_ROOT / "03_experiments" / "phase2_mucha_weighted"
CONFIG_DIR = METHOD_ROOT / "configs"
TASK_RESULT_DIR = METHOD_ROOT / "task_results"
MEMBERSHIP_DIR = METHOD_ROOT / "memberships"
TABLE_DIR = METHOD_ROOT / "tables"
REPORT_DIR = METHOD_ROOT / "reports"

PILOT4_TASK_PATH = CONFIG_DIR / "mucha_weighted_pilot4_tasks.csv"
M1_TASK_PATH = CONFIG_DIR / "mucha_weighted_m1_tasks.csv"
M2_TASK_PATH = CONFIG_DIR / "mucha_weighted_m2_tasks.csv"
M3_TASK_PATH = CONFIG_DIR / "mucha_weighted_m3_new_tasks.csv"
M3_GRID_PATH = TABLE_DIR / "mucha_weighted_m3_grid_v9_FF.csv"
M1_RETENTION_PATH = TABLE_DIR / "mucha_weighted_m1_retention_v9_FF.csv"
M2_OUTPUT_ROOT = METHOD_ROOT / "m2_calibration"
M3_OUTPUT_ROOT = METHOD_ROOT / "m3_refinement"

GAMMAS = protocol.MUCHA_GAMMA_COARSE
ALPHAS = protocol.MUCHA_ALPHA_COARSE
PILOT4_ALPHAS = [0.0, 0.5, 4.0]
PILOT4_TASK_START = 9001
M3_GAMMAS = [2.00, 2.25, 2.50, 3.00, 3.50]
M3_ALPHAS = [0.05, 0.10, 0.15]
M3_REUSED_FROM_M2 = {(2.00, 0.10)}
M3_GAMMA_INDEX = {2.00: 4, 2.25: 5, 2.50: 6, 3.00: 7, 3.50: 8}
M3_ALPHA_INDEX = {0.10: 1, 0.05: 7, 0.15: 8}
M3_SUBSTANTIVE_GAIN_THRESHOLD = 0.015314617296437516
M3_M2_WINNER_MACRO_EVENT_F1 = 0.1527654259372998
N_NODES = protocol.N_NODES
T_WEEKS = protocol.T_WEEKS
BINARY_REPRESENTATION_OFFSET = 0
WEIGHTED_REPRESENTATION_OFFSET = 10_000_000


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, TASK_RESULT_DIR, MEMBERSHIP_DIR, TABLE_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def condition_order(condition_ids: pd.Series) -> list[str]:
    wanted = [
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
    missing = sorted(set(condition_ids) - set(wanted))
    if missing:
        raise RuntimeError(f"Unexpected condition_id values: {missing}")
    return wanted


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(protocol.DATA_DIR / "scenario_manifest_v4.csv")
    manifest = manifest[manifest["status"].eq("PASS") & manifest["split"].eq("calibrate")].copy()
    order = condition_order(manifest["condition_id"])
    manifest["condition_index"] = manifest["condition_id"].map({c: i + 1 for i, c in enumerate(order)})
    return manifest.sort_values(["condition_index", "seed_num", "scenario_id"]).reset_index(drop=True)


def mucha_seed(
    *,
    representation_offset: int,
    condition_index: int,
    data_seed_number: int,
    gamma_index: int,
    alpha_index: int,
    repeat_id: int,
) -> int:
    seed = (
        representation_offset
        + 2_000_000
        + int(condition_index) * 100_000
        + int(data_seed_number) * 1_000
        + int(gamma_index) * 100
        + int(alpha_index) * 10
        + (int(repeat_id) - 1)
    )
    if not (0 <= seed < 2**32):
        raise RuntimeError(f"mucha_seed outside MATLAB rng range: {seed}")
    return seed


def edge_path(split: str, scenario_id: str, week: int) -> Path:
    return protocol.CASE_ROOT / split / "graphs" / f"{scenario_id}_week{week:02d}_edges.csv"


def load_edges(split: str, scenario_id: str, week: int) -> pd.DataFrame:
    return pd.read_csv(edge_path(split, scenario_id, week), usecols=["source", "target", "weight"])


def scenario_binary_stats(split: str, scenario_id: str) -> dict[str, float]:
    degrees = []
    all_weights: list[np.ndarray] = []
    for week in range(T_WEEKS):
        edges = load_edges(split, scenario_id, week)
        nodes = np.unique(np.concatenate([edges["source"].to_numpy(), edges["target"].to_numpy()]))
        degrees.append(2.0 * len(edges) / N_NODES if len(nodes) else 0.0)
        weights = edges["weight"].to_numpy(dtype=float)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise RuntimeError(f"Invalid weighted edge values: {split}/{scenario_id}/week{week:02d}")
        pairs = np.sort(edges[["source", "target"]].to_numpy(dtype=int), axis=1)
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise RuntimeError(f"Duplicate undirected edges: {split}/{scenario_id}/week{week:02d}")
        all_weights.append(weights)
    positive = np.concatenate(all_weights)
    return {
        "mean_intralayer_degree": float(np.mean(degrees)),
        "scenario_weight_scale": float(np.median(positive)),
        "total_intralayer_weight": float(positive.sum()),
    }


def base_task_fields(row: pd.Series, stage: str) -> dict:
    return {
        "scenario_id": row["scenario_id"],
        "condition_id": row["condition_id"],
        "condition_index": int(row["condition_index"]),
        "split": row["split"],
        "mu": float(row["mu"]),
        "sparsity": row["sparsity"],
        "data_seed": row["seed"],
        "data_seed_number": int(row["seed_num"]),
        "representation": "weighted",
        "representation_offset": WEIGHTED_REPRESENTATION_OFFSET,
        "method": "mucha",
        "method_variant": "genlouvain_22_weighted",
        "calibration_stage": stage,
        "input_graph_dir": str(Path("01_data") / "synthetic" / "case2" / row["split"] / "graphs"),
        "output_dir": str(METHOD_ROOT),
    }


def add_task(
    rows: list[dict],
    row: pd.Series,
    stage: str,
    gamma: float,
    alpha: float,
    repeat_id: int,
    stats_cache: dict[tuple[str, str], dict[str, float]],
    output_root: Path = METHOD_ROOT,
    gamma_index: int | None = None,
    alpha_index: int | None = None,
) -> None:
    gamma_index = GAMMAS.index(float(gamma)) if gamma_index is None else int(gamma_index)
    alpha_index = ALPHAS.index(float(alpha)) if alpha_index is None else int(alpha_index)
    fields = base_task_fields(row, stage)
    fields["output_dir"] = str(output_root)
    cache_key = (str(row["split"]), str(row["scenario_id"]))
    if cache_key not in stats_cache:
        stats_cache[cache_key] = scenario_binary_stats(*cache_key)
    scale = stats_cache[cache_key]["scenario_weight_scale"]
    omega = float(alpha) * scale
    interslice_total = omega * N_NODES * (T_WEEKS - 1)
    intralayer_total = stats_cache[cache_key]["total_intralayer_weight"]
    fields.update(
        {
            "task_index": len(rows) + 1,
            "gamma": float(gamma),
            "gamma_index": gamma_index,
            "alpha": float(alpha),
            "alpha_index": alpha_index,
            "omega": omega,
            "repeat_id": int(repeat_id),
            "algorithm_seed": mucha_seed(
                representation_offset=WEIGHTED_REPRESENTATION_OFFSET,
                condition_index=int(row["condition_index"]),
                data_seed_number=int(row["seed_num"]),
                gamma_index=gamma_index,
                alpha_index=alpha_index,
                repeat_id=repeat_id,
            ),
            "randmove": "moverandw",
            "mean_intralayer_degree": stats_cache[cache_key]["mean_intralayer_degree"],
            "scenario_weight_scale": scale,
            "total_intralayer_weight": intralayer_total,
            "total_interslice_weight": interslice_total,
            "interslice_to_intralayer_ratio": interslice_total / intralayer_total if intralayer_total else np.nan,
        }
    )
    rows.append(fields)


def prepare_pilot4() -> None:
    ensure_dirs()
    manifest = load_manifest()
    pilot = manifest[
        manifest["mu"].astype(float).eq(0.3)
        & manifest["seed_num"].astype(int).eq(7)
        & manifest["sparsity"].isin(["sparse", "moderate", "dense"])
    ].copy()
    if len(pilot) != 3:
        raise RuntimeError(f"Expected three mu=0.3 seed007 density scenarios, found {len(pilot)}")
    rows: list[dict] = []
    stats_cache: dict[tuple[str, str], dict[str, float]] = {}
    for _, row in pilot.sort_values("condition_index").iterrows():
        for alpha in PILOT4_ALPHAS:
            add_task(rows, row, "pilot4", gamma=1.0, alpha=alpha, repeat_id=1, stats_cache=stats_cache)
    tasks = pd.DataFrame(rows)
    # Keep the audit pilot in the common result directories without allowing
    # M1 task IDs 1-9 to overwrite its summaries or memberships.
    tasks["task_index"] = range(PILOT4_TASK_START, PILOT4_TASK_START + len(tasks))
    tasks.to_csv(PILOT4_TASK_PATH, index=False)
    print(json.dumps({
        "status": "PASS",
        "task_path": str(PILOT4_TASK_PATH),
        "n_tasks": len(tasks),
        "task_index_min": int(tasks["task_index"].min()),
        "task_index_max": int(tasks["task_index"].max()),
        "audit_collision_guard": "pilot4 IDs are disjoint from M1 IDs",
    }, indent=2))


def prepare_m1() -> None:
    ensure_dirs()
    manifest = load_manifest()
    m1 = manifest[manifest["seed_num"].astype(int).isin([1, 7, 14])].copy()
    if len(m1) != 27:
        raise RuntimeError(f"Expected 27 M1 screening scenarios, found {len(m1)}")
    rows: list[dict] = []
    stats_cache: dict[tuple[str, str], dict[str, float]] = {}
    for _, row in m1.sort_values(["condition_index", "seed_num"]).iterrows():
        for gamma in GAMMAS:
            for alpha in ALPHAS:
                for repeat_id in [1, 2, 3]:
                    add_task(rows, row, "m1_screening", gamma=gamma, alpha=alpha, repeat_id=repeat_id, stats_cache=stats_cache)
    tasks = pd.DataFrame(rows)
    if tasks["algorithm_seed"].duplicated().any():
        dup = tasks[tasks["algorithm_seed"].duplicated(keep=False)].sort_values("algorithm_seed")
        raise RuntimeError(f"Mucha seed collision detected:\n{dup.head(20)}")
    tasks.to_csv(M1_TASK_PATH, index=False)
    print(json.dumps({"status": "PASS", "task_path": str(M1_TASK_PATH), "n_tasks": len(tasks)}, indent=2))


def prepare_m2() -> None:
    ensure_dirs()
    M2_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not M1_RETENTION_PATH.exists():
        raise FileNotFoundError(f"M1 retention file not found: {M1_RETENTION_PATH}")

    manifest = load_manifest()
    if len(manifest) != 126:
        raise RuntimeError(f"Expected 126 calibration scenarios for M2, found {len(manifest)}")

    retention = pd.read_csv(M1_RETENTION_PATH)
    required_retention_cols = {"retained_final", "rank", "gamma", "alpha", "m1_macro_event_f1"}
    missing_retention_cols = sorted(required_retention_cols - set(retention.columns))
    if missing_retention_cols:
        raise RuntimeError(
            "M1 retention file is missing required columns for M2 manifest generation: "
            f"{missing_retention_cols}. Available columns: {sorted(retention.columns)}"
        )
    retained = retention[retention["retained_final"].astype(str).str.lower().isin(["true", "1"])].copy()
    if retained.empty:
        raise RuntimeError("No retained M1 gamma-alpha pairs found")
    retained = retained.sort_values(["rank", "gamma", "alpha"]).reset_index(drop=True)

    rows: list[dict] = []
    stats_cache: dict[tuple[str, str], dict[str, float]] = {}
    for _, row in manifest.sort_values(["condition_index", "seed_num"]).iterrows():
        for _, pair in retained.iterrows():
            for repeat_id in [1, 2, 3, 4, 5]:
                add_task(
                    rows,
                    row,
                    "m2_full_calibration",
                    gamma=float(pair["gamma"]),
                    alpha=float(pair["alpha"]),
                    repeat_id=repeat_id,
                    stats_cache=stats_cache,
                    output_root=M2_OUTPUT_ROOT,
                )
    tasks = pd.DataFrame(rows)
    if len(tasks) != len(manifest) * len(retained) * 5:
        raise RuntimeError(
            f"Unexpected M2 task count {len(tasks)}; "
            f"expected {len(manifest) * len(retained) * 5}"
        )
    if tasks["algorithm_seed"].duplicated().any():
        dup = tasks[tasks["algorithm_seed"].duplicated(keep=False)].sort_values("algorithm_seed")
        raise RuntimeError(f"Mucha seed collision detected:\n{dup.head(20)}")
    tasks.to_csv(M2_TASK_PATH, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_path": str(M2_TASK_PATH),
                "n_tasks": len(tasks),
                "n_scenarios": int(manifest["scenario_id"].nunique()),
                "n_retained_pairs": int(len(retained)),
                "repeats": 5,
                "output_dir": str(M2_OUTPUT_ROOT),
                "retained_pairs": retained[["rank", "gamma", "alpha", "m1_macro_event_f1"]].to_dict("records"),
            },
            indent=2,
        )
    )


def prepare_m3() -> None:
    ensure_dirs()
    M3_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    if len(manifest) != 126:
        raise RuntimeError(f"Expected 126 calibration scenarios for M3, found {len(manifest)}")

    if set(M3_GAMMAS) != set(M3_GAMMA_INDEX):
        raise RuntimeError(f"M3 gamma index map does not cover M3_GAMMAS: {M3_GAMMA_INDEX}")
    if set(M3_ALPHAS) != set(M3_ALPHA_INDEX):
        raise RuntimeError(f"M3 alpha index map does not cover M3_ALPHAS: {M3_ALPHA_INDEX}")
    if any(i < 0 or i > 9 for i in M3_GAMMA_INDEX.values()):
        raise RuntimeError(f"M3 gamma indices must stay in 0..9: {M3_GAMMA_INDEX}")
    if any(i < 0 or i > 9 for i in M3_ALPHA_INDEX.values()):
        raise RuntimeError(f"M3 alpha indices must stay in 0..9: {M3_ALPHA_INDEX}")

    if not M2_TASK_PATH.exists():
        raise FileNotFoundError(f"M2 manifest is required for M3 reuse mapping: {M2_TASK_PATH}")
    m2_tasks = pd.read_csv(M2_TASK_PATH)
    reuse_pair = next(iter(M3_REUSED_FROM_M2))
    m2_reuse = m2_tasks[
        m2_tasks["gamma"].astype(float).round(2).eq(reuse_pair[0])
        & m2_tasks["alpha"].astype(float).round(2).eq(reuse_pair[1])
    ].copy()
    if len(m2_reuse) != len(manifest) * 5:
        raise RuntimeError(
            f"Expected {len(manifest) * 5} reusable M2 rows for pair {reuse_pair}, found {len(m2_reuse)}"
        )
    reuse_lookup = {
        (str(r.scenario_id), int(r.repeat_id)): int(r.task_index)
        for r in m2_reuse.itertuples(index=False)
    }

    grid_rows = []
    m3_pairs = []
    for gamma in M3_GAMMAS:
        for alpha in M3_ALPHAS:
            pair = (round(float(gamma), 2), round(float(alpha), 2))
            reused = pair in M3_REUSED_FROM_M2
            grid_rows.append(
                {
                    "gamma": float(gamma),
                    "gamma_index": int(M3_GAMMA_INDEX[pair[0]]),
                    "alpha": float(alpha),
                    "alpha_index": int(M3_ALPHA_INDEX[pair[1]]),
                    "reuse_from_m2": bool(reused),
                    "fit_source": "m2_reuse" if reused else "m3_boundary_extension_fit",
                    "m3_design_note": "Boundary extension after weighted M2 winner gamma=2.00 alpha=0.10",
                }
            )
            m3_pairs.append(pair)
    grid = pd.DataFrame(grid_rows).sort_values(["gamma", "alpha"]).reset_index(drop=True)
    if len(grid) != 15:
        raise RuntimeError(f"Expected 15 weighted boundary-extension M3 grid pairs, got {len(grid)}")
    grid.to_csv(M3_GRID_PATH, index=False)

    rows: list[dict] = []
    stats_cache: dict[tuple[str, str], dict[str, float]] = {}
    for _, row in manifest.sort_values(["condition_index", "seed_num"]).iterrows():
        for gamma, alpha in sorted(m3_pairs):
            for repeat_id in [1, 2, 3, 4, 5]:
                pair = (round(float(gamma), 2), round(float(alpha), 2))
                add_task(
                    rows,
                    row,
                    "m3_boundary_extension",
                    gamma=float(gamma),
                    alpha=float(alpha),
                    repeat_id=repeat_id,
                    stats_cache=stats_cache,
                    output_root=M3_OUTPUT_ROOT,
                    gamma_index=M3_GAMMA_INDEX[gamma],
                    alpha_index=M3_ALPHA_INDEX[alpha],
                )
                reused = pair in M3_REUSED_FROM_M2
                rows[-1]["reuse_from_m2"] = bool(reused)
                rows[-1]["fit_source"] = "m2_reuse" if reused else "m3_boundary_extension_fit"
                if reused:
                    source_key = (str(row["scenario_id"]), int(repeat_id))
                    if source_key not in reuse_lookup:
                        raise RuntimeError(f"Missing M2 reusable task for {source_key}")
                    rows[-1]["source_task_index"] = int(reuse_lookup[source_key])
                    rows[-1]["source_output_dir"] = str(M2_OUTPUT_ROOT)
                else:
                    rows[-1]["source_task_index"] = np.nan
                    rows[-1]["source_output_dir"] = str(M3_OUTPUT_ROOT)
    tasks = pd.DataFrame(rows)
    expected = len(manifest) * len(m3_pairs) * 5
    if len(tasks) != expected:
        raise RuntimeError(f"Unexpected M3 task count {len(tasks)}; expected {expected}")
    if tasks["algorithm_seed"].duplicated().any():
        dup = tasks[tasks["algorithm_seed"].duplicated(keep=False)].sort_values("algorithm_seed")
        raise RuntimeError(f"Mucha seed collision detected:\n{dup.head(20)}")
    tasks.to_csv(M3_TASK_PATH, index=False)
    print(
        json.dumps(
            {
                "status": "PASS",
                "task_path": str(M3_TASK_PATH),
                "grid_path": str(M3_GRID_PATH),
                "n_grid_pairs": int(len(grid)),
                "n_reused_m2_pairs": int(grid["reuse_from_m2"].sum()),
                "n_new_pairs": int((~grid["reuse_from_m2"]).sum()),
                "n_reused_m2_tasks": int(tasks["reuse_from_m2"].sum()),
                "n_new_fit_tasks": int((~tasks["reuse_from_m2"]).sum()),
                "n_tasks": int(len(tasks)),
                "n_scenarios": int(manifest["scenario_id"].nunique()),
                "repeats": 5,
                "output_dir": str(M3_OUTPUT_ROOT),
                "gamma_values": M3_GAMMAS,
                "alpha_values": M3_ALPHAS,
                "reused_pairs": grid[grid["reuse_from_m2"]][["gamma", "alpha"]].to_dict("records"),
                "m2_reuse_contract": "M2 winner gamma=2.00 alpha=0.10 is reused from completed M2 fits; all other M3 rows are newly fitted.",
                "substantive_gain_threshold_vs_m2_winner": M3_SUBSTANTIVE_GAIN_THRESHOLD,
                "m2_winner_macro_event_f1": M3_M2_WINNER_MACRO_EVENT_F1,
                "selection_rule": "WI_C9 macro Event-F1 after M3 scoring; if gamma=3.50 wins, expand no further unless gain over M2 winner is >= 0.0153146173.",
                "design_rationale": "Weighted M2 winner gamma=2.00 alpha=0.10 was at the upper gamma boundary, so M3 expands gamma to 3.50 and checks alpha around 0.10.",
            },
            indent=2,
        )
    )


def task_result_path(task_index: int) -> Path:
    return TASK_RESULT_DIR / f"task_{task_index:04d}_summary.csv"


def membership_path(task_index: int) -> Path:
    return MEMBERSHIP_DIR / f"task_{task_index:04d}_membership.csv"


def load_mucha_membership(path: Path) -> np.ndarray:
    m = pd.read_csv(path)
    week_cols = [c for c in m.columns if c.startswith("week_")]
    return m[week_cols].to_numpy(dtype=int)


def load_graph(split: str, scenario_id: str, week: int) -> nx.Graph:
    import networkx as nx

    edges = load_edges(split, scenario_id, week)
    g = nx.Graph()
    g.add_nodes_from(range(N_NODES))
    g.add_weighted_edges_from(
        zip(
            edges["source"].astype(int),
            edges["target"].astype(int),
            edges["weight"].astype(float),
        )
    )
    return g


def louvain_labels(split: str, scenario_id: str, week: int, gamma: float, seed: int) -> list[int]:
    from networkx.algorithms.community import louvain_communities

    graph = load_graph(split, scenario_id, week)
    active = [node for node, degree in graph.degree() if degree > 0]
    labels = [-1] * N_NODES
    if active:
        communities = louvain_communities(graph.subgraph(active), weight="weight", resolution=gamma, seed=seed)
        for cid, members in enumerate(communities):
            for node in members:
                labels[int(node)] = cid
    return labels


def summarise_pilot4() -> None:
    from sklearn.metrics import normalized_mutual_info_score

    ensure_dirs()
    tasks = pd.read_csv(PILOT4_TASK_PATH)
    files = [task_result_path(int(i)) for i in tasks["task_index"]]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise RuntimeError("Missing Pilot 4 result files:\n" + "\n".join(missing[:20]))
    summaries = pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    alpha0_rows = []
    for row in tasks[tasks["alpha"].astype(float).eq(0.0)].itertuples(index=False):
        mpath = membership_path(int(row.task_index))
        if not mpath.exists():
            continue
        mucha = load_mucha_membership(mpath)
        nmis = []
        for week in range(T_WEEKS):
            baseline = louvain_labels(str(row.split), str(row.scenario_id), week, float(row.gamma), int(row.algorithm_seed))
            nmis.append(normalized_mutual_info_score(baseline, mucha[:, week]))
        alpha0_rows.append(
            {
                "scenario_id": row.scenario_id,
                "condition_id": row.condition_id,
                "alpha": row.alpha,
                "gamma": row.gamma,
                "algorithm_seed": row.algorithm_seed,
                "alpha0_vs_static_louvain_weekly_nmi_mean": float(np.mean(nmis)),
                "alpha0_vs_static_louvain_weekly_nmi_min": float(np.min(nmis)),
            }
        )
    alpha0 = pd.DataFrame(alpha0_rows)
    diagnostics = summaries.merge(
        tasks[
            [
                "task_index",
                "condition_id",
                "sparsity",
                "alpha",
                "gamma",
                "mean_intralayer_degree",
                "scenario_weight_scale",
                "total_intralayer_weight",
                "total_interslice_weight",
                "interslice_to_intralayer_ratio",
            ]
        ],
        on=["task_index", "condition_id", "alpha", "gamma"],
        how="left",
    )
    direction = (
        diagnostics.groupby(["scenario_id", "condition_id", "sparsity", "alpha"], as_index=False)
        .agg(
            mean_k=("mean_k", "mean"),
            mean_persistence=("mean_persistence", "mean"),
            mean_turnover=("mean_turnover", "mean"),
            proxy_event_count=("proxy_event_count", "mean"),
            runtime_seconds=("runtime_seconds", "mean"),
            matlab_startup_seconds=("matlab_startup_seconds", "mean"),
            optimisation_seconds=("optimisation_seconds", "mean"),
            interslice_to_intralayer_ratio=("interslice_to_intralayer_ratio", "first"),
        )
        .sort_values(["condition_id", "alpha"])
    )
    direction_checks = []
    for condition_id, sub in direction.groupby("condition_id"):
        sub = sub.sort_values("alpha")
        direction_checks.append(
            {
                "condition_id": condition_id,
                "persistence_non_decreasing": bool(np.all(np.diff(sub["mean_persistence"]) >= -1e-9)),
                "turnover_non_increasing": bool(np.all(np.diff(sub["mean_turnover"]) <= 1e-9)),
                "event_count_non_increasing": bool(np.all(np.diff(sub["proxy_event_count"]) <= 1e-9)),
            }
        )
    checks = pd.DataFrame(direction_checks)
    diagnostics.to_csv(TABLE_DIR / "mucha_weighted_pilot4_task_summary.csv", index=False)
    direction.to_csv(TABLE_DIR / "mucha_weighted_pilot4_alpha_direction.csv", index=False)
    checks.to_csv(TABLE_DIR / "mucha_weighted_pilot4_direction_checks.csv", index=False)
    alpha0.to_csv(TABLE_DIR / "mucha_weighted_pilot4_alpha0_louvain_check.csv", index=False)
    direction_pass = bool(
        checks[["persistence_non_decreasing", "turnover_non_increasing", "event_count_non_increasing"]]
        .all()
        .all()
    ) if not checks.empty else False
    report = {
        "status": "PASS" if direction_pass else "FAIL_DIRECTION_GATE",
        "n_task_files": int(len(summaries)),
        "direction_checks_all_pass_proxy": direction_pass,
        "alpha0_louvain_nmi_min": float(alpha0["alpha0_vs_static_louvain_weekly_nmi_min"].min()) if not alpha0.empty else None,
        "note": "Pilot 4 uses proxy event-count diagnostics; M1 retention requires the v9 common evaluator.",
    }
    (REPORT_DIR / "mucha_weighted_pilot4_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and summarise Mucha weighted tasks.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-pilot4")
    sub.add_parser("prepare-m1")
    sub.add_parser("prepare-m2")
    sub.add_parser("prepare-m3")
    sub.add_parser("summarise-pilot4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "prepare-pilot4":
        prepare_pilot4()
    elif args.cmd == "prepare-m1":
        prepare_m1()
    elif args.cmd == "prepare-m2":
        prepare_m2()
    elif args.cmd == "prepare-m3":
        prepare_m3()
    elif args.cmd == "summarise-pilot4":
        summarise_pilot4()
    else:
        raise RuntimeError(args.cmd)


if __name__ == "__main__":
    main()
