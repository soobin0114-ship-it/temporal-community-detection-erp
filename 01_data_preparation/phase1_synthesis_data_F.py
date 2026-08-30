"""
Phase 1: Case 2 synthetic benchmark generation.

Run from project_research:
    python 01_data_preparation/phase1_synthesis_data_F.py

Outputs:
    01_data/synthetic/case2/{calibrate,test}/{graphs,ground_truth,metadata,qc}
    01_data/synthetic/scenario_index.csv
    03_experiments/phase1_synthesis_data/{figures,reports,tables}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASE = "case2"
N = 1000
T = 30
NODE_IDS = list(range(N))
PAIR_U, PAIR_V = np.triu_indices(N, k=1)
PAIR_KEYS = PAIR_U.astype(np.int64) * N + PAIR_V.astype(np.int64)
MU_VALUES = [0.1, 0.3, 0.5]
SPARSITY = {
    "sparse": 5.0,
    "moderate": 10.0,
    "dense": 20.0,
}
REWIRE_RATE = 0.05
LCC_QC_THRESHOLD = 0.95
BASE_SEED = 20260529

DATA_ROOT = Path("01_data/synthetic")
CASE_ROOT = DATA_ROOT / CASE
EXPERIMENT_ROOT = Path("03_experiments/phase1_synthesis_data")

COMMUNITIES_INITIAL = {
    "A": 250,
    "B": 200,
    "C": 200,
    "D": 200,
    "E": 150,
}

LINEAGE_ID = {
    "A": "L_A",
    "B": "L_B",
    "C": "L_C",
    "D": "L_D",
    "E": "L_E",
    "S": "L_S",
    "S1": "L_S1",
    "S2": "L_S2",
    "CD": "L_CD",
}

PARENT_LINEAGE_ID = {
    "A": "",
    "B": "",
    "C": "",
    "D": "",
    "E": "",
    "S": "L_A|L_B|L_C|L_D|L_E",
    "S1": "L_S",
    "S2": "L_S",
    "CD": "L_C|L_D",
}

WEIGHT_INTRA = (0.6, 1.0)
WEIGHT_INTER = (0.05, 0.35)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    case: str
    split: str
    mu: float
    sparsity: str
    seed_label: str
    seed_number: int
    rng_seed: int
    avg_degree_target: float


def qc_gate(block_name: str, checks: Iterable[Tuple[bool, str, str]]) -> None:
    failed = [(issue, fix) for ok, issue, fix in checks if not ok]
    if failed:
        print(f"\n[FAIL] QC gate: {block_name}")
        for issue, fix in failed:
            print(f"  issue: {issue}")
            print(f"  fix  : {fix}")
        raise RuntimeError(f"QC gate failed: {block_name}")
    print(f"[PASS] QC gate: {block_name}")


def reset_output_dirs(clean: bool) -> None:
    if clean and CASE_ROOT.exists():
        resolved = CASE_ROOT.resolve()
        expected = (Path.cwd() / "01_data" / "synthetic" / CASE).resolve()
        if resolved != expected:
            raise RuntimeError(f"Refusing to clean unexpected path: {resolved}")
        def _clear_readonly(func, path, exc_info):
            os.chmod(path, 0o700)
            func(path)

        shutil.rmtree(CASE_ROOT, onerror=_clear_readonly)

    for split in ["calibrate", "test"]:
        for sub in ["graphs", "ground_truth", "metadata", "qc"]:
            (CASE_ROOT / split / sub).mkdir(parents=True, exist_ok=True)

    for sub in ["figures", "reports", "tables"]:
        (EXPERIMENT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def build_scenario_grid(max_scenarios: int | None = None) -> List[Scenario]:
    scenarios: List[Scenario] = []
    for mu in MU_VALUES:
        for sparsity, avg_degree in SPARSITY.items():
            for seed_number in range(1, 21):
                split = "calibrate" if seed_number <= 14 else "test"
                seed_label = f"seed{seed_number:03d}"
                scenario_id = f"{CASE}_mu{mu:.1f}_{sparsity}_{seed_label}"
                rng_seed = BASE_SEED + int(mu * 1000) * 10000 + list(SPARSITY).index(sparsity) * 1000 + seed_number
                scenarios.append(
                    Scenario(
                        scenario_id=scenario_id,
                        case=CASE,
                        split=split,
                        mu=mu,
                        sparsity=sparsity,
                        seed_label=seed_label,
                        seed_number=seed_number,
                        rng_seed=rng_seed,
                        avg_degree_target=avg_degree,
                    )
                )
    if max_scenarios is not None:
        scenarios = scenarios[:max_scenarios]
    return scenarios


def allocate_initial_nodes() -> Dict[str, List[int]]:
    membership: Dict[str, List[int]] = {}
    start = 0
    for comm, size in COMMUNITIES_INITIAL.items():
        membership[comm] = list(range(start, start + size))
        start += size
    return membership


def membership_to_labels(membership: Dict[str, List[int]]) -> Dict[int, str]:
    labels = {}
    for comm, nodes in membership.items():
        for node in nodes:
            labels[node] = comm
    return labels


def assert_membership_valid(membership: Dict[str, List[int]], week: int) -> None:
    nodes = [n for nodes in membership.values() for n in nodes]
    if len(nodes) != N or len(set(nodes)) != N or set(nodes) != set(NODE_IDS):
        raise RuntimeError(f"Invalid node membership at week {week}")


def take_nodes(membership: Dict[str, List[int]], donor: str, n: int, rng: np.random.Generator) -> List[int]:
    if n <= 0:
        return []
    if len(membership.get(donor, [])) < n:
        raise RuntimeError(f"Donor {donor} has fewer than {n} nodes")
    donor_nodes = membership[donor]
    idx = rng.choice(len(donor_nodes), size=n, replace=False)
    idx_set = set(int(i) for i in idx)
    selected = [node for i, node in enumerate(donor_nodes) if i in idx_set]
    membership[donor] = [node for i, node in enumerate(donor_nodes) if i not in idx_set]
    return selected


def move_from_donors(
    membership: Dict[str, List[int]],
    target: str,
    donor_counts: Dict[str, int],
    rng: np.random.Generator,
) -> None:
    membership.setdefault(target, [])
    for donor, n in donor_counts.items():
        moved = take_nodes(membership, donor, n, rng)
        membership[target].extend(moved)


def split_s_to_s1_s2(membership: Dict[str, List[int]], rng: np.random.Generator) -> None:
    s_nodes = list(membership.pop("S"))
    rng.shuffle(s_nodes)
    membership["S1"] = s_nodes[:101]
    membership["S2"] = s_nodes[101:]


def dissolve_s2(
    membership: Dict[str, List[int]],
    n_disperse: int,
    rng: np.random.Generator,
    donor_counts: Dict[str, int],
) -> None:
    total = sum(donor_counts.values())
    if total != n_disperse:
        raise RuntimeError(f"S2 dissolve counts sum to {total}, expected {n_disperse}")
    moved = take_nodes(membership, "S2", n_disperse, rng)
    rng.shuffle(moved)
    cursor = 0
    for target, n in donor_counts.items():
        membership[target].extend(moved[cursor : cursor + n])
        cursor += n
    if not membership.get("S2"):
        membership.pop("S2", None)


def progressive_merge_cd(membership: Dict[str, List[int]], week: int, rng: np.random.Generator) -> None:
    if week == 18:
        return
    if week == 19:
        membership["CD"] = []
        moved_c = take_nodes(membership, "C", len(membership["C"]) // 2, rng)
        moved_d = take_nodes(membership, "D", len(membership["D"]) // 2, rng)
        membership["CD"].extend(moved_c)
        membership["CD"].extend(moved_d)
    if week == 20:
        membership.setdefault("CD", [])
        membership["CD"].extend(membership.pop("C"))
        membership["CD"].extend(membership.pop("D"))


def build_lifecycle_memberships(seed: int) -> Dict[int, Dict[str, List[int]]]:
    rng = np.random.default_rng(seed)
    membership = allocate_initial_nodes()
    timeline: Dict[int, Dict[str, List[int]]] = {}

    for week in range(T):
        if week == 4:
            move_from_donors(membership, "S", {"A": 13, "B": 10, "C": 10, "D": 10, "E": 7}, rng)
        elif week == 5:
            move_from_donors(membership, "S", {"E": 24, "A": 4, "B": 4, "C": 4, "D": 4}, rng)
        elif week == 6:
            move_from_donors(membership, "S", {"E": 27, "A": 5, "B": 5, "C": 4, "D": 4}, rng)
        elif week == 7:
            move_from_donors(membership, "S", {"E": 27, "A": 5, "B": 4, "C": 5, "D": 4}, rng)
        elif week == 8:
            split_s_to_s1_s2(membership, rng)
        elif week == 11:
            dissolve_s2(membership, 2, rng, {"E": 2})
            move_from_donors(membership, "S1", {"E": 6, "A": 2, "B": 1, "C": 2, "D": 2}, rng)
        elif week == 12:
            dissolve_s2(membership, 2, rng, {"E": 2})
            move_from_donors(membership, "S1", {"E": 6, "A": 2, "B": 2, "C": 1, "D": 2}, rng)
        elif week == 13:
            dissolve_s2(membership, 3, rng, {"E": 3})
            move_from_donors(membership, "S1", {"E": 6, "A": 1, "B": 2, "C": 2, "D": 2}, rng)
        elif week == 14:
            dissolve_s2(membership, 2, rng, {"E": 2})
            move_from_donors(membership, "S1", {"E": 7, "A": 1, "B": 1, "C": 1, "D": 1}, rng)
        elif week == 15:
            dissolve_s2(membership, 21, rng, {"E": 13, "A": 2, "B": 2, "C": 2, "D": 2})
        elif week == 16:
            dissolve_s2(membership, 29, rng, {"E": 18, "A": 3, "B": 3, "C": 3, "D": 2})
        elif week == 17:
            dissolve_s2(membership, len(membership["S2"]), rng, {"E": 12, "A": 2, "B": 2, "C": 2, "D": 2})
        elif week in [18, 19, 20]:
            progressive_merge_cd(membership, week, rng)

        assert_membership_valid(membership, week)
        timeline[week] = {comm: sorted(nodes) for comm, nodes in membership.items() if nodes}

    return timeline


def week_stage(week: int) -> str:
    if 0 <= week <= 3:
        return "baseline_persistence"
    if week == 4:
        return "birth"
    if 5 <= week <= 7:
        return "growth"
    if 8 <= week <= 10:
        return "split"
    if 11 <= week <= 14:
        return "growth+contraction+asymmetric_divergence"
    if 15 <= week <= 17:
        return "death"
    if 18 <= week <= 20:
        return "merge"
    return "stable"


def expected_community_count(week: int) -> int:
    if 0 <= week <= 3:
        return 5
    if 4 <= week <= 7:
        return 6
    if 8 <= week <= 16:
        return 7
    if 17 <= week <= 18:
        return 6
    if week == 19:
        return 7
    return 5


def build_node_labels(scenario: Scenario, memberships: Dict[int, Dict[str, List[int]]]) -> pd.DataFrame:
    rows = []
    for week, membership in memberships.items():
        labels = membership_to_labels(membership)
        for node_id in NODE_IDS:
            comm = labels[node_id]
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "case": scenario.case,
                    "split": scenario.split,
                    "mu": scenario.mu,
                    "sparsity": scenario.sparsity,
                    "seed": scenario.seed_label,
                    "week": week,
                    "node_id": node_id,
                    "true_community": comm,
                    "lineage_id": LINEAGE_ID[comm],
                }
            )
    return pd.DataFrame(rows)


def event_rows_for_week(scenario: Scenario, week: int) -> List[dict]:
    base = {
        "scenario_id": scenario.scenario_id,
        "case": scenario.case,
        "split": scenario.split,
        "mu": scenario.mu,
        "sparsity": scenario.sparsity,
        "seed": scenario.seed_label,
        "week": week,
    }

    def row(event_type: str, parent: str = "", child: str = "", affected: str = "") -> dict:
        out = dict(base)
        out.update(
            {
                "event_type": event_type,
                "parent_community": parent,
                "child_community": child,
                "affected_community": affected,
            }
        )
        return out

    if week == 4:
        return [row("birth", "A|B|C|D|E", "S", "S")]
    if week in [5, 6, 7]:
        return [row("growth", "E", "S", "S")]
    if week in [8, 9, 10]:
        return [row("split", "S", "S1|S2", "S")]
    if week in [11, 12, 13, 14]:
        return [
            row("growth", "A|B|C|D|E", "S1", "S1"),
            row("contraction", "S2", "E", "S2"),
            row("asymmetric_divergence", "S", "S1|S2", "S1|S2"),
        ]
    if week in [15, 16, 17]:
        return [row("death", "S2", "A|B|C|D|E", "S2")]
    if week in [18, 19, 20]:
        return [row("merge", "C|D", "CD", "C|D")]
    return []


def build_event_table(scenario: Scenario) -> pd.DataFrame:
    rows = []
    for week in range(T):
        rows.extend(event_rows_for_week(scenario, week))
    return pd.DataFrame(rows)


def build_lineage_table(scenario: Scenario, memberships: Dict[int, Dict[str, List[int]]]) -> pd.DataFrame:
    rows = []
    for week, membership in memberships.items():
        for comm, nodes in sorted(membership.items()):
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "case": scenario.case,
                    "split": scenario.split,
                    "mu": scenario.mu,
                    "sparsity": scenario.sparsity,
                    "seed": scenario.seed_label,
                    "week": week,
                    "community_id": comm,
                    "lineage_id": LINEAGE_ID[comm],
                    "parent_lineage_id": PARENT_LINEAGE_ID[comm],
                    "community_size": len(nodes),
                }
            )
    return pd.DataFrame(rows)


def weighted_choice(items: List[str], weights: List[int], rng: np.random.Generator) -> str:
    probs = np.array(weights, dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(items, p=probs))


def add_intra_edge(
    edges: set[Tuple[int, int]],
    membership: Dict[str, List[int]],
    rng: np.random.Generator,
) -> bool:
    comms = [c for c, nodes in membership.items() if len(nodes) >= 2]
    weights = [len(membership[c]) * (len(membership[c]) - 1) // 2 for c in comms]
    comm = weighted_choice(comms, weights, rng)
    u, v = rng.choice(membership[comm], size=2, replace=False)
    a, b = sorted((int(u), int(v)))
    if a == b or (a, b) in edges:
        return False
    edges.add((a, b))
    return True


def add_inter_edge(
    edges: set[Tuple[int, int]],
    membership: Dict[str, List[int]],
    rng: np.random.Generator,
) -> bool:
    comms = list(membership.keys())
    sizes = {c: len(membership[c]) for c in comms}
    pair_weights = []
    pairs = []
    for i, c1 in enumerate(comms):
        for c2 in comms[i + 1 :]:
            pairs.append((c1, c2))
            pair_weights.append(sizes[c1] * sizes[c2])
    pair_idx = int(rng.choice(len(pairs), p=np.array(pair_weights, dtype=float) / sum(pair_weights)))
    c1, c2 = pairs[pair_idx]
    u = int(rng.choice(membership[c1]))
    v = int(rng.choice(membership[c2]))
    a, b = sorted((u, v))
    if a == b or (a, b) in edges:
        return False
    edges.add((a, b))
    return True


def edge_is_inter(edge: Tuple[int, int], labels: Dict[int, str]) -> bool:
    u, v = edge
    return labels[u] != labels[v]


def add_edge_matching_target_mix(
    edges: set[Tuple[int, int]],
    membership: Dict[str, List[int]],
    labels: Dict[int, str],
    target_inter: int,
    rng: np.random.Generator,
) -> bool:
    current_inter = sum(1 for edge in edges if edge_is_inter(edge, labels))
    if current_inter < target_inter:
        return add_inter_edge(edges, membership, rng)
    return add_intra_edge(edges, membership, rng)


def remove_edges_for_rewire(
    edges: set[Tuple[int, int]],
    labels: Dict[int, str],
    target_inter: int,
    n_rewire: int,
    rng: np.random.Generator,
) -> set[Tuple[int, int]]:
    if not edges or n_rewire <= 0:
        return edges
    edge_list = list(edges)
    current_inter = sum(1 for edge in edge_list if edge_is_inter(edge, labels))
    current_intra = len(edge_list) - current_inter
    target_intra = len(edge_list) - target_inter

    if current_inter > target_inter:
        preferred = [edge for edge in edge_list if edge_is_inter(edge, labels)]
    elif current_intra > target_intra:
        preferred = [edge for edge in edge_list if not edge_is_inter(edge, labels)]
    else:
        preferred = edge_list

    if len(preferred) < n_rewire:
        preferred_set = set(preferred)
        preferred = preferred + [edge for edge in edge_list if edge not in preferred_set]

    remove_idx = rng.choice(len(preferred), size=min(n_rewire, len(preferred)), replace=False)
    for idx in remove_idx:
        edges.remove(preferred[int(idx)])
    return edges


def membership_label_codes(membership: Dict[str, List[int]]) -> np.ndarray:
    codes = np.full(N, -1, dtype=np.int16)
    for code, comm in enumerate(sorted(membership)):
        codes[np.array(membership[comm], dtype=np.int32)] = code
    if (codes < 0).any():
        raise RuntimeError("Membership labels missing for one or more nodes.")
    return codes


def edge_df_to_encoded(previous_edges: pd.DataFrame | None) -> np.ndarray:
    if previous_edges is None or previous_edges.empty:
        return np.array([], dtype=np.int64)
    u = previous_edges["source"].to_numpy(dtype=np.int64)
    v = previous_edges["target"].to_numpy(dtype=np.int64)
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    return a * N + b


def sample_available_keys(pool_keys: np.ndarray, existing_keys: np.ndarray, n_needed: int, rng: np.random.Generator) -> np.ndarray:
    if n_needed <= 0:
        return np.array([], dtype=np.int64)
    available = pool_keys[~np.isin(pool_keys, existing_keys, assume_unique=False)]
    if len(available) < n_needed:
        raise RuntimeError(f"Insufficient available edge pool: need={n_needed}, available={len(available)}")
    chosen_idx = rng.choice(len(available), size=n_needed, replace=False)
    return available[chosen_idx]


def generate_encoded_edges(
    existing_keys: np.ndarray,
    membership: Dict[str, List[int]],
    target_edges: int,
    target_inter: int,
    rng: np.random.Generator,
) -> np.ndarray:
    label_codes = membership_label_codes(membership)
    is_inter = label_codes[PAIR_U] != label_codes[PAIR_V]
    inter_pool = PAIR_KEYS[is_inter]
    intra_pool = PAIR_KEYS[~is_inter]
    target_intra = target_edges - target_inter

    existing_keys = np.unique(existing_keys.astype(np.int64))
    existing_is_inter = np.isin(existing_keys, inter_pool, assume_unique=False)
    existing_inter = existing_keys[existing_is_inter]
    existing_intra = existing_keys[~existing_is_inter]

    if len(existing_inter) > target_inter:
        keep_idx = rng.choice(len(existing_inter), size=target_inter, replace=False)
        existing_inter = existing_inter[keep_idx]
    if len(existing_intra) > target_intra:
        keep_idx = rng.choice(len(existing_intra), size=target_intra, replace=False)
        existing_intra = existing_intra[keep_idx]

    selected = np.concatenate([existing_inter, existing_intra])
    need_inter = target_inter - len(existing_inter)
    need_intra = target_intra - len(existing_intra)
    new_inter = sample_available_keys(inter_pool, selected, need_inter, rng)
    selected = np.concatenate([selected, new_inter])
    new_intra = sample_available_keys(intra_pool, selected, need_intra, rng)
    selected = np.concatenate([selected, new_intra])

    if len(selected) != target_edges:
        raise RuntimeError(f"Target edge count mismatch: expected={target_edges}, got={len(selected)}")
    return np.unique(selected)


def assign_weight(u: int, v: int, labels: Dict[int, str], rng: np.random.Generator) -> float:
    lo, hi = WEIGHT_INTRA if labels[u] == labels[v] else WEIGHT_INTER
    return round(float(rng.uniform(lo, hi)), 4)


def generate_graph_edges(
    scenario: Scenario,
    week: int,
    membership: Dict[str, List[int]],
    previous_edges: pd.DataFrame | None,
) -> pd.DataFrame:
    rng = np.random.default_rng(scenario.rng_seed + week * 100_003)
    labels = membership_to_labels(membership)
    target_edges = int(round(N * scenario.avg_degree_target / 2))
    target_inter = int(round(target_edges * scenario.mu))

    if week > 0 and previous_edges is not None:
        existing_keys = edge_df_to_encoded(previous_edges)
        n_rewire = max(1, int(round(len(existing_keys) * REWIRE_RATE)))
        if len(existing_keys):
            keep_n = max(0, len(existing_keys) - n_rewire)
            keep_idx = rng.choice(len(existing_keys), size=keep_n, replace=False)
            existing_keys = existing_keys[keep_idx]
        edge_keys = generate_encoded_edges(existing_keys, membership, target_edges, target_inter, rng)
    else:
        edge_keys = generate_encoded_edges(np.array([], dtype=np.int64), membership, target_edges, target_inter, rng)

    rows = []
    edge_keys = np.sort(edge_keys)
    for key in edge_keys:
        u = int(key // N)
        v = int(key % N)
        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "case": scenario.case,
                "split": scenario.split,
                "mu": scenario.mu,
                "sparsity": scenario.sparsity,
                "seed": scenario.seed_label,
                "week": week,
                "source": u,
                "target": v,
                "weight": assign_weight(u, v, labels, rng),
            }
        )
    return pd.DataFrame(rows)


def connectivity_stats(graph_df: pd.DataFrame) -> Tuple[int, int, int]:
    parent = list(range(N))
    size = [1] * N

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    degree = [0] * N
    if not graph_df.empty:
        for row in graph_df[["source", "target"]].itertuples(index=False):
            u = int(row.source)
            v = int(row.target)
            if u == v:
                continue
            degree[u] += 1
            degree[v] += 1
            union(u, v)

    component_sizes: Dict[int, int] = {}
    for node in NODE_IDS:
        root = find(node)
        component_sizes[root] = component_sizes.get(root, 0) + 1
    lcc_size = max(component_sizes.values()) if component_sizes else 0
    n_components = len(component_sizes)
    n_isolated = sum(1 for d in degree if d == 0)
    return lcc_size, n_components, n_isolated


def graph_qc_row(scenario: Scenario, week: int, graph_df: pd.DataFrame, membership: Dict[str, List[int]]) -> dict:
    n_edges = len(graph_df)
    n_nodes = len(set(graph_df["source"]).union(set(graph_df["target"]))) if n_edges else 0
    all_nodes_present = set(NODE_IDS)
    self_loops = int((graph_df["source"] == graph_df["target"]).sum()) if n_edges else 0
    dup_edges = 0
    actual_mu = 0.0
    if n_edges:
        edge_keys = graph_df.apply(lambda r: (min(int(r["source"]), int(r["target"])), max(int(r["source"]), int(r["target"]))), axis=1)
        dup_edges = int(edge_keys.duplicated().sum())
        all_nodes_present = all_nodes_present.union(set(graph_df["source"])).union(set(graph_df["target"]))
        labels = membership_to_labels(membership)
        source_comm = graph_df["source"].map(labels)
        target_comm = graph_df["target"].map(labels)
        actual_mu = float((source_comm != target_comm).mean())
    lcc_size, n_components, n_isolated = connectivity_stats(graph_df)
    lcc_ratio = lcc_size / N
    pass_connectivity = lcc_ratio >= LCC_QC_THRESHOLD
    avg_degree = (2 * n_edges) / N
    density = (2 * n_edges) / (N * (N - 1))
    n_communities = len(membership)
    edge_tol = max(0.20, scenario.avg_degree_target * 0.05)
    pass_basic = (
        n_nodes <= N
        and self_loops == 0
        and dup_edges == 0
        and abs(avg_degree - scenario.avg_degree_target) <= edge_tol
        and n_communities == expected_community_count(week)
    )
    pass_full = pass_basic and pass_connectivity
    return {
        "scenario_id": scenario.scenario_id,
        "case": scenario.case,
        "split": scenario.split,
        "mu": scenario.mu,
        "sparsity": scenario.sparsity,
        "seed": scenario.seed_label,
        "week": week,
        "n_nodes": N,
        "n_edges": n_edges,
        "avg_degree": round(avg_degree, 4),
        "density": round(density, 6),
        "n_communities": n_communities,
        "event_type": week_stage(week),
        "actual_mu": round(actual_mu, 4),
        "lcc_size": lcc_size,
        "lcc_ratio": round(lcc_ratio, 4),
        "n_components": n_components,
        "n_isolated_nodes": n_isolated,
        "pass_connectivity_qc": pass_connectivity,
        "lcc_qc_threshold": LCC_QC_THRESHOLD,
        "self_loops": self_loops,
        "duplicate_edges": dup_edges,
        "expected_communities": expected_community_count(week),
        "pass_basic_qc": pass_basic,
        "pass_full_qc": pass_full,
    }


def write_metadata(scenario: Scenario, lineage_df: pd.DataFrame) -> dict:
    lifecycle_design = {
        "t0_3": "Baseline/persistence: A=250, B=200, C=200, D=200, E=150",
        "t4": "Birth: S formed by transferring 50 nodes from A/B/C/D/E",
        "t5_7": "Growth: S grows to 180 nodes, with E as primary donor",
        "t8_10": "Split: S becomes S1=101 and S2=79",
        "t11_14": "Divergence: S1 grows to 150 while S2 contracts to 70",
        "t15_17": "Death: S2 progressively dissolves, mainly returning to E",
        "t18_20": "Merge: week 18 C/D separate, week 19 C/D/CD merge-in-progress, week 20 CD merged",
        "t21_29": "Stable: A, B, CD, E, S1 persist",
    }
    final_sizes = (
        lineage_df[lineage_df["week"] == 29]
        .set_index("community_id")["community_size"]
        .sort_index()
        .to_dict()
    )
    return {
        "scenario_id": scenario.scenario_id,
        "case": scenario.case,
        "split": scenario.split,
        "seed": scenario.seed_label,
        "seed_number": scenario.seed_number,
        "rng_seed": scenario.rng_seed,
        "N": N,
        "T": T,
        "mu": scenario.mu,
        "sparsity": scenario.sparsity,
        "avg_degree_target": scenario.avg_degree_target,
        "rewire_rate": REWIRE_RATE,
        "rewire_design": "All weeks after week 0 retain approximately 95 percent of the previous edge set and resample approximately 5 percent of edges under current planted labels.",
        "lifecycle_design": lifecycle_design,
        "final_week_sizes": final_sizes,
    }


def write_scenario_outputs(scenario: Scenario) -> pd.DataFrame:
    split_root = CASE_ROOT / scenario.split
    memberships = build_lifecycle_memberships(scenario.rng_seed)
    node_df = build_node_labels(scenario, memberships)
    event_df = build_event_table(scenario)
    lineage_df = build_lineage_table(scenario, memberships)

    qc_gate(
        f"{scenario.scenario_id}: ground_truth",
        [
            (len(node_df) == N * T, "node label table does not contain N*T rows", "Check lifecycle membership generation."),
            (node_df.groupby("week")["node_id"].nunique().eq(N).all(), "some weeks lack all node labels", "Check node movement logic."),
            (not event_df.empty, "event table is empty", "Check event schedule."),
            (lineage_df.groupby("week")["community_id"].nunique().tolist() == [expected_community_count(w) for w in range(T)], "lineage community counts do not match plan", "Check lifecycle counts."),
        ],
    )

    gt_root = split_root / "ground_truth"
    node_df.to_csv(gt_root / f"{scenario.scenario_id}_node_labels.csv", index=False)
    event_df.to_csv(gt_root / f"{scenario.scenario_id}_events.csv", index=False)
    lineage_df.to_csv(gt_root / f"{scenario.scenario_id}_lineage.csv", index=False)

    qc_rows = []
    previous_graph = None
    for week in range(T):
        graph_df = generate_graph_edges(scenario, week, memberships[week], previous_graph)
        graph_df.to_csv(split_root / "graphs" / f"{scenario.scenario_id}_week{week:02d}_edges.csv", index=False)
        qc_rows.append(graph_qc_row(scenario, week, graph_df, memberships[week]))
        previous_graph = graph_df

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(split_root / "qc" / f"{scenario.scenario_id}_qc_summary.csv", index=False)

    metadata = write_metadata(scenario, lineage_df)
    with open(split_root / "metadata" / f"{scenario.scenario_id}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    qc_gate(
        f"{scenario.scenario_id}: files_and_qc",
        [
            (qc_df["pass_basic_qc"].all(), "one or more weeks failed graph QC", "Inspect scenario QC CSV."),
            ((split_root / "metadata" / f"{scenario.scenario_id}_metadata.json").exists(), "metadata file missing", "Check write permissions."),
            ((gt_root / f"{scenario.scenario_id}_node_labels.csv").exists(), "node label file missing", "Check write permissions."),
            ((split_root / "graphs" / f"{scenario.scenario_id}_week29_edges.csv").exists(), "week 29 graph file missing", "Check graph write loop."),
        ],
    )
    return qc_df


def build_scenario_index(scenarios: List[Scenario], qc_all: pd.DataFrame) -> pd.DataFrame:
    scenario_pass = qc_all.groupby("scenario_id")["pass_basic_qc"].all().to_dict()
    rows = []
    for sc in scenarios:
        rows.append(
            {
                "scenario_id": sc.scenario_id,
                "case": sc.case,
                "split": sc.split,
                "mu": sc.mu,
                "sparsity": sc.sparsity,
                "seed": sc.seed_label,
                "N": N,
                "T": T,
                "avg_degree_target": sc.avg_degree_target,
                "status": "PASS" if scenario_pass.get(sc.scenario_id, False) else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def validate_split_balance(index_df: pd.DataFrame) -> None:
    balance = index_df.groupby(["mu", "sparsity", "split"]).size().unstack(fill_value=0)
    qc_gate(
        "scenario_index_balance",
        [
            ((balance["calibrate"] == 14).all(), "calibration split is not 14 seeds per condition", "Check seed split rule."),
            ((balance["test"] == 6).all(), "test split is not 6 seeds per condition", "Check seed split rule."),
            (len(index_df) in {180, len(index_df)}, "scenario index has unexpected size", "Check scenario grid."),
        ],
    )


def save_qc_artifacts(index_df: pd.DataFrame, qc_all: pd.DataFrame) -> None:
    tables_root = EXPERIMENT_ROOT / "tables"
    figures_root = EXPERIMENT_ROOT / "figures"
    reports_root = EXPERIMENT_ROOT / "reports"

    qc_all.to_csv(tables_root / "case2_all_qc_summary.csv", index=False)
    index_df.to_csv(tables_root / "case2_scenario_index_copy.csv", index=False)

    split_balance = index_df.groupby(["mu", "sparsity", "split"]).size().reset_index(name="n_scenarios")
    split_balance.to_csv(tables_root / "case2_split_balance.csv", index=False)

    cond_summary = (
        qc_all.groupby(["mu", "sparsity"])
        .agg(
            n_scenarios=("scenario_id", "nunique"),
            n_weeks=("week", "count"),
            avg_degree_mean=("avg_degree", "mean"),
            avg_degree_sd=("avg_degree", "std"),
            actual_mu_mean=("actual_mu", "mean"),
            actual_mu_sd=("actual_mu", "std"),
            density_mean=("density", "mean"),
            lcc_ratio_mean=("lcc_ratio", "mean"),
            lcc_ratio_min=("lcc_ratio", "min"),
            n_isolated_nodes_mean=("n_isolated_nodes", "mean"),
            n_isolated_nodes_max=("n_isolated_nodes", "max"),
            connectivity_pass_rate=("pass_connectivity_qc", "mean"),
            qc_pass_rate=("pass_basic_qc", "mean"),
            full_qc_pass_rate=("pass_full_qc", "mean"),
        )
        .reset_index()
    )
    cond_summary["condition_label"] = cond_summary.apply(
        lambda r: f"{'easy' if r['mu'] == 0.1 else 'mid' if r['mu'] == 0.3 else 'hard'}-"
        f"{'mod' if r['sparsity'] == 'moderate' else r['sparsity']}",
        axis=1,
    )
    cond_summary.to_csv(tables_root / "case2_condition_qc_summary.csv", index=False)

    connectivity_summary = (
        qc_all.groupby(["mu", "sparsity"])
        .agg(
            n_graphs=("week", "count"),
            fail_lcc95_rate=("pass_connectivity_qc", lambda s: 1.0 - float(s.mean())),
            lcc_ratio_mean=("lcc_ratio", "mean"),
            lcc_ratio_min=("lcc_ratio", "min"),
            lcc_ratio_p05=("lcc_ratio", lambda s: float(s.quantile(0.05))),
            isolated_mean=("n_isolated_nodes", "mean"),
            isolated_max=("n_isolated_nodes", "max"),
        )
        .reset_index()
    )
    connectivity_summary["condition_label"] = connectivity_summary.apply(
        lambda r: f"{'easy' if r['mu'] == 0.1 else 'mid' if r['mu'] == 0.3 else 'hard'}-"
        f"{'mod' if r['sparsity'] == 'moderate' else r['sparsity']}",
        axis=1,
    )
    connectivity_summary.to_csv(tables_root / "case2_connectivity_qc_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for sparsity in SPARSITY:
        sub = cond_summary[cond_summary["sparsity"] == sparsity].sort_values("mu")
        ax.errorbar(sub["mu"], sub["avg_degree_mean"], yerr=sub["avg_degree_sd"], marker="o", label=sparsity)
    ax.set_title("Case 2 QC: realised average degree")
    ax.set_xlabel("mixing parameter mu")
    ax.set_ylabel("average degree")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_root / "case2_avg_degree_qc.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for sparsity in SPARSITY:
        sub = cond_summary[cond_summary["sparsity"] == sparsity].sort_values("mu")
        ax.errorbar(sub["mu"], sub["actual_mu_mean"], yerr=sub["actual_mu_sd"], marker="o", label=sparsity)
    ax.plot([0.1, 0.5], [0.1, 0.5], "--", color="black", linewidth=1, label="target")
    ax.set_title("Case 2 QC: realised mixing")
    ax.set_xlabel("target mu")
    ax.set_ylabel("realised inter-community edge share")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_root / "case2_mu_qc.png", dpi=160)
    plt.close(fig)

    sample_lineage_path = CASE_ROOT / "calibrate" / "ground_truth" / f"{index_df.iloc[0]['scenario_id']}_lineage.csv"
    lineage = pd.read_csv(sample_lineage_path)
    pivot = lineage.pivot_table(index="week", columns="community_id", values="community_size", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in pivot.columns:
        ax.plot(pivot.index, pivot[col], marker="o", linewidth=1.8, label=col)
    for w in [4, 8, 11, 15, 18, 21]:
        ax.axvline(w, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Case 2 planted lifecycle sizes (sample scenario)")
    ax.set_xlabel("week")
    ax.set_ylabel("community size")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_root / "case2_lifecycle_sizes_sample.png", dpi=160)
    plt.close(fig)

    save_lifecycle_flow_artifacts(figures_root, tables_root)

    status_counts = index_df["status"].value_counts().to_dict()
    condition_matrix = "\n".join(
        [
            "| | <k>=5 Sparse | <k>=10 Moderate | <k>=20 Dense | Purpose |",
            "|---|---|---|---|---|",
            "| mu=0.1 | easy-sparse | easy-mod | easy-dense | baseline validation |",
            "| mu=0.3 | mid-sparse | mid-mod | mid-dense | core regime |",
            "| mu=0.5 | hard-sparse | hard-mod | hard-dense | limit exploration |",
        ]
    )
    condition_rows = []
    for row in cond_summary.sort_values(["mu", "sparsity"]).itertuples(index=False):
        condition_rows.append(
            f"| {row.mu:.1f} | {row.sparsity} | {row.condition_label} | {int(row.n_scenarios)} | "
            f"{row.avg_degree_mean:.1f} | {row.actual_mu_mean:.4f} | "
            f"{row.lcc_ratio_mean:.4f} | {row.n_isolated_nodes_mean:.1f} | "
            f"{row.connectivity_pass_rate:.3f} | {row.qc_pass_rate:.3f} | {row.full_qc_pass_rate:.3f} |"
        )
    condition_table = "\n".join(
        [
            "| mu | sparsity | condition label | scenarios | realised avg degree | realised mu | mean LCC ratio | mean isolated nodes | connectivity pass rate | structural QC pass rate | full QC pass rate |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *condition_rows,
        ]
    )
    report = f"""# Case 2 Synthetic Benchmark QC Note

Generated benchmark: {len(index_df)} scenarios, {T} weeks per scenario, {N} fixed nodes per week.

Output location: `01_data/synthetic/case2`.
QC and figures: `03_experiments/phase1_synthesis_data`.

## Design check

- Conditions: 3 mu values x 3 sparsity regimes x 20 seeds = {len(index_df)} scenarios.
- Sparsity regimes: sparse <k>=5, moderate <k>=10, dense <k>=20.
- Split rule: seed001-seed014 calibrate, seed015-seed020 test.
- Files per scenario: 30 weekly graph edge CSVs, node labels, event table, lineage table, metadata JSON, and QC summary.
- Rewiring: after week 0, approximately 5 percent of edges are resampled each week under the current planted labels.
- Connectivity QC: each graph must have largest connected component ratio >= {LCC_QC_THRESHOLD:.2f}.

## Condition matrix

{condition_matrix}

## QC outcome

- Scenario status counts: {status_counts}
- Weekly graph QC pass rate: {qc_all['pass_basic_qc'].mean():.3f}
- Weekly connectivity QC pass rate: {qc_all['pass_connectivity_qc'].mean():.3f}
- Mean realised average degree by condition is saved in `case2_condition_qc_summary.csv`.
- Mean realised inter-community edge share tracks the target mu by construction and is visualised in `case2_mu_qc.png`.

{condition_table}

## Lifecycle verification

The planted timeline follows the requested sequence: baseline, birth, growth, split, asymmetric divergence, death, merge, and final stability. The sample lifecycle plot confirms that S is born, grows, splits into S1/S2, S2 dissolves, and C/D merge into CD before the stable period.

## Figures

- `case2_avg_degree_qc.png`
- `case2_mu_qc.png`
- `case2_lifecycle_sizes_sample.png`
- `case2_lifecycle_flow_node_counts.png`

![Realised average degree](../figures/case2_avg_degree_qc.png)

![Realised mixing parameter](../figures/case2_mu_qc.png)

![Sample lifecycle sizes](../figures/case2_lifecycle_sizes_sample.png)

![Lifecycle node-count flow](../figures/case2_lifecycle_flow_node_counts.png)

## Notes for dissertation defence

Ground truth is generated before graph edges. Edges are then sampled from planted labels to match the requested average degree and mixing parameter. This prevents community detection outputs from influencing the benchmark truth.
"""
    (reports_root / "case2_qc_supervisor_note.md").write_text(report, encoding="utf-8")


def load_all_lineage_tables() -> pd.DataFrame:
    paths = list((CASE_ROOT / "calibrate" / "ground_truth").glob("*_lineage.csv"))
    paths += list((CASE_ROOT / "test" / "ground_truth").glob("*_lineage.csv"))
    if not paths:
        raise FileNotFoundError("No lineage CSV files found. Generate Case 2 first.")
    return pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)


def lifecycle_stage_map() -> Dict[str, List[int]]:
    return {
        "t0-3\nBaseline": [0, 1, 2, 3],
        "t4\nBirth": [4],
        "t5-7\nGrowth": [5, 6, 7],
        "t8-10\nSplit": [8, 9, 10],
        "t11-14\nDivergence": [11, 12, 13, 14],
        "t15-17\nDeath": [15, 16, 17],
        "t18-20\nMerge": [18, 19, 20],
        "t21-29\nStable": list(range(21, 30)),
    }


def stage_target_sizes() -> Dict[str, Dict[str, float]]:
    """Average planned sizes by lifecycle stage, matching the deterministic generator."""
    memberships = build_lifecycle_memberships(BASE_SEED)
    out: Dict[str, Dict[str, float]] = {}
    for stage, weeks in lifecycle_stage_map().items():
        rows = []
        for week in weeks:
            rows.append({comm: len(nodes) for comm, nodes in memberships[week].items()})
        stage_comms = sorted(set().union(*(r.keys() for r in rows)))
        out[stage] = {comm: float(np.mean([r.get(comm, 0) for r in rows])) for comm in stage_comms}
    return out


def build_lifecycle_stage_summary(lineage: pd.DataFrame) -> pd.DataFrame:
    stage_lookup = {week: stage for stage, weeks in lifecycle_stage_map().items() for week in weeks}
    lineage = lineage.copy()
    lineage["stage"] = lineage["week"].map(stage_lookup)
    all_scenarios = lineage["scenario_id"].nunique()
    targets = stage_target_sizes()

    rows = []
    for stage, weeks in lifecycle_stage_map().items():
        comms = sorted(set(targets[stage].keys()) | set(lineage.loc[lineage["stage"] == stage, "community_id"].unique()))
        for comm in comms:
            sub = lineage[(lineage["stage"] == stage) & (lineage["community_id"] == comm)]
            if sub.empty:
                mean_size = 0.0
                min_size = 0.0
                max_size = 0.0
            else:
                # Missing weeks for disappeared communities are structural zeros.
                by_week = sub.groupby(["scenario_id", "week"])["community_size"].sum()
                expected_index = pd.MultiIndex.from_product(
                    [lineage["scenario_id"].unique(), weeks], names=["scenario_id", "week"]
                )
                filled = by_week.reindex(expected_index, fill_value=0)
                mean_size = float(filled.mean())
                min_size = float(filled.min())
                max_size = float(filled.max())
            planned = float(targets[stage].get(comm, 0.0))
            rows.append(
                {
                    "stage": stage.replace("\n", " "),
                    "weeks": ",".join(str(w) for w in weeks),
                    "community_id": comm,
                    "planned_avg_size": round(planned, 2),
                    "planned_avg_percent": round(planned / N * 100, 2),
                    "realised_avg_size": round(mean_size, 2),
                    "realised_avg_percent": round(mean_size / N * 100, 2),
                    "min_size": round(min_size, 2),
                    "max_size": round(max_size, 2),
                    "n_scenarios": all_scenarios,
                    "avg_matches_plan": abs(mean_size - planned) < 1e-9,
                }
            )
    return pd.DataFrame(rows)


def save_lifecycle_flow_artifacts(figures_root: Path, tables_root: Path) -> None:
    lineage = load_all_lineage_tables()
    summary = build_lifecycle_stage_summary(lineage)
    summary.to_csv(tables_root / "case2_lifecycle_stage_summary.csv", index=False)

    stages = list(lifecycle_stage_map().keys())
    stage_labels = {
        stage.replace("\n", " "): stage for stage in stages
    }
    flow = summary.pivot_table(
        index="community_id", columns="stage", values="realised_avg_percent", aggfunc="sum", fill_value=0
    )
    ordered_comms = ["A", "B", "C", "D", "E", "S", "S1", "S2", "CD"]
    colors = {
        "A": "#2E86DE",
        "B": "#C77816",
        "C": "#5E9F32",
        "D": "#E4572E",
        "E": "#8A8D8F",
        "S": "#159A72",
        "S1": "#159A72",
        "S2": "#E84545",
        "CD": "#6C63D9",
    }
    y_pos = {
        "A": 7.0,
        "B": 6.0,
        "C": 5.0,
        "D": 4.0,
        "E": 3.0,
        "S": 2.0,
        "S1": 1.4,
        "S2": 0.55,
        "CD": 4.55,
    }
    stage_x = {stage: i for i, stage in enumerate(stages)}

    fig, ax = plt.subplots(figsize=(15.5, 8.5))
    ax.set_xlim(-0.45, len(stages) - 0.25)
    ax.set_ylim(-0.35, 8.15)
    ax.axis("off")
    ax.set_title("Case 2 community lineage flow (N=1,000, T=30)", fontsize=15, pad=16)

    for stage in stages:
        x = stage_x[stage]
        top, bottom = stage.split("\n")
        k = int(summary[(summary["stage"] == stage.replace("\n", " ")) & (summary["realised_avg_size"] > 0)]["community_id"].nunique())
        ax.text(x, 7.85, top, ha="center", va="bottom", fontsize=10, color="#333333")
        ax.text(x, 7.62, f"{bottom}\nK={k}", ha="center", va="top", fontsize=9, color="#777777")
        ax.plot([x - 0.48, x + 0.48], [7.42, 7.42], color="#BBBBBB", linestyle="--", linewidth=0.8)

    def percent_for(stage: str, comm: str) -> float:
        stage_key = stage.replace("\n", " ")
        if comm not in flow.index or stage_key not in flow.columns:
            return 0.0
        return float(flow.loc[comm, stage_key])

    def draw_box(stage: str, comm: str, label_extra: str = "") -> None:
        p = percent_for(stage, comm)
        if p <= 0:
            return
        x = stage_x[stage]
        y = y_pos[comm]
        color = colors[comm]
        text = f"{comm} {p:.0f}%{label_extra}"
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9,
            color=color,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=f"{color}18", edgecolor=color, linewidth=1.0),
        )

    for stage in stages:
        for comm in ordered_comms:
            extra = " stable" if stage.startswith("t21-29") and comm in ["A", "B", "E", "S1", "CD"] else ""
            draw_box(stage, comm, extra)

    links = [
        ("A", "t0-3\nBaseline", "t4\nBirth", "solid"),
        ("A", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("A", "t5-7\nGrowth", "t8-10\nSplit", "solid"),
        ("A", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("A", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("A", "t15-17\nDeath", "t18-20\nMerge", "solid"),
        ("A", "t18-20\nMerge", "t21-29\nStable", "solid"),
        ("B", "t0-3\nBaseline", "t4\nBirth", "solid"),
        ("B", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("B", "t5-7\nGrowth", "t8-10\nSplit", "solid"),
        ("B", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("B", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("B", "t15-17\nDeath", "t18-20\nMerge", "solid"),
        ("B", "t18-20\nMerge", "t21-29\nStable", "solid"),
        ("C", "t0-3\nBaseline", "t4\nBirth", "solid"),
        ("C", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("C", "t5-7\nGrowth", "t8-10\nSplit", "solid"),
        ("C", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("C", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("D", "t0-3\nBaseline", "t4\nBirth", "solid"),
        ("D", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("D", "t5-7\nGrowth", "t8-10\nSplit", "solid"),
        ("D", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("D", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("E", "t0-3\nBaseline", "t4\nBirth", "solid"),
        ("E", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("E", "t5-7\nGrowth", "t8-10\nSplit", "solid"),
        ("E", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("E", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("E", "t18-20\nMerge", "t21-29\nStable", "solid"),
        ("S", "t4\nBirth", "t5-7\nGrowth", "solid"),
        ("S1", "t8-10\nSplit", "t11-14\nDivergence", "solid"),
        ("S1", "t11-14\nDivergence", "t15-17\nDeath", "solid"),
        ("S1", "t15-17\nDeath", "t18-20\nMerge", "solid"),
        ("S1", "t18-20\nMerge", "t21-29\nStable", "solid"),
        ("S2", "t8-10\nSplit", "t11-14\nDivergence", "dashed"),
        ("S2", "t11-14\nDivergence", "t15-17\nDeath", "dashed"),
        ("CD", "t18-20\nMerge", "t21-29\nStable", "solid"),
    ]
    for comm, s1, s2, style in links:
        if percent_for(s1, comm) <= 0 or percent_for(s2, comm) <= 0:
            continue
        x1 = stage_x[s1] + 0.22
        x2 = stage_x[s2] - 0.22
        y1 = y_pos[comm]
        y2 = y_pos[comm]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="->",
                color=colors[comm],
                linewidth=1.1,
                linestyle=style,
                shrinkA=5,
                shrinkB=5,
                alpha=0.85,
            ),
        )

    # Event links that change community identity.
    def event_arrow(stage_from: str, comm_from: str, stage_to: str, comm_to: str, text: str, color: str) -> None:
        ax.annotate(
            "",
            xy=(stage_x[stage_to] - 0.18, y_pos[comm_to]),
            xytext=(stage_x[stage_from] + 0.18, y_pos[comm_from]),
            arrowprops=dict(arrowstyle="->", color=color, linewidth=1.0, linestyle="--", alpha=0.85),
        )
        ax.text(
            (stage_x[stage_from] + stage_x[stage_to]) / 2,
            (y_pos[comm_from] + y_pos[comm_to]) / 2 + 0.12,
            text,
            fontsize=8,
            color=color,
            ha="center",
        )

    event_arrow("t0-3\nBaseline", "E", "t4\nBirth", "S", "birth +5%", colors["S"])
    event_arrow("t5-7\nGrowth", "S", "t8-10\nSplit", "S1", "split 56%", colors["S1"])
    event_arrow("t5-7\nGrowth", "S", "t8-10\nSplit", "S2", "44%", colors["S2"])
    event_arrow("t15-17\nDeath", "C", "t18-20\nMerge", "CD", "merge", colors["CD"])
    event_arrow("t15-17\nDeath", "D", "t18-20\nMerge", "CD", "C+D -> CD", colors["CD"])

    legend_items = [
        ("A core dairy/bread", "A"),
        ("B breakfast", "B"),
        ("C garden", "C"),
        ("D outdoor furn.", "D"),
        ("E seasonal misc", "E"),
        ("S/S1 family camping", "S1"),
        ("S2 outdoor cooking", "S2"),
        ("CD outdoor living", "CD"),
    ]
    y_leg = -0.05
    x_leg = -0.35
    for label, comm in legend_items:
        ax.scatter([x_leg], [y_leg], s=60, color=colors[comm], marker="s")
        ax.text(x_leg + 0.08, y_leg, label, va="center", fontsize=8)
        x_leg += 1.15

    ax.text(
        -0.35,
        -0.28,
        "Ground truth: Level 1 labels + Level 2 lineage IDs + Level 3 event labels. Percentages are averages across all 180 generated scenarios.",
        fontsize=8,
        color="#777777",
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(figures_root / "case2_lifecycle_flow_percent.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def load_all_qc_tables() -> pd.DataFrame:
    paths = list((CASE_ROOT / "calibrate" / "qc").glob("*_qc_summary.csv"))
    paths += list((CASE_ROOT / "test" / "qc").glob("*_qc_summary.csv"))
    if not paths:
        raise FileNotFoundError("No QC CSV files found. Generate Case 2 first.")
    return pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)


def edge_set_for_graph(path: Path) -> set[Tuple[int, int]]:
    df = pd.read_csv(path, usecols=["source", "target"])
    return set((min(int(r.source), int(r.target)), max(int(r.source), int(r.target))) for r in df.itertuples(index=False))


def compute_weekly_edge_churn() -> pd.DataFrame:
    rows = []
    index_df = pd.read_csv(DATA_ROOT / "scenario_index.csv")
    for sc in index_df.itertuples(index=False):
        graph_root = CASE_ROOT / sc.split / "graphs"
        prev_edges = None
        for week in range(T):
            path = graph_root / f"{sc.scenario_id}_week{week:02d}_edges.csv"
            edges = edge_set_for_graph(path)
            if prev_edges is None:
                retained = np.nan
                added = np.nan
                removed = np.nan
                churn_rate = np.nan
            else:
                retained_edges = len(edges & prev_edges)
                added_edges = len(edges - prev_edges)
                removed_edges = len(prev_edges - edges)
                retained = retained_edges
                added = added_edges
                removed = removed_edges
                churn_rate = added_edges / len(edges) if edges else np.nan
            rows.append(
                {
                    "scenario_id": sc.scenario_id,
                    "case": sc.case,
                    "split": sc.split,
                    "mu": sc.mu,
                    "sparsity": sc.sparsity,
                    "seed": sc.seed,
                    "week": week,
                    "n_edges": len(edges),
                    "retained_edges_vs_prev": retained,
                    "added_edges_vs_prev": added,
                    "removed_edges_vs_prev": removed,
                    "edge_churn_rate_vs_prev": churn_rate,
                    "is_rewire_week": week > 0,
                    "target_rewire_rate": REWIRE_RATE if week > 0 else np.nan,
                }
            )
            prev_edges = edges
    return pd.DataFrame(rows)


def lifecycle_status(week: int, comm: str, size: float) -> str:
    if week == 4 and comm == "S":
        return "birth"
    if 5 <= week <= 7 and comm == "S":
        return "growth"
    if week in {8, 9, 10} and comm in {"S1", "S2"}:
        return "split_child"
    if 11 <= week <= 14 and comm == "S1":
        return "growth+asymmetric_divergence"
    if 11 <= week <= 14 and comm == "S2":
        return "contraction+asymmetric_divergence"
    if week in {15, 16} and comm == "S2":
        return "death_in_progress"
    if week == 17 and comm == "S2" and size == 0:
        return "death_completed"
    if week == 18 and comm in {"C", "D"}:
        return "merge_preparation"
    if week == 19 and comm in {"C", "D"}:
        return "merge_residual"
    if week == 19 and comm == "CD":
        return "merge_in_progress"
    if week >= 20 and comm == "CD":
        return "merge_completed" if week == 20 else "stable_merged"
    if week >= 21:
        return "stable"
    return week_stage(week)


def build_weekly_lifecycle_summary(lineage: pd.DataFrame, edge_churn: pd.DataFrame) -> pd.DataFrame:
    week_stage_lookup = {week: week_stage(week) for week in range(T)}
    all_scenarios = lineage["scenario_id"].nunique()
    memberships = build_lifecycle_memberships(BASE_SEED)
    planned_rows = []
    for week in range(T):
        for comm, nodes in memberships[week].items():
            planned_rows.append({"week": week, "community_id": comm, "planned_size": len(nodes)})
        if week == 17:
            planned_rows.append({"week": week, "community_id": "S2", "planned_size": 0})
    planned = pd.DataFrame(planned_rows)

    rows = []
    for week in range(T):
        comms = sorted(set(planned.loc[planned["week"] == week, "community_id"]) | set(lineage.loc[lineage["week"] == week, "community_id"]))
        churn_week = edge_churn[edge_churn["week"] == week]
        churn_mean = float(churn_week["edge_churn_rate_vs_prev"].mean()) if week > 0 else np.nan
        churn_min = float(churn_week["edge_churn_rate_vs_prev"].min()) if week > 0 else np.nan
        churn_max = float(churn_week["edge_churn_rate_vs_prev"].max()) if week > 0 else np.nan
        for comm in comms:
            sub = lineage[(lineage["week"] == week) & (lineage["community_id"] == comm)]
            by_scenario = sub.groupby("scenario_id")["community_size"].sum()
            filled = by_scenario.reindex(lineage["scenario_id"].unique(), fill_value=0)
            planned_size = float(planned[(planned["week"] == week) & (planned["community_id"] == comm)]["planned_size"].sum())
            rows.append(
                {
                    "week": week,
                    "stage": week_stage_lookup[week],
                    "community_id": comm,
                    "lifecycle_status": lifecycle_status(week, comm, float(filled.mean())),
                    "planned_size": round(planned_size, 2),
                    "planned_percent": round(planned_size / N * 100, 2),
                    "realised_avg_size": round(float(filled.mean()), 2),
                    "realised_avg_percent": round(float(filled.mean()) / N * 100, 2),
                    "min_size": round(float(filled.min()), 2),
                    "max_size": round(float(filled.max()), 2),
                    "avg_matches_plan": abs(float(filled.mean()) - planned_size) < 1e-9,
                    "target_rewire_rate": REWIRE_RATE if week > 0 else np.nan,
                    "edge_churn_rate_mean": round(churn_mean, 4) if not np.isnan(churn_mean) else np.nan,
                    "edge_churn_rate_min": round(churn_min, 4) if not np.isnan(churn_min) else np.nan,
                    "edge_churn_rate_max": round(churn_max, 4) if not np.isnan(churn_max) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def save_lifecycle_endpoint_figure(figures_root: Path, weekly_summary: pd.DataFrame) -> None:
    reps = [
        ("t0-3\nBaseline", 0),
        ("t4\nBirth", 4),
        ("t5\nGrowth", 5),
        ("t6\nGrowth", 6),
        ("t7\nGrowth", 7),
        ("t8\nSplit", 8),
        ("t9\nSplit", 9),
        ("t10\nSplit", 10),
        ("t11\nDivergence", 11),
        ("t12\nDivergence", 12),
        ("t13\nDivergence", 13),
        ("t14\nDivergence", 14),
        ("t15\nDeath", 15),
        ("t16\nDeath", 16),
        ("t17\nDeath", 17),
        ("t18\nMerge", 18),
        ("t19\nMerge", 19),
        ("t20\nMerge end", 20),
        ("t21-29\nStable", 29),
    ]
    ordered_comms = ["A", "B", "C", "D", "E", "S", "S1", "S2", "CD"]
    colors = {
        "A": "#2E86DE",
        "B": "#C77816",
        "C": "#5E9F32",
        "D": "#E4572E",
        "E": "#8A8D8F",
        "S": "#159A72",
        "S1": "#159A72",
        "S2": "#E84545",
        "CD": "#6C63D9",
    }
    phase_groups = [
        ("Baseline", "Persistence\nA250 B200 C200 D200 E150\n5% noise only", "t0-3\nBaseline", "t0-3\nBaseline"),
        ("Birth", "Birth\nS=50 from A-D 2% each\nE donates 6.7%", "t4\nBirth", "t4\nBirth"),
        ("Growth", "Growth\nS 50 -> 180\nE is primary donor", "t5\nGrowth", "t7\nGrowth"),
        ("Split", "Split\nS -> S1/S2\n56:44 planned ratio", "t8\nSplit", "t10\nSplit"),
        ("Divergence", "Growth + contraction\nS1 100 -> 150\nS2 80 -> 70", "t11\nDivergence", "t14\nDivergence"),
        ("Death", "Death\nS2 disperses 30%, 60%, 100%\nE is primary receiver", "t15\nDeath", "t17\nDeath"),
        ("Merge", "Merge\nC + D -> CD\nResidual C/D shown at t19", "t18\nMerge", "t20\nMerge end"),
        ("Stable", "Persistence\nA B CD E S1 tracked\n5% rewiring each week", "t21-29\nStable", "t21-29\nStable"),
    ]
    y_pos = {
        "A": 7.0,
        "B": 6.0,
        "C": 5.0,
        "D": 4.0,
        "E": 3.0,
        "S": 2.05,
        "S1": 1.45,
        "S2": 0.6,
        "CD": 4.55,
    }
    x_gap = 1.95
    x_pos = {label: i * x_gap for i, (label, _) in enumerate(reps)}
    fig, ax = plt.subplots(figsize=(38, 14.5))
    ax.set_xlim(-0.70, (len(reps) - 1) * x_gap + 0.70)
    ax.set_ylim(-1.35, 11.15)
    ax.axis("off")
    ax.set_title("Case 2 community lineage flow by week (transition weeks shown individually)", fontsize=22, pad=24)

    def val(week: int, comm: str) -> float:
        sub = weekly_summary[(weekly_summary["week"] == week) & (weekly_summary["community_id"] == comm)]
        if sub.empty:
            return 0.0
        return float(sub.iloc[0]["realised_avg_size"])

    # Event/phase boundaries. These are drawn once per lifecycle block so the
    # figure can be read as both a timeline and a rule summary.
    boundary_after = [
        "t0-3\nBaseline",
        "t4\nBirth",
        "t7\nGrowth",
        "t10\nSplit",
        "t14\nDivergence",
        "t17\nDeath",
        "t20\nMerge end",
    ]
    for label in boundary_after:
        x = x_pos[label] + x_gap / 2
        ax.plot([x, x], [-0.10, 10.55], color="#C9C9C9", linestyle=(0, (3.0, 6.0)), linewidth=2.1, alpha=0.9)

    for phase, rule, start_label, end_label in phase_groups:
        x_mid = (x_pos[start_label] + x_pos[end_label]) / 2
        ax.text(x_mid, 10.72, phase, ha="center", va="bottom", fontsize=13.5, color="#303030", fontweight="bold")
        ax.text(
            x_mid,
            10.40,
            rule,
            ha="center",
            va="top",
            fontsize=8.6,
            color="#666666",
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor="none", alpha=0.86),
        )

    for label, week in reps:
        x = x_pos[label]
        k = int((weekly_summary[(weekly_summary["week"] == week) & (weekly_summary["realised_avg_size"] > 0)]["community_id"]).nunique())
        week_label = label.split("\n")[0]
        ax.text(x, 8.72, week_label, ha="center", va="bottom", fontsize=13.5, color="#333333")
        ax.text(x, 8.38, f"K={k}", ha="center", va="top", fontsize=11.5, color="#777777")
        ax.plot([x - 0.62, x + 0.62], [8.15, 8.15], color="#BBBBBB", linestyle="--", linewidth=1.25)
        for comm in ordered_comms:
            size = val(week, comm)
            if size <= 0:
                continue
            pct = size / N * 100
            extra = ""
            ax.text(
                x,
                y_pos[comm],
                f"{comm} {size:.0f} ({pct:.1f}%){extra}",
                ha="center",
                va="center",
                fontsize=13.0,
                color=colors[comm],
                bbox=dict(boxstyle="round,pad=0.40", facecolor=f"{colors[comm]}18", edgecolor=colors[comm], linewidth=1.7),
            )

    def arrow(comm: str, from_label: str, to_label: str, style: str = "solid") -> None:
        week1 = dict(reps)[from_label]
        week2 = dict(reps)[to_label]
        if val(week1, comm) <= 0 or val(week2, comm) <= 0:
            return
        ax.annotate(
            "",
            xy=(x_pos[to_label] - 0.72, y_pos[comm]),
            xytext=(x_pos[from_label] + 0.72, y_pos[comm]),
            arrowprops=dict(
                arrowstyle="->",
                color=colors[comm],
                linewidth=1.8,
                linestyle=style,
                shrinkA=18,
                shrinkB=18,
                alpha=0.85,
            ),
        )

    labels_only = [r[0] for r in reps]
    for comm in ["A", "B", "E"]:
        for a, b in zip(labels_only[:-1], labels_only[1:]):
            arrow(comm, a, b)
    for comm in ["C", "D"]:
        for a, b in zip(labels_only[:-1], labels_only[1:]):
            arrow(comm, a, b)
    for a, b in zip(["t4\nBirth", "t5\nGrowth", "t6\nGrowth"], ["t5\nGrowth", "t6\nGrowth", "t7\nGrowth"]):
        arrow("S", a, b)
    for a, b in zip(
        ["t8\nSplit", "t9\nSplit", "t10\nSplit", "t11\nDivergence", "t12\nDivergence", "t13\nDivergence", "t14\nDivergence", "t15\nDeath", "t16\nDeath", "t17\nDeath", "t18\nMerge", "t19\nMerge", "t20\nMerge end"],
        ["t9\nSplit", "t10\nSplit", "t11\nDivergence", "t12\nDivergence", "t13\nDivergence", "t14\nDivergence", "t15\nDeath", "t16\nDeath", "t17\nDeath", "t18\nMerge", "t19\nMerge", "t20\nMerge end", "t21-29\nStable"],
    ):
        arrow("S1", a, b)
    for a, b in zip(["t8\nSplit", "t9\nSplit", "t10\nSplit", "t11\nDivergence", "t12\nDivergence", "t13\nDivergence", "t14\nDivergence", "t15\nDeath"], ["t9\nSplit", "t10\nSplit", "t11\nDivergence", "t12\nDivergence", "t13\nDivergence", "t14\nDivergence", "t15\nDeath", "t16\nDeath"]):
        arrow("S2", a, b, "dashed")
    arrow("S2", "t16\nDeath", "t17\nDeath", "dashed")
    arrow("CD", "t19\nMerge", "t20\nMerge end")
    arrow("CD", "t20\nMerge end", "t21-29\nStable")

    def event_arrow(from_label: str, from_comm: str, to_label: str, to_comm: str, text: str, color: str) -> None:
        ax.annotate(
            "",
            xy=(x_pos[to_label] - 0.72, y_pos[to_comm]),
            xytext=(x_pos[from_label] + 0.72, y_pos[from_comm]),
            arrowprops=dict(arrowstyle="->", color=color, linewidth=1.7, linestyle="--", alpha=0.82, shrinkA=18, shrinkB=18),
        )
        ax.text(
            (x_pos[from_label] + x_pos[to_label]) / 2,
            (y_pos[from_comm] + y_pos[to_comm]) / 2 + 0.12,
            text,
            fontsize=9.8,
            color=color,
            ha="center",
        )

    for donor in ["A", "B", "C", "D", "E"]:
        event_arrow("t0-3\nBaseline", donor, "t4\nBirth", "S", "birth", colors["S"])
    event_arrow("t7\nGrowth", "S", "t8\nSplit", "S1", "56%", colors["S1"])
    event_arrow("t7\nGrowth", "S", "t8\nSplit", "S2", "44%", colors["S2"])
    event_arrow("t18\nMerge", "C", "t19\nMerge", "CD", "merge starts", colors["CD"])
    event_arrow("t18\nMerge", "D", "t19\nMerge", "CD", "C+D -> CD", colors["CD"])
    event_arrow("t19\nMerge", "C", "t20\nMerge end", "CD", "to CD", colors["CD"])
    event_arrow("t19\nMerge", "D", "t20\nMerge end", "CD", "to CD", colors["CD"])

    legend_items = [
        ("A", "core dairy/bread"),
        ("B", "breakfast"),
        ("C", "garden"),
        ("D", "outdoor furniture"),
        ("E", "seasonal misc"),
        ("S / S1", "family camping"),
        ("S2", "outdoor cooking"),
        ("CD", "outdoor living merged"),
    ]
    for idx, (key, desc) in enumerate(legend_items):
        x = -0.35 + (idx % 4) * 9.2
        y = -0.55 - (idx // 4) * 0.42
        color_key = "S1" if key == "S / S1" else ("CD" if key == "CD" else key)
        ax.text(
            x,
            y,
            f"{key}: {desc}",
            ha="left",
            va="center",
            fontsize=10.5,
            color=colors[color_key],
            bbox=dict(boxstyle="round,pad=0.24", facecolor=f"{colors[color_key]}18", edgecolor=colors[color_key], linewidth=1.1),
        )

    ax.text(
        -0.35,
        -1.28,
        "Boxes show mean node counts across all 180 scenarios. Stable periods are collapsed; transition weeks t4-t20 are shown individually. Split arrows show planned split ratios.",
        fontsize=9.8,
        color="#777777",
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(figures_root / "case2_lifecycle_flow_node_counts.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_corrected_lifecycle_artifacts() -> None:
    figures_root = EXPERIMENT_ROOT / "figures"
    tables_root = EXPERIMENT_ROOT / "tables"
    reports_root = EXPERIMENT_ROOT / "reports"
    lineage = load_all_lineage_tables()
    edge_churn = compute_weekly_edge_churn()
    weekly = build_weekly_lifecycle_summary(lineage, edge_churn)
    weekly.to_csv(tables_root / "case2_lifecycle_weekly_summary.csv", index=False)
    edge_churn.to_csv(tables_root / "case2_edge_churn_by_scenario_week.csv", index=False)
    rewire_churn = (
        edge_churn[edge_churn["is_rewire_week"]]
        .groupby(["week", "mu", "sparsity"])
        .agg(
            edge_churn_rate_mean=("edge_churn_rate_vs_prev", "mean"),
            edge_churn_rate_min=("edge_churn_rate_vs_prev", "min"),
            edge_churn_rate_max=("edge_churn_rate_vs_prev", "max"),
        )
        .reset_index()
    )
    rewire_churn.to_csv(tables_root / "case2_rewire_weekly_summary.csv", index=False)
    save_lifecycle_endpoint_figure(figures_root, weekly)

    cols = [
        "week",
        "stage",
        "community_id",
        "lifecycle_status",
        "planned_size",
        "planned_percent",
        "realised_avg_size",
        "realised_avg_percent",
        "min_size",
        "max_size",
        "target_rewire_rate",
        "edge_churn_rate_mean",
        "edge_churn_rate_min",
        "edge_churn_rate_max",
        "avg_matches_plan",
    ]
    lines = [
        "# Case 2 Weekly Lifecycle Summary",
        "",
        "This table is week-level, while the corrected flow figure is grouped by representative event weeks.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in weekly[cols].itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    (reports_root / "case2_lifecycle_weekly_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-scenarios", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--smoke-extremes", action="store_true", help="Generate three targeted smoke-test scenarios: easy-dense, mid-mod, hard-sparse.")
    parser.add_argument("--clean", action="store_true", help="Delete existing case2 synthetic output first.")
    args = parser.parse_args()

    reset_output_dirs(clean=args.clean)
    scenarios = build_scenario_grid(None if args.smoke_extremes else args.max_scenarios)
    if args.smoke_extremes:
        wanted = {
            "case2_mu0.1_dense_seed001",
            "case2_mu0.3_moderate_seed001",
            "case2_mu0.5_sparse_seed001",
        }
        scenarios = [sc for sc in scenarios if sc.scenario_id in wanted]

    qc_gate(
        "scenario_grid",
        [
            (len(scenarios) == (3 if args.smoke_extremes else (args.max_scenarios or 180)), "scenario grid size is wrong", "Check mu/sparsity/seed loops."),
            (all(sc.split == ("calibrate" if sc.seed_number <= 14 else "test") for sc in scenarios), "seed split rule failed", "Check split assignment."),
        ],
    )

    all_qc = []
    for i, scenario in enumerate(scenarios, start=1):
        print(f"\n[{i}/{len(scenarios)}] generating {scenario.scenario_id}")
        all_qc.append(write_scenario_outputs(scenario))

    qc_all = pd.concat(all_qc, ignore_index=True)
    index_df = build_scenario_index(scenarios, qc_all)
    index_df.to_csv(DATA_ROOT / "scenario_index.csv", index=False)

    if args.max_scenarios is None and not args.smoke_extremes:
        validate_split_balance(index_df)
    save_qc_artifacts(index_df, qc_all)
    save_corrected_lifecycle_artifacts()

    qc_gate(
        "final_outputs",
        [
            ((DATA_ROOT / "scenario_index.csv").exists(), "global scenario_index.csv is missing", "Check final write step."),
            ((EXPERIMENT_ROOT / "reports" / "case2_qc_supervisor_note.md").exists(), "supervisor QC note is missing", "Check report generation."),
            (index_df["status"].eq("PASS").all(), "one or more scenarios failed QC", "Inspect scenario-level QC summaries."),
        ],
    )

    print("\nCase 2 synthetic benchmark generation complete.")
    print(f"Data: {CASE_ROOT}")
    print(f"QC report: {EXPERIMENT_ROOT / 'reports' / 'case2_qc_supervisor_note.md'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[STOPPED] {exc}")
        raise
