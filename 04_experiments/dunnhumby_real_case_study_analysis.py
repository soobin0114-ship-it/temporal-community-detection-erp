#!/usr/bin/env python3
"""Collect the final Dunnhumby dSBM case study after Q-boundary resolution.

This is descriptive real-data analysis.  There is no planted truth, so the
output deliberately contains no Event-F1, precision, recall, or accuracy.
The common C3-C6 evaluator is reused for lineage assignment and *candidate*
extraction with the real-data constants TAU_EVENT=0.30 and MIN_EVENT_SIZE=3.
Product hierarchy fields are interpretation anchors only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict, deque
from pathlib import Path

import pandas as pd

import phase2_step06_pilot5_v9_gate_FF as evaluator


SCENARIO_ID = "real_retail_250"
N_NODES = 250
T_WEEKS = 117
TAU_EVENT = 0.30
MIN_EVENT_SIZE = 3
SEASONAL_SHOP_WEEKS = {200643, 200644, 200743, 200744}

GRAPH_DIR = Path(
    os.environ.get("ERP_REAL_GRAPH_DIR", "01_data/real/real_retail_250_graphs")
)
WEEK_SUMMARY = GRAPH_DIR / f"{SCENARIO_ID}_week_summary.csv"
NODE_MAP = GRAPH_DIR / f"{SCENARIO_ID}_node_map.csv"
HIERARCHY = GRAPH_DIR / f"{SCENARIO_ID}_product_hierarchy.csv"
FINAL_ROOT = Path("03_experiments/phase2_dsbm_real_production")
FINAL_REPORT = FINAL_ROOT / "reports/dsbm_real_final_selection_report.json"
FINAL_CURVE = FINAL_ROOT / "tables/dsbm_real_final_icl_curve.csv"
FINAL_SELECTED = FINAL_ROOT / "tables/dsbm_real_final_selected_Q.csv"

OUT_ROOT = Path("04_reports/dunnhumby_real_case_study")
TABLE_DIR = OUT_ROOT / "tables"
FIGURE_DIR = OUT_ROOT / "figures"
REPORT_DIR = OUT_ROOT / "reports"


def ensure_dirs() -> None:
    for path in (TABLE_DIR, FIGURE_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_final_contract() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if not FINAL_REPORT.exists():
        raise FileNotFoundError(
            f"Run dsbm_real_production_control.py collect-final first: {FINAL_REPORT}"
        )
    report = json.loads(FINAL_REPORT.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError("Final ICL selection report is not PASS")
    if not report.get("interpretation_permitted_now", False):
        raise RuntimeError("Boundary decision is unresolved; interpretation is prohibited")
    curve = pd.read_csv(FINAL_CURVE)
    selected = pd.read_csv(FINAL_SELECTED)
    if len(selected) != 5:
        raise RuntimeError(f"Expected five selected sequences, found {len(selected)}")
    if selected["external_run_id"].astype(int).tolist() != [1, 2, 3, 4, 5]:
        raise RuntimeError("Selected sequences are not external_run_id 1..5")
    return report, curve, selected


def read_hierarchy() -> pd.DataFrame:
    path = HIERARCHY if HIERARCHY.exists() else NODE_MAP
    frame = pd.read_csv(path)
    required = {
        "node_id",
        "PROD_CODE_10",
        "PROD_CODE_20",
        "PROD_CODE_30",
        "PROD_CODE_40",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Hierarchy table missing columns: {sorted(missing)}")
    frame["node_id"] = frame["node_id"].astype(int)
    if sorted(frame["node_id"].tolist()) != list(range(N_NODES)):
        raise RuntimeError("Hierarchy node_id must be exactly 0..249")
    counts = {
        "PROD_CODE_30": int(frame["PROD_CODE_30"].astype(str).nunique()),
        "PROD_CODE_40": int(frame["PROD_CODE_40"].astype(str).nunique()),
    }
    if counts != {"PROD_CODE_30": 31, "PROD_CODE_40": 9}:
        raise RuntimeError(f"Frozen hierarchy anchor counts changed: {counts}")
    return frame.sort_values("node_id").reset_index(drop=True)


def load_membership(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    week_cols = [f"week_{week:02d}" for week in range(T_WEEKS)]
    if len(frame) != N_NODES or not set(week_cols).issubset(frame.columns):
        raise RuntimeError(f"Invalid membership dimensions: {path}")
    frame["node_id"] = frame["node_id"].astype(int)
    if frame["node_id"].tolist() != list(range(N_NODES)):
        raise RuntimeError(f"Membership node order is not 0..249: {path}")
    values = frame[week_cols].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or int(values.min().min()) < 1:
        raise RuntimeError(f"Invalid membership labels: {path}")
    frame[week_cols] = values.astype(int)
    return frame


def communities_from_membership(frame: pd.DataFrame) -> list[dict[str, set[int]]]:
    out = []
    for week in range(T_WEEKS):
        col = f"week_{week:02d}"
        groups: dict[str, set[int]] = defaultdict(set)
        for node, label in zip(frame["node_id"], frame[col]):
            groups[str(int(label))].add(int(node))
        out.append(dict(sorted(groups.items(), key=lambda item: int(item[0]))))
    return out


def dominant(values: list[str]) -> tuple[str, float]:
    if not values:
        return "", math.nan
    counts = Counter(str(value) for value in values)
    value, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return value, count / len(values)


def anchor_summary(nodes: set[int], hierarchy: pd.DataFrame) -> dict:
    if not nodes:
        return {
            "participant_node_count": 0,
            "dominant_PROD_CODE_20": "",
            "dominant_PROD_CODE_20_share": math.nan,
            "dominant_PROD_CODE_30": "",
            "dominant_PROD_CODE_30_share": math.nan,
            "dominant_PROD_CODE_40": "",
            "dominant_PROD_CODE_40_share": math.nan,
            "top_PROD_CODE_10": "",
        }
    sub = hierarchy[hierarchy["node_id"].isin(sorted(nodes))].copy()
    result = {"participant_node_count": len(nodes)}
    for level in ("PROD_CODE_20", "PROD_CODE_30", "PROD_CODE_40"):
        value, share = dominant(sub[level].astype(str).tolist())
        result[f"dominant_{level}"] = value
        result[f"dominant_{level}_share"] = share
    count_col = (
        "transaction_row_count"
        if "transaction_row_count" in sub.columns
        else None
    )
    if count_col:
        top = sub.sort_values(
            [count_col, "PROD_CODE_10"], ascending=[False, True]
        ).head(5)
    else:
        top = sub.sort_values("PROD_CODE_10").head(5)
    result["top_PROD_CODE_10"] = "|".join(top["PROD_CODE_10"].astype(str))
    return result


def normalise_shop_week(value) -> int:
    text = str(value).strip()
    if not text:
        return -1
    return int(float(text))


def load_week_metadata() -> pd.DataFrame:
    frame = pd.read_csv(WEEK_SUMMARY)
    if len(frame) != T_WEEKS:
        raise RuntimeError(f"Expected 117 week-summary rows, found {len(frame)}")
    frame["week_index"] = frame["week_index"].astype(int)
    frame["shop_week_int"] = frame["shop_week"].map(normalise_shop_week)
    if frame["week_index"].tolist() != list(range(T_WEEKS)):
        raise RuntimeError("week_summary week_index is not exactly 0..116")
    return frame


def graph_diagnostics(week_meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    previous_edges: set[tuple[int, int]] | None = None
    for week in range(T_WEEKS):
        path = GRAPH_DIR / f"{SCENARIO_ID}_week{week:02d}_edges.csv"
        edges = pd.read_csv(path)
        required = {"source", "target", "weight"}
        if not required.issubset(edges.columns):
            raise RuntimeError(f"Missing graph columns in {path}")
        sources = edges["source"].astype(int).tolist()
        targets = edges["target"].astype(int).tolist()
        weights = pd.to_numeric(edges["weight"], errors="raise").astype(float)
        pairs = {
            (min(source, target), max(source, target))
            for source, target in zip(sources, targets)
        }
        degrees = [0] * N_NODES
        adjacency = [set() for _ in range(N_NODES)]
        for source, target in pairs:
            degrees[source] += 1
            degrees[target] += 1
            adjacency[source].add(target)
            adjacency[target].add(source)
        lcc = largest_component_size(adjacency)
        persistence = math.nan
        if previous_edges is not None:
            union = pairs | previous_edges
            persistence = len(pairs & previous_edges) / len(union) if union else 1.0
        shop_week = int(
            week_meta.loc[week_meta["week_index"].eq(week), "shop_week_int"].iloc[0]
        )
        rows.append(
            {
                "week_index": week,
                "shop_week": shop_week,
                "n_edges": len(pairs),
                "density": 2 * len(pairs) / (N_NODES * (N_NODES - 1)),
                "mean_positive_edge_weight": float(weights.mean()),
                "median_positive_edge_weight": float(weights.median()),
                "mean_degree": statistics.fmean(degrees),
                "median_degree": statistics.median(degrees),
                "lcc_ratio": lcc / N_NODES,
                "n_isolates": sum(degree == 0 for degree in degrees),
                "edge_persistence_jaccard": persistence,
                "seasonal_outlier_week": shop_week in SEASONAL_SHOP_WEEKS,
            }
        )
        previous_edges = pairs
    return pd.DataFrame(rows)


def largest_component_size(adjacency: list[set[int]]) -> int:
    seen: set[int] = set()
    best = 0
    for start in range(len(adjacency)):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        size = 0
        while queue:
            node = queue.popleft()
            size += 1
            for neighbour in adjacency[node]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        best = max(best, size)
    return best


def community_and_node_tables(
    run: int,
    membership: pd.DataFrame,
    communities: list[dict[str, set[int]]],
    hierarchy: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    node_rows = []
    community_rows = []
    hierarchy_by_node = hierarchy.set_index("node_id")
    for week, groups in enumerate(communities):
        edges = pd.read_csv(
            GRAPH_DIR / f"{SCENARIO_ID}_week{week:02d}_edges.csv"
        )
        labels = {
            int(node): str(int(label))
            for node, label in zip(
                membership["node_id"], membership[f"week_{week:02d}"]
            )
        }
        stats = {
            community: {
                "internal_edges": 0,
                "external_edges": 0,
                "internal_weight": 0.0,
                "external_weight": 0.0,
            }
            for community in groups
        }
        for edge in edges.itertuples(index=False):
            source, target, weight = int(edge.source), int(edge.target), float(edge.weight)
            source_c, target_c = labels[source], labels[target]
            if source_c == target_c:
                stats[source_c]["internal_edges"] += 1
                stats[source_c]["internal_weight"] += weight
            else:
                for community in (source_c, target_c):
                    stats[community]["external_edges"] += 1
                    stats[community]["external_weight"] += weight
        for node, community in labels.items():
            row = hierarchy_by_node.loc[node]
            node_rows.append(
                {
                    "scenario_id": SCENARIO_ID,
                    "representation": "weighted",
                    "method": "dsbm",
                    "method_variant": "dsbm_icl",
                    "external_run_id": run,
                    "week": week,
                    "node_id": node,
                    "community_id": community,
                    "PROD_CODE_10": row["PROD_CODE_10"],
                    "PROD_CODE_20": row["PROD_CODE_20"],
                    "PROD_CODE_30": row["PROD_CODE_30"],
                    "PROD_CODE_40": row["PROD_CODE_40"],
                }
            )
        for community, nodes in groups.items():
            anchors = anchor_summary(nodes, hierarchy)
            community_rows.append(
                {
                    "scenario_id": SCENARIO_ID,
                    "representation": "weighted",
                    "method": "dsbm",
                    "method_variant": "dsbm_icl",
                    "external_run_id": run,
                    "week": week,
                    "community_id": community,
                    "community_size": len(nodes),
                    **stats[community],
                    **anchors,
                }
            )
    return pd.DataFrame(node_rows), pd.DataFrame(community_rows)


def lineage_node_lookup(
    communities: list[dict[str, set[int]]], lineages: pd.DataFrame
) -> dict[tuple[str, int], set[int]]:
    return {
        (str(row.predicted_lineage_id), int(row.week)): set(
            communities[int(row.week)][str(row.community_id)]
        )
        for row in lineages.itertuples(index=False)
    }


def transition_table(
    run: int, matches: pd.DataFrame, lineages: pd.DataFrame
) -> pd.DataFrame:
    if matches.empty:
        return matches
    frame = matches.copy()
    frame["parent_retention"] = (
        frame["intersection_size"] / frame["parent_size"]
    )
    frame["child_origin_share"] = (
        frame["intersection_size"] / frame["child_size"]
    )
    lin = {
        (int(row.week), str(row.community_id)): str(row.predicted_lineage_id)
        for row in lineages.itertuples(index=False)
    }
    frame["parent_lineage_id"] = [
        lin.get((int(row.week_from), str(row.parent_community)), "")
        for row in frame.itertuples(index=False)
    ]
    frame["child_lineage_id"] = [
        lin.get((int(row.week_to), str(row.child_community)), "")
        for row in frame.itertuples(index=False)
    ]
    frame["complex_many_to_many"] = frame["component_type"].eq(
        "complex_many_to_many"
    )
    frame.insert(0, "external_run_id", run)
    frame.insert(0, "method_variant", "dsbm_icl")
    frame.insert(0, "method", "dsbm")
    frame.insert(0, "representation", "weighted")
    frame.insert(0, "scenario_id", SCENARIO_ID)
    return frame


def evidence_for_candidate(candidate, matches: pd.DataFrame) -> float:
    event_type = str(candidate.event_type)
    week = int(candidate.transition_week)
    trans = matches[
        matches["week_from"].astype(int).eq(week)
        & matches["valid_match"].astype(bool)
    ]
    values = []
    if event_type == "split":
        parent = str(candidate.parent_communities)
        children = set(str(candidate.child_communities).split("|"))
        values = trans[
            trans["parent_community"].astype(str).eq(parent)
            & trans["child_community"].astype(str).isin(children)
        ]["jaccard"].astype(float).tolist()
    elif event_type == "merge":
        child = str(candidate.child_communities)
        parents = set(str(candidate.parent_communities).split("|"))
        values = trans[
            trans["child_community"].astype(str).eq(child)
            & trans["parent_community"].astype(str).isin(parents)
        ]["jaccard"].astype(float).tolist()
    return min(values) if values else math.nan


def episode_tables(
    run: int,
    result: dict,
    communities: list[dict[str, set[int]]],
    hierarchy: pd.DataFrame,
    week_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches = result["matches"]
    lineages = result["lineages"]
    candidates = result["candidates"].copy()
    episodes = result["episodes"].copy()
    lineage_nodes = lineage_node_lookup(communities, lineages)
    if not candidates.empty:
        candidates["canonical_direction"] = candidates.apply(
            evaluator.canonical_direction, axis=1
        )
        candidates["evidence_jaccard"] = [
            evidence_for_candidate(row, matches)
            for row in candidates.itertuples(index=False)
        ]
    candidate_rows = []
    for index, row in candidates.iterrows():
        record = row.to_dict()
        involved = set(record.pop("involved_nodes", frozenset()))
        record.update(anchor_summary(involved, hierarchy))
        record.update(
            {
                "scenario_id": SCENARIO_ID,
                "representation": "weighted",
                "method": "dsbm",
                "method_variant": "dsbm_icl",
                "external_run_id": run,
                "candidate_id": f"R{run}_C{index + 1:04d}",
            }
        )
        candidate_rows.append(record)

    episode_rows = []
    node_rows = []
    for index, episode in episodes.iterrows():
        event_type = str(episode["event_type"])
        direction = str(episode["canonical_direction"])
        start = int(episode["start_week"])
        end = int(episode["end_week"])
        relevant = candidates[
            candidates["event_type"].astype(str).eq(event_type)
            & candidates["canonical_direction"].astype(str).eq(direction)
            & candidates["transition_week"].astype(int).between(start, end)
        ]
        participants: set[int] = set()
        for nodes in relevant.get("involved_nodes", pd.Series(dtype=object)):
            participants |= set(nodes)
        focal = str(episode["focal_lineage_id"])
        for week in range(start, min(T_WEEKS - 1, end + 1) + 1):
            participants |= lineage_nodes.get((focal, week), set())
        event_id = f"R{run}_E{index + 1:04d}"
        shop_weeks = [
            int(
                week_meta.loc[
                    week_meta["week_index"].eq(week), "shop_week_int"
                ].iloc[0]
            )
            for week in range(start, min(T_WEEKS - 1, end + 1) + 1)
        ]
        evidence_values = pd.to_numeric(
            relevant.get("evidence_jaccard", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        frac_values = pd.to_numeric(
            relevant.get("frac", pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        record = {
            "scenario_id": SCENARIO_ID,
            "representation": "weighted",
            "method": "dsbm",
            "method_variant": "dsbm_icl",
            "external_run_id": run,
            "episode_id": event_id,
            "event_type": event_type,
            "start_week": start,
            "end_week": end,
            "onset_week": start,
            "canonical_direction": direction,
            "focal_lineage_id": focal,
            "evidence_jaccard_min": (
                float(evidence_values.min()) if len(evidence_values) else math.nan
            ),
            "cumulative_size_change_max": (
                float(frac_values.max()) if len(frac_values) else math.nan
            ),
            "seasonal_window_overlap": any(
                week in SEASONAL_SHOP_WEEKS for week in shop_weeks
            ),
            "shop_weeks_in_window": "|".join(map(str, shop_weeks)),
            "tau_event_used": TAU_EVENT,
            "min_event_size_used": MIN_EVENT_SIZE,
            "candidate_not_ground_truth_detection": True,
            **anchor_summary(participants, hierarchy),
        }
        episode_rows.append(record)
        for node in sorted(participants):
            node_rows.append(
                {
                    "scenario_id": SCENARIO_ID,
                    "method_variant": "dsbm_icl",
                    "external_run_id": run,
                    "episode_id": event_id,
                    "node_id": node,
                    "node_role": "participant",
                    "week_role": "interval_union",
                }
            )
    return (
        pd.DataFrame(candidate_rows),
        pd.DataFrame(episode_rows),
        pd.DataFrame(node_rows),
    )


def add_repeat_support(episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return episodes
    frame = episodes.copy()
    support = []
    for row in frame.itertuples(index=False):
        candidates = frame[
            frame["event_type"].eq(row.event_type)
            & frame["start_week"].sub(int(row.start_week)).abs().le(1)
            & frame["dominant_PROD_CODE_30"].astype(str).eq(
                str(row.dominant_PROD_CODE_30)
            )
        ]
        n_runs = int(candidates["external_run_id"].nunique())
        support.append(n_runs)
    frame["repeat_support_count"] = support
    frame["confidence_level_descriptive"] = [
        "HIGH_5_OF_5"
        if count == 5
        else "MODERATE_4_OF_5"
        if count == 4
        else "EXPLORATORY_LE_3_OF_5"
        for count in support
    ]
    frame["confidence_interpretation"] = (
        "cross-repeat timing+department support; not probability of correctness"
    )
    return frame


def lineage_and_scc_tables(
    run: int,
    communities: list[dict[str, set[int]]],
    result: dict,
    hierarchy: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lineages = result["lineages"].copy()
    lookup = lineage_node_lookup(communities, lineages)
    structural = result["candidates"]
    break_weeks: dict[str, set[int]] = defaultdict(set)
    if not structural.empty:
        for row in structural[
            structural["event_type"].isin(["split", "merge"])
        ].itertuples(index=False):
            break_weeks[str(row.focal_lineage_id)].add(int(row.transition_week))

    lineage_rows = []
    turnover_rows = []
    scc_rows = []
    for lineage_id in sorted(lineages["predicted_lineage_id"].astype(str).unique()):
        weeks = sorted(
            week for (lineage, week) in lookup if lineage == lineage_id
        )
        sets = {week: lookup[(lineage_id, week)] for week in weeks}
        transitions = []
        for a, b in zip(weeks, weeks[1:]):
            if b != a + 1:
                continue
            union = sets[a] | sets[b]
            jaccard = len(sets[a] & sets[b]) / len(union) if union else 1.0
            transitions.append((a, b, jaccard, 1.0 - jaccard))
            turnover_rows.append(
                {
                    "external_run_id": run,
                    "predicted_lineage_id": lineage_id,
                    "week_from": a,
                    "week_to": b,
                    "jaccard": jaccard,
                    "turnover": 1.0 - jaccard,
                }
            )
        lineage_rows.append(
            {
                "external_run_id": run,
                "predicted_lineage_id": lineage_id,
                "start_week": min(weeks),
                "end_week": max(weeks),
                "lifespan_weeks": len(weeks),
                "mean_size": statistics.fmean(len(sets[w]) for w in weeks),
                "min_size": min(len(sets[w]) for w in weeks),
                "max_size": max(len(sets[w]) for w in weeks),
                **anchor_summary(set().union(*sets.values()), hierarchy),
            }
        )

        # SCC: contiguous >=4 weeks, size>=3, every turnover <0.10, and no
        # split/merge transition inside the interval.
        current: list[int] = []
        runs: list[list[int]] = []
        for week in weeks:
            if not current:
                current = [week]
                continue
            previous = current[-1]
            union = sets[previous] | sets[week]
            turnover = (
                1.0 - len(sets[previous] & sets[week]) / len(union)
                if union
                else 0.0
            )
            valid = (
                week == previous + 1
                and previous not in break_weeks.get(lineage_id, set())
                and turnover < 0.10
                and len(sets[week]) >= MIN_EVENT_SIZE
                and len(sets[previous]) >= MIN_EVENT_SIZE
            )
            if valid:
                current.append(week)
            else:
                runs.append(current)
                current = [week]
        if current:
            runs.append(current)
        for index, weeks_run in enumerate(runs, start=1):
            if len(weeks_run) < 4:
                continue
            nodes = set().union(*(sets[week] for week in weeks_run))
            local_turnover = [
                row["turnover"]
                for row in turnover_rows
                if row["external_run_id"] == run
                and row["predicted_lineage_id"] == lineage_id
                and row["week_from"] in weeks_run[:-1]
            ]
            scc_rows.append(
                {
                    "external_run_id": run,
                    "scc_id": f"R{run}_{lineage_id}_S{index:02d}",
                    "predicted_lineage_id": lineage_id,
                    "start_week": min(weeks_run),
                    "end_week": max(weeks_run),
                    "lifespan_weeks": len(weeks_run),
                    "mean_size": statistics.fmean(
                        len(sets[week]) for week in weeks_run
                    ),
                    "max_weekly_turnover": max(local_turnover)
                    if local_turnover
                    else 0.0,
                    "no_split_merge_inside": True,
                    **anchor_summary(nodes, hierarchy),
                }
            )
    return (
        pd.DataFrame(lineage_rows),
        pd.DataFrame(turnover_rows),
        pd.DataFrame(scc_rows),
    )


def run_analysis(_: argparse.Namespace) -> None:
    ensure_dirs()
    selection_report, curve, selected = read_final_contract()
    hierarchy = read_hierarchy()
    week_meta = load_week_metadata()
    diagnostics = graph_diagnostics(week_meta)

    all_nodes = []
    all_communities = []
    all_matches = []
    all_lineages = []
    all_candidates = []
    all_episodes = []
    all_episode_nodes = []
    all_lineage_summary = []
    all_turnover = []
    all_scc = []
    membership_by_run = {}

    # Override only the real-data constants explicitly locked before production.
    evaluator.TAU_EVENT = TAU_EVENT
    evaluator.MIN_EVENT_SIZE = MIN_EVENT_SIZE
    evaluator.N_ACTIVE = N_NODES

    for selected_row in selected.itertuples(index=False):
        run = int(selected_row.external_run_id)
        membership = load_membership(selected_row.selected_membership_path)
        membership_by_run[run] = membership
        communities = communities_from_membership(membership)
        result = evaluator.run_evaluator(communities)

        node_table, community_table = community_and_node_tables(
            run, membership, communities, hierarchy
        )
        match_table = transition_table(run, result["matches"], result["lineages"])
        lineages = result["lineages"].copy()
        lineages.insert(0, "external_run_id", run)
        lineages.insert(0, "method_variant", "dsbm_icl")
        lineages.insert(0, "scenario_id", SCENARIO_ID)
        candidates, episodes, episode_nodes = episode_tables(
            run, result, communities, hierarchy, week_meta
        )
        lineage_summary, turnover, scc = lineage_and_scc_tables(
            run, communities, result, hierarchy
        )

        all_nodes.append(node_table)
        all_communities.append(community_table)
        all_matches.append(match_table)
        all_lineages.append(lineages)
        all_candidates.append(candidates)
        all_episodes.append(episodes)
        all_episode_nodes.append(episode_nodes)
        all_lineage_summary.append(lineage_summary)
        all_turnover.append(turnover)
        all_scc.append(scc)

    tables = {
        "node_assignments": pd.concat(all_nodes, ignore_index=True),
        "community_summary": pd.concat(all_communities, ignore_index=True),
        "transition_matches": pd.concat(all_matches, ignore_index=True),
        "predicted_lineage_assignment": pd.concat(
            all_lineages, ignore_index=True
        ),
        "event_candidates": pd.concat(all_candidates, ignore_index=True),
        "event_episodes": add_repeat_support(
            pd.concat(all_episodes, ignore_index=True)
        ),
        "event_episode_nodes": pd.concat(all_episode_nodes, ignore_index=True),
        "lineage_summary": pd.concat(all_lineage_summary, ignore_index=True),
        "membership_turnover": pd.concat(all_turnover, ignore_index=True),
        "scc_candidates": pd.concat(all_scc, ignore_index=True),
        "weekly_graph_diagnostics": diagnostics,
    }
    paths = {}
    for name, frame in tables.items():
        path = TABLE_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = str(path)

    selected.to_csv(TABLE_DIR / "final_selected_Q.csv", index=False)
    curve.to_csv(TABLE_DIR / "final_icl_curve.csv", index=False)
    paths["final_selected_Q"] = str(TABLE_DIR / "final_selected_Q.csv")
    paths["final_icl_curve"] = str(TABLE_DIR / "final_icl_curve.csv")

    representative_run = int(
        selection_report["representative_sequence"]["external_run_id"]
    )
    event_counts = (
        tables["event_episodes"]
        .groupby(["external_run_id", "event_type"])
        .size()
        .reset_index(name="n_candidates")
    )
    event_counts.to_csv(TABLE_DIR / "event_candidate_counts_by_run.csv", index=False)
    paths["event_candidate_counts_by_run"] = str(
        TABLE_DIR / "event_candidate_counts_by_run.csv"
    )

    create_figures(
        diagnostics,
        curve,
        selected,
        tables["event_episodes"],
        membership_by_run[representative_run],
        representative_run,
    )
    figure_paths = sorted(str(path) for path in FIGURE_DIR.glob("*"))
    report = {
        "status": "PASS",
        "stage": "Dunnhumby_descriptive_dSBM_case_study",
        "scope": (
            "Exploratory event-candidate extraction on unknown-ground-truth "
            "real data; no accuracy, Event-F1, precision, or recall."
        ),
        "representation": "weighted_basket_cosine",
        "method_variant": "dsbm_icl",
        "n_nodes": N_NODES,
        "n_weeks": T_WEEKS,
        "selected_Q_by_run": selected[
            ["external_run_id", "selected_Q"]
        ].to_dict(orient="records"),
        "representative_external_run_id": representative_run,
        "hierarchy_anchor": {
            "PROD_CODE_40_levels": 9,
            "PROD_CODE_30_levels": 31,
            "role": "interpretation anchor only; not ground truth",
        },
        "evaluator": {
            "tau_event": TAU_EVENT,
            "min_event_size": MIN_EVENT_SIZE,
            "growth_contraction_threshold": "strictly >10% over >=2 transitions",
            "common_C3_C6_evaluator_reused": True,
        },
        "seasonal_outlier_shop_weeks": sorted(SEASONAL_SHOP_WEEKS),
        "n_event_episodes_all_runs": len(tables["event_episodes"]),
        "event_counts_by_run_and_type": event_counts.to_dict(orient="records"),
        "n_scc_candidates_all_runs": len(tables["scc_candidates"]),
        "median_graph_density": float(diagnostics["density"].median()),
        "median_edge_persistence": float(
            diagnostics["edge_persistence_jaccard"].dropna().median()
        ),
        "tables": paths,
        "figures": figure_paths,
        "interpretation_guardrail": (
            "Repeat agreement is robustness evidence, not proof of correctness; "
            "seasonal co-timing is flagged as possibly seasonal."
        ),
    }
    write_json(REPORT_DIR / "dunnhumby_real_case_study_report.json", report)
    print(json.dumps(report, indent=2))


def create_figures(
    diagnostics: pd.DataFrame,
    curve: pd.DataFrame,
    selected: pd.DataFrame,
    episodes: pd.DataFrame,
    representative_membership: pd.DataFrame,
    representative_run: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for final case-study figures"
        ) from exc

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(diagnostics["week_index"], diagnostics["density"], color="#2457A6")
    axes[0].set_ylabel("Density")
    axes[1].plot(
        diagnostics["week_index"],
        diagnostics["edge_persistence_jaccard"],
        color="#C44E52",
    )
    axes[1].set_ylabel("Edge persistence")
    axes[1].set_xlabel("Week index")
    for week in diagnostics.loc[
        diagnostics["seasonal_outlier_week"], "week_index"
    ]:
        for axis in axes:
            axis.axvline(week, color="#DD8452", alpha=0.45, linestyle="--")
    fig.tight_layout()
    save_figure(fig, "figure_real_graph_diagnostics", plt)

    fig, axis = plt.subplots(figsize=(9, 5))
    for run, group in curve.groupby("external_run_id"):
        axis.plot(group["Q"], group["ICL"], marker="o", ms=2.5, label=f"R{run}")
    for row in selected.itertuples(index=False):
        axis.scatter(
            [row.selected_Q],
            [row.ICL_best],
            s=45,
            edgecolor="black",
            linewidth=0.5,
        )
    axis.set_xlabel("Q")
    axis.set_ylabel("ICL")
    axis.set_title("Native ICL curves and selected Q")
    axis.legend(ncol=5)
    fig.tight_layout()
    save_figure(fig, "figure_real_icl_selection", plt)

    week_cols = [f"week_{week:02d}" for week in range(T_WEEKS)]
    matrix = representative_membership[week_cols].to_numpy(dtype=int)
    fig, axis = plt.subplots(figsize=(12, 5))
    image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="tab20")
    axis.set_xlabel("Week index")
    axis.set_ylabel("Product node ID")
    axis.set_title(
        f"Representative dSBM membership sequence (medoid R{representative_run})"
    )
    fig.colorbar(image, ax=axis, label="Community label", fraction=0.02)
    fig.tight_layout()
    save_figure(fig, "figure_real_membership_timeline", plt)

    fig, axis = plt.subplots(figsize=(11, 5))
    if not episodes.empty:
        counts = (
            episodes.groupby(["start_week", "event_type"])
            .size()
            .unstack(fill_value=0)
            .sort_index()
        )
        counts.plot(kind="bar", stacked=True, width=0.9, ax=axis)
        axis.set_xticks(range(0, len(counts), max(1, len(counts) // 15)))
    axis.set_xlabel("Candidate onset week")
    axis.set_ylabel("Count across five repeats")
    axis.set_title("Descriptive lifecycle candidate timeline")
    fig.tight_layout()
    save_figure(fig, "figure_real_event_candidate_timeline", plt)


def save_figure(fig, stem: str, plt) -> None:
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def self_test(_: argparse.Namespace) -> None:
    evaluator.TAU_EVENT = TAU_EVENT
    evaluator.MIN_EVENT_SIZE = MIN_EVENT_SIZE
    evaluator.N_ACTIVE = N_NODES
    communities = [
        {"1": {0, 1, 2, 3, 4, 5}},
        {"1": {0, 1, 2}, "2": {3, 4, 5}},
        {"1": {0, 1, 2}, "2": {3, 4, 5}},
        {"1": {0, 1, 2}, "2": {3, 4, 5}},
    ]
    result = evaluator.run_evaluator(communities)
    assert not result["matches"].empty
    assert not result["lineages"].empty
    assert "split" in set(result["candidates"]["event_type"])
    adjacency = [{1}, {0}, set()]
    assert largest_component_size(adjacency) == 2
    print(
        json.dumps(
            {
                "status": "PASS",
                "tau_event": evaluator.TAU_EVENT,
                "min_event_size": evaluator.MIN_EVENT_SIZE,
                "split_candidate_present": True,
                "lcc_unit_test": 2,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dunnhumby real dSBM case-study analysis"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    sub.add_parser("self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_analysis(args)
    elif args.command == "self-test":
        self_test(args)


if __name__ == "__main__":
    main()
