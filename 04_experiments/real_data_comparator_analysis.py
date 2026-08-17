#!/usr/bin/env python3
"""Post-gate descriptive analysis for real Louvain/Mucha/dSBM partitions.

This command is intentionally blocked until both the comparator collector and
the dSBM final selector are PASS.  Agreement is robustness evidence only; no
ground-truth accuracy metric or cross-objective superiority ranking is made.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import dunnhumby_real_case_study_analysis as real
import real_data_comparator_control as control


OUT_ROOT = Path("04_reports/dunnhumby_real_comparator")
TABLE_DIR = OUT_ROOT / "tables"
REPORT_DIR = OUT_ROOT / "reports"
REPORT_PATH = REPORT_DIR / "real_comparator_analysis_report.json"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_contracts() -> tuple[dict, dict]:
    control.load_v2_lock()
    comparator = control.read_json(control.COLLECT_REPORT)
    final = control.read_json(control.DSBM_FINAL_REPORT)
    checks = {
        "comparator_PASS": comparator.get("status") == "PASS",
        "comparator_15_PASS": int(comparator.get("n_fits_PASS", -1)) == 15,
        "dsbm_final_PASS": final.get("status") == "PASS",
        "dsbm_interpretation_permitted": final.get(
            "interpretation_permitted_now"
        )
        is True,
    }
    if not all(checks.values()):
        raise RuntimeError(
            "Interpretation gate closed: " + json.dumps(checks, indent=2)
        )
    return comparator, final


def combined_registry(final: dict) -> pd.DataFrame:
    comparator = pd.read_csv(control.MEMBERSHIP_REGISTRY_PATH)
    if len(comparator) != 15:
        raise RuntimeError("Expected 15 comparator membership rows")
    dsbm_rows = []
    for row in final["selected_Q_by_run"]:
        dsbm_rows.append(
            {
                "method": "dsbm",
                "method_variant": "dsbm_icl",
                "external_run_id": int(row["external_run_id"]),
                "fit_seed": int(row["fit_seed"]),
                "selected_Q": int(row["selected_Q"]),
                "membership_path": str(row["selected_membership_path"]),
                "fit_task_index": math.nan,
            }
        )
    dsbm = pd.DataFrame(dsbm_rows)
    comparator["method_variant"] = comparator["method"].map(
        {
            "louvain": "networkx_weighted_snapshot_louvain",
            "mucha": "genlouvain_22_weighted_ordinal",
        }
    )
    comparator["selected_Q"] = math.nan
    registry = pd.concat([dsbm, comparator], ignore_index=True)
    expected = {"dsbm": 5, "louvain": 10, "mucha": 5}
    observed = registry["method"].value_counts().to_dict()
    if observed != expected:
        raise RuntimeError(
            f"Combined registry mismatch: {observed}, expected {expected}"
        )
    return registry.sort_values(["method", "external_run_id"])


def vi(labels_a, labels_b) -> float:
    return control.variation_of_information(labels_a, labels_b)


def load_vectors(registry: pd.DataFrame) -> dict[tuple[str, int], pd.DataFrame]:
    vectors = {}
    for row in registry.itertuples(index=False):
        frame = real.load_membership(str(row.membership_path))
        vectors[(str(row.method), int(row.external_run_id))] = frame
    return vectors


def pairwise_agreement(
    registry: pd.DataFrame,
    vectors: dict[tuple[str, int], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    methods = ["dsbm", "louvain", "mucha"]
    for pos, method_a in enumerate(methods):
        for method_b in methods[pos:]:
            runs_a = sorted(
                registry.loc[
                    registry["method"].eq(method_a), "external_run_id"
                ].astype(int)
            )
            runs_b = sorted(
                registry.loc[
                    registry["method"].eq(method_b), "external_run_id"
                ].astype(int)
            )
            pairs = (
                itertools.combinations(runs_a, 2)
                if method_a == method_b
                else itertools.product(runs_a, runs_b)
            )
            for run_a, run_b in pairs:
                a = vectors[(method_a, int(run_a))]
                b = vectors[(method_b, int(run_b))]
                nmis = []
                vis = []
                for week in range(control.T_WEEKS):
                    col = f"week_{week:02d}"
                    labels_a = a[col].astype(int).to_numpy()
                    labels_b = b[col].astype(int).to_numpy()
                    nmis.append(
                        control.normalized_mutual_information(
                            labels_a, labels_b
                        )
                    )
                    vis.append(vi(labels_a, labels_b))
                rows.append(
                    {
                        "method_a": method_a,
                        "run_a": int(run_a),
                        "method_b": method_b,
                        "run_b": int(run_b),
                        "mean_weekly_nmi": float(np.mean(nmis)),
                        "median_weekly_nmi": float(np.median(nmis)),
                        "min_weekly_nmi": float(np.min(nmis)),
                        "mean_weekly_vi": float(np.mean(vis)),
                        "median_weekly_vi": float(np.median(vis)),
                        "max_weekly_vi": float(np.max(vis)),
                        "interpretation": (
                            "partition agreement robustness evidence; "
                            "not correctness"
                        ),
                    }
                )
    pairwise = pd.DataFrame(rows)
    summary = (
        pairwise.groupby(["method_a", "method_b"], as_index=False)
        .agg(
            n_run_pairs=("mean_weekly_nmi", "size"),
            median_pair_mean_nmi=("mean_weekly_nmi", "median"),
            min_pair_mean_nmi=("mean_weekly_nmi", "min"),
            median_pair_mean_vi=("mean_weekly_vi", "median"),
            max_pair_mean_vi=("mean_weekly_vi", "max"),
        )
    )
    return pairwise, summary


def medoid_registry(
    registry: pd.DataFrame, pairwise: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for method in ["dsbm", "louvain", "mucha"]:
        runs = sorted(
            registry.loc[
                registry["method"].eq(method), "external_run_id"
            ].astype(int)
        )
        within = pairwise[
            pairwise["method_a"].eq(method)
            & pairwise["method_b"].eq(method)
        ]
        mean_vi = {
            run: float(
                within.loc[
                    within["run_a"].eq(run) | within["run_b"].eq(run),
                    "mean_weekly_vi",
                ].mean()
            )
            for run in runs
        }
        medoid = min(runs, key=lambda run: (mean_vi[run], run))
        source = registry[
            registry["method"].eq(method)
            & registry["external_run_id"].astype(int).eq(medoid)
        ].iloc[0]
        rows.append(
            {
                "method": method,
                "medoid_external_run_id": medoid,
                "mean_pairwise_vi": mean_vi[medoid],
                "membership_path": source["membership_path"],
                "selection_rule": (
                    "minimum mean within-method weekly VI; lower run id tie-break"
                ),
            }
        )
    return pd.DataFrame(rows)


def overwrite_method(
    frame: pd.DataFrame,
    method: str,
    variant: str,
    id_columns: list[str] | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        return out
    out["method"] = method
    out["method_variant"] = variant
    for column in id_columns or []:
        if column in out:
            out[column] = method + "_" + out[column].astype(str)
    return out


def descriptive_tables(
    registry: pd.DataFrame,
    vectors: dict[tuple[str, int], pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    hierarchy = real.read_hierarchy()
    week_meta = real.load_week_metadata()
    real.evaluator.TAU_EVENT = real.TAU_EVENT
    real.evaluator.MIN_EVENT_SIZE = real.MIN_EVENT_SIZE
    real.evaluator.N_ACTIVE = control.N_NODES

    structural_rows = []
    transitions = []
    candidates_all = []
    episodes_all = []
    episode_nodes_all = []
    lineages_all = []
    turnover_all = []
    scc_all = []

    for row in registry.itertuples(index=False):
        method = str(row.method)
        variant = str(row.method_variant)
        run = int(row.external_run_id)
        membership = vectors[(method, run)]
        communities = real.communities_from_membership(membership)

        for week, groups in enumerate(communities):
            sizes = [len(nodes) for nodes in groups.values()]
            anchor_purity_30 = [
                real.anchor_summary(nodes, hierarchy)[
                    "dominant_PROD_CODE_30_share"
                ]
                for nodes in groups.values()
            ]
            structural_rows.append(
                {
                    "method": method,
                    "method_variant": variant,
                    "external_run_id": run,
                    "week": week,
                    "K": len(groups),
                    "singleton_rate": (
                        sum(size == 1 for size in sizes) / max(len(sizes), 1)
                    ),
                    "largest_community_share": max(sizes) / control.N_NODES,
                    "mean_community_PROD_CODE_30_purity": float(
                        np.mean(anchor_purity_30)
                    ),
                }
            )

        result = real.evaluator.run_evaluator(communities)
        transition = real.transition_table(
            run, result["matches"], result["lineages"]
        )
        transitions.append(overwrite_method(transition, method, variant))

        candidate, episodes, episode_nodes = real.episode_tables(
            run, result, communities, hierarchy, week_meta
        )
        candidates_all.append(
            overwrite_method(
                candidate, method, variant, ["candidate_id"]
            )
        )
        episodes_all.append(
            overwrite_method(episodes, method, variant, ["episode_id"])
        )
        episode_nodes_all.append(
            overwrite_method(
                episode_nodes, method, variant, ["episode_id"]
            )
        )

        lineage_summary, turnover, scc = real.lineage_and_scc_tables(
            run, communities, result, hierarchy
        )
        lineages_all.append(
            overwrite_method(lineage_summary, method, variant)
        )
        turnover_all.append(overwrite_method(turnover, method, variant))
        scc_all.append(
            overwrite_method(scc, method, variant, ["scc_id"])
        )

    episodes = pd.concat(episodes_all, ignore_index=True)
    if not episodes.empty:
        method_totals = {"dsbm": 5, "louvain": 10, "mucha": 5}
        support = []
        for row in episodes.itertuples(index=False):
            peers = episodes[
                episodes["method"].eq(row.method)
                & episodes["event_type"].eq(row.event_type)
                & episodes["start_week"].sub(int(row.start_week)).abs().le(1)
                & episodes["dominant_PROD_CODE_30"].astype(str).eq(
                    str(row.dominant_PROD_CODE_30)
                )
            ]
            count = int(peers["external_run_id"].nunique())
            support.append(
                (
                    count,
                    count / method_totals[str(row.method)],
                )
            )
        episodes["repeat_support_count"] = [x[0] for x in support]
        episodes["repeat_support_share"] = [x[1] for x in support]
        episodes["support_interpretation"] = (
            "within-method repeat support; not probability of correctness"
        )

    return {
        "weekly_structure": pd.DataFrame(structural_rows),
        "transition_matches": pd.concat(transitions, ignore_index=True),
        "event_candidates": pd.concat(candidates_all, ignore_index=True),
        "event_episodes": episodes,
        "event_episode_nodes": pd.concat(
            episode_nodes_all, ignore_index=True
        ),
        "lineage_summary": pd.concat(lineages_all, ignore_index=True),
        "membership_turnover": pd.concat(turnover_all, ignore_index=True),
        "scc_candidates": pd.concat(scc_all, ignore_index=True),
    }


def run(_: argparse.Namespace) -> None:
    ensure_dirs()
    comparator, final = read_contracts()
    registry = combined_registry(final)
    vectors = load_vectors(registry)
    pairwise, agreement_summary = pairwise_agreement(registry, vectors)
    medoids = medoid_registry(registry, pairwise)
    tables = descriptive_tables(registry, vectors)
    tables.update(
        {
            "combined_membership_registry": registry,
            "pairwise_partition_agreement": pairwise,
            "partition_agreement_summary": agreement_summary,
            "method_medoid_runs": medoids,
        }
    )
    paths = {}
    forbidden = {
        "event_f1",
        "precision",
        "recall",
        "nmi_vs_truth",
        "symmetric_aligned_f1",
    }
    for name, frame in tables.items():
        if forbidden & {column.lower() for column in frame.columns}:
            raise RuntimeError(f"Ground-truth metric leaked into {name}")
        path = TABLE_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = str(path)

    structure_summary = (
        tables["weekly_structure"]
        .groupby("method", as_index=False)
        .agg(
            median_K=("K", "median"),
            min_K=("K", "min"),
            max_K=("K", "max"),
            median_singleton_rate=("singleton_rate", "median"),
            median_largest_share=("largest_community_share", "median"),
            median_hierarchy_purity=(
                "mean_community_PROD_CODE_30_purity",
                "median",
            ),
        )
    )
    structure_summary.to_csv(
        TABLE_DIR / "method_structure_summary.csv", index=False
    )
    paths["method_structure_summary"] = str(
        TABLE_DIR / "method_structure_summary.csv"
    )

    report = {
        "status": "PASS",
        "stage": "post-gate_real_exploratory_cross_method_analysis",
        "comparator_fits_PASS": comparator["n_fits_PASS"],
        "dsbm_final_status": final["status"],
        "n_membership_runs": len(registry),
        "runs_by_method": registry["method"].value_counts().to_dict(),
        "ground_truth_metrics_computed": False,
        "confirmatory_superiority_claim_permitted": False,
        "cross_method_agreement_interpretation": (
            "descriptive robustness evidence, not correctness"
        ),
        "objectives_compared_across_methods": False,
        "tau_event": real.TAU_EVENT,
        "min_event_size": real.MIN_EVENT_SIZE,
        "paths": paths,
    }
    control.write_json(REPORT_PATH, report)
    print(json.dumps(report, indent=2, default=control.json_default))


def self_test(_: argparse.Namespace) -> None:
    a = [0, 0, 1, 1]
    b = [8, 8, 2, 2]
    assert abs(control.normalized_mutual_information(a, b) - 1.0) < 1e-12
    assert abs(vi(a, b)) < 1e-12
    print(
        json.dumps(
            {
                "status": "PASS",
                "permutation_invariant_nmi": 1.0,
                "permutation_invariant_vi": 0.0,
                "ground_truth_metrics": False,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    sub.add_parser("self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"run": run, "self-test": self_test}[args.command](args)


if __name__ == "__main__":
    main()
