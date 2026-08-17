#!/usr/bin/env python3
"""Score weighted dSBM native-ICL selections after the Q13/Q14 expansion.

The scorer consumes exactly one pre-selected membership file for each of the
378 calibration scenario x optimiser-run cells.  It never refits dSBM and
never re-selects Q using ground truth.  The selected membership paths come
from the completed Q2..14 ICL collector.

No weighted dSBM-Qcal route is calculated.  Membership IO and snapshot metrics
are implemented locally to avoid importing a module whose filename contains
``qcal`` and thereby creating provenance ambiguity.

Safety properties:
* fail-closed validation of the 378-row expanded selection table;
* exact membership-path equality between the selected table and ICL curve;
* explicit validation that the duration-preserving C6 implementation is loaded;
* one immutable shard directory per Slurm array job;
* exact 378-row/2,646-per-type-row merge checks;
* WI C9 aggregation: repeat median -> scenario -> condition mean ->
  equal mean across nine conditions.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment as scipy_assignment
except ImportError:
    scipy_assignment = None

import phase2_v4_protocol as protocol
import phase2_step06_pilot5_v9_gate_FF as c6_engine
from phase2_c7_adapter_v9_FF import predicted_episodes_to_c7, ground_truth_to_c7
from phase2_v9_event_f1_evaluator_FF import SEVEN_CATEGORIES, score_scenario


PROJECT_ROOT = protocol.PROJECT_ROOT
BASE_ROOT = PROJECT_ROOT / "03_experiments" / "phase2_dsbm_weighted_calibration"
EXP_ROOT = PROJECT_ROOT / "03_experiments" / "phase2_dsbm_weighted_q13_q14_expansion"
OUT_ROOT = (
    PROJECT_ROOT
    / "03_experiments"
    / "phase2_dsbm_weighted_expanded_native_corrected"
)

EXPANDED_SELECTED = EXP_ROOT / "tables/dsbm_weighted_expanded_icl_selected_Q.csv"
EXPANDED_CURVE = EXP_ROOT / "tables/dsbm_weighted_expanded_icl_curve_Q2_Q14.csv"
COLLECT_REPORT = EXP_ROOT / "reports/dsbm_weighted_q13_q14_collect_report.json"
POSTCOLLECT_REPORT = (
    EXP_ROOT / "reports/dsbm_weighted_q14_postcollect_analysis.json"
)
MASTER_TASKS = BASE_ROOT / "configs/dsbm_weighted_master_q_tasks.csv"

TABLE_DIR = OUT_ROOT / "tables"
REPORT_DIR = OUT_ROOT / "reports"
SHARD_ROOT = OUT_ROOT / "shards"

FINAL_TASK_SCORES = TABLE_DIR / "weighted_dsbm_native_corrected_task_scores.csv"
FINAL_PER_TYPE = TABLE_DIR / "weighted_dsbm_native_corrected_per_type.csv"
SCENARIO_SUMMARY = TABLE_DIR / "weighted_dsbm_native_corrected_scenario.csv"
CONDITION_SUMMARY = TABLE_DIR / "weighted_dsbm_native_corrected_condition.csv"
PER_TYPE_C9 = TABLE_DIR / "weighted_dsbm_native_corrected_per_type_c9.csv"
HEADLINE_REPORT = REPORT_DIR / "weighted_dsbm_native_corrected_report.json"
PREFLIGHT_REPORT = REPORT_DIR / "weighted_dsbm_native_corrected_preflight.json"

EXPECTED_SELECTIONS = 126 * 3
EXPECTED_SCENARIOS = 126
EXPECTED_CONDITIONS = 9
EXPECTED_REPEATS = 3
EXPECTED_PER_TYPE_ROWS = EXPECTED_SELECTIONS * len(SEVEN_CATEGORIES)
EXPECTED_Q_DISTRIBUTION = {
    2: 0,
    3: 0,
    4: 0,
    5: 31,
    6: 54,
    7: 93,
    8: 88,
    9: 41,
    10: 31,
    11: 21,
    12: 17,
    13: 0,
    14: 2,
}
RULE_VERSION = "v9_C3_C6_episode_gate_durationfix1_C7_FF"


def ensure_dirs() -> None:
    for path in (TABLE_DIR, REPORT_DIR, SHARD_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normal_path(value: object) -> str:
    return str(Path(str(value)).resolve())


def assert_corrected_evaluator() -> None:
    source = inspect.getsource(c6_engine.consolidate_episodes)
    required_markers = ["end_transition_week", "max(", "raw_end"]
    missing = [marker for marker in required_markers if marker not in source]
    if missing:
        raise RuntimeError(
            "Loaded C6 consolidation is not the duration-preserving correction; "
            f"missing source markers: {missing}"
        )


def gt_path(split: str, scenario_id: str, suffix: str) -> Path:
    return (
        protocol.CASE_ROOT
        / split
        / "ground_truth"
        / f"{scenario_id}_{suffix}.csv"
    )


def load_membership_as_communities(
    path: Path,
) -> tuple[list[dict[str, set[int]]], list[list[int]]]:
    """Load membership only; this contains no Qcal selection logic."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dSBM membership file: {path}")
    membership = pd.read_csv(path)
    if "node_id" not in membership.columns:
        raise RuntimeError(f"Membership file lacks node_id: {path}")
    week_cols = sorted(
        [column for column in membership.columns if column.startswith("week_")]
    )
    if len(week_cols) != protocol.T_WEEKS:
        raise RuntimeError(
            f"Expected {protocol.T_WEEKS} weeks, found {len(week_cols)}: {path}"
        )
    node_ids = pd.to_numeric(membership["node_id"], errors="raise").astype(int)
    if sorted(node_ids.tolist()) != list(range(protocol.N_NODES)):
        raise RuntimeError(f"node_id must be exactly 0..{protocol.N_NODES - 1}: {path}")

    communities_by_week: list[dict[str, set[int]]] = []
    labels_by_week: list[list[int]] = []
    for column in week_cols:
        week_map: dict[str, set[int]] = {}
        labels = [-1] * protocol.N_NODES
        values = pd.to_numeric(membership[column], errors="raise").astype(int)
        for node_id, label in zip(node_ids, values):
            node = int(node_id)
            value = int(label)
            labels[node] = value
            week_map.setdefault(str(value), set()).add(node)
        if any(label < 0 for label in labels):
            raise RuntimeError(f"Unassigned node in {column}: {path}")
        communities_by_week.append(week_map)
        labels_by_week.append(labels)
    return communities_by_week, labels_by_week


def load_truth_episodes(split: str, scenario_id: str):
    events = pd.read_csv(gt_path(split, scenario_id, "events"))
    lineage = pd.read_csv(gt_path(split, scenario_id, "lineage"))
    labels = pd.read_csv(gt_path(split, scenario_id, "node_labels"))
    truth = ground_truth_to_c7(events, lineage, labels)
    if len(truth) != 8:
        raise RuntimeError(f"Expected 8 truth episodes for {scenario_id}, got {len(truth)}")
    return truth


def load_true_labels(split: str, scenario_id: str) -> list[list[int]]:
    labels = pd.read_csv(gt_path(split, scenario_id, "node_labels"))
    required = {"week", "node_id", "true_community"}
    missing = required - set(labels.columns)
    if missing:
        raise RuntimeError(f"Missing truth-label columns {sorted(missing)}")
    output: list[list[int]] = []
    for week in range(protocol.T_WEEKS):
        current = labels[labels["week"].astype(int).eq(week)].sort_values("node_id")
        if len(current) != protocol.N_NODES:
            raise RuntimeError(
                f"{scenario_id} week {week}: expected {protocol.N_NODES} labels, "
                f"found {len(current)}"
            )
        output.append(
            pd.factorize(
                current["true_community"].astype(str), sort=True
            )[0].astype(int).tolist()
        )
    return output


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
    mi = float(
        np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz]))
    )
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return hx + hy - 2.0 * mi


def normalized_mutual_information(labels_a, labels_b) -> float:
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
    mi = float(
        np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz]))
    )
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    denominator = hx + hy
    return 1.0 if denominator == 0 else 2.0 * mi / denominator


def snapshot_metrics(
    pred_labels_by_week: list[list[int]],
    true_labels_by_week: list[list[int]],
) -> dict[str, float]:
    nmis: list[float] = []
    vis: list[float] = []
    k_errors: list[int] = []
    k_detected: list[int] = []
    singleton_rates: list[float] = []
    largest_shares: list[float] = []
    for predicted, truth in zip(pred_labels_by_week, true_labels_by_week):
        predicted_array = np.asarray(predicted)
        k_pred = int(len(set(predicted)))
        k_true = int(len(set(truth)))
        counts = pd.Series(predicted_array).value_counts().to_numpy()
        nmis.append(float(normalized_mutual_information(truth, predicted)))
        vis.append(float(variation_of_information(truth, predicted)))
        k_errors.append(abs(k_pred - k_true))
        k_detected.append(k_pred)
        singleton_rates.append(float(np.sum(counts == 1) / max(k_pred, 1)))
        largest_shares.append(
            float((counts.max() if len(counts) else 0) / protocol.N_NODES)
        )
    return {
        "mean_nmi": float(np.mean(nmis)),
        "mean_vi": float(np.mean(vis)),
        "mean_k_error": float(np.mean(k_errors)),
        "mean_k_detected": float(np.mean(k_detected)),
        "mean_singleton_rate": float(np.mean(singleton_rates)),
        "mean_largest_community_share": float(np.mean(largest_shares)),
    }


from phase2_symmetric_node_f1 import (
    snapshot_assignment_summary,
    symmetric_node_classification_f1,
)


def assignment_macro_f1(true_labels, pred_labels) -> float:
    """Backward-compatible name for the locked D3.13 symmetric definition."""
    return symmetric_node_classification_f1(true_labels, pred_labels)


def metadata_table() -> pd.DataFrame:
    require(MASTER_TASKS)
    tasks = pd.read_csv(MASTER_TASKS)
    required = {
        "scenario_id",
        "condition_id",
        "split",
        "mu",
        "sparsity",
        "seed_num",
        "external_run_id",
    }
    missing = required - set(tasks.columns)
    if missing:
        raise RuntimeError(f"Master manifest missing metadata: {sorted(missing)}")
    tasks["external_run_id"] = pd.to_numeric(
        tasks["external_run_id"], errors="raise"
    ).astype(int)
    # The master file can also contain interpretive R4/R5 rows.  Native
    # calibration scoring is locked to the original three optimiser runs.
    tasks = tasks[tasks["external_run_id"].isin([1, 2, 3])].copy()
    keys = ["scenario_id", "external_run_id"]
    metadata_columns = sorted(required - set(keys))
    inconsistencies: dict[str, list[dict]] = {}
    for column in metadata_columns:
        counts = (
            tasks.groupby(keys, dropna=False)[column]
            .nunique(dropna=False)
            .reset_index(name="n_unique")
        )
        bad = counts[counts["n_unique"].ne(1)]
        if not bad.empty:
            inconsistencies[column] = bad.head(10).to_dict("records")
    if inconsistencies:
        raise RuntimeError(
            "Master metadata are inconsistent within scenario/run keys: "
            f"{inconsistencies}"
        )
    metadata = (
        tasks.sort_values(keys)
        [keys + metadata_columns]
        .drop_duplicates(keys, keep="first")
        .reset_index(drop=True)
    )
    if len(metadata) != EXPECTED_SELECTIONS or metadata.duplicated(keys).any():
        raise RuntimeError(
            "Filtered R1-R3 master manifest does not yield exactly 378 "
            f"unique scenario/run metadata rows; found {len(metadata)}"
        )
    return metadata


def load_selected_tasks(validate_membership_headers: bool = False) -> pd.DataFrame:
    for path in (
        EXPANDED_SELECTED,
        EXPANDED_CURVE,
        COLLECT_REPORT,
        POSTCOLLECT_REPORT,
    ):
        require(path)
    assert_corrected_evaluator()

    collector = json.loads(COLLECT_REPORT.read_text(encoding="utf-8"))
    post = json.loads(POSTCOLLECT_REPORT.read_text(encoding="utf-8"))
    if collector.get("status") != "PASS" or post.get("status") != "PASS":
        raise RuntimeError("Q13/Q14 collector or post-collector audit is not PASS")
    if int(collector.get("n_complete_selections", -1)) != EXPECTED_SELECTIONS:
        raise RuntimeError("Collector does not contain 378 complete selections")
    integrity = post.get("expansion_fit_execution_integrity", {})
    all38 = integrity.get("all_38_Q13_Q14_fits", {})
    integrity_fail_fields = [
        "non_PASS_rows",
        "nonfinite_or_missing_ICL",
        "nonfinite_or_missing_loglikelihood",
        "max_iter_reached_rows",
        "validation_nonPASS_rows",
        "non_empty_groups_not_equal_Q_rows",
    ]
    if int(all38.get("n_rows", -1)) != 38 or any(
        int(all38.get(field, -1)) != 0 for field in integrity_fail_fields
    ):
        raise RuntimeError("The 38-fit Q13/Q14 execution-integrity audit is not clean")

    selected = pd.read_csv(EXPANDED_SELECTED)
    curve = pd.read_csv(EXPANDED_CURVE)
    keys = ["scenario_id", "external_run_id"]
    required_selected = {
        *keys,
        "condition_id",
        "selected_Q",
        "second_best_Q",
        "ICL_best",
        "ICL_second",
        "ICL_gap_best_minus_second",
        "selected_membership_path",
    }
    required_curve = {
        *keys,
        "condition_id",
        "Q",
        "ICL",
        "membership_path",
        "overall_status",
    }
    if not required_selected.issubset(selected.columns):
        raise RuntimeError(
            f"Expanded selection columns missing: "
            f"{sorted(required_selected - set(selected.columns))}"
        )
    if not required_curve.issubset(curve.columns):
        raise RuntimeError(
            f"Expanded curve columns missing: "
            f"{sorted(required_curve - set(curve.columns))}"
        )
    if len(selected) != EXPECTED_SELECTIONS or selected.duplicated(keys).any():
        raise RuntimeError("Expanded selection must have 378 unique scenario/run rows")

    selected["external_run_id"] = pd.to_numeric(
        selected["external_run_id"], errors="raise"
    ).astype(int)
    selected["selected_Q"] = pd.to_numeric(
        selected["selected_Q"], errors="raise"
    ).astype(int)
    selected["ICL_best"] = pd.to_numeric(selected["ICL_best"], errors="raise")
    if not np.isfinite(selected["ICL_best"]).all():
        raise RuntimeError("Non-finite selected ICL values")

    curve["external_run_id"] = pd.to_numeric(
        curve["external_run_id"], errors="raise"
    ).astype(int)
    curve["Q"] = pd.to_numeric(curve["Q"], errors="raise").astype(int)
    curve_match = curve[
        [
            "scenario_id",
            "external_run_id",
            "Q",
            "condition_id",
            "ICL",
            "membership_path",
            "overall_status",
        ]
    ].rename(
        columns={
            "Q": "selected_Q",
            "condition_id": "curve_condition_id",
            "ICL": "curve_ICL",
            "membership_path": "curve_membership_path",
            "overall_status": "curve_status",
        }
    )
    merged = selected.merge(
        curve_match,
        on=["scenario_id", "external_run_id", "selected_Q"],
        how="left",
        validate="one_to_one",
    )
    if merged["curve_membership_path"].isna().any():
        raise RuntimeError("Selected row does not match one expanded ICL curve row")
    if not merged["curve_status"].astype(str).eq("PASS").all():
        raise RuntimeError("A selected ICL curve row is not PASS")
    if not (
        merged["condition_id"].astype(str)
        == merged["curve_condition_id"].astype(str)
    ).all():
        raise RuntimeError("Condition mismatch between selection and ICL curve")
    if not np.allclose(
        merged["ICL_best"].astype(float),
        merged["curve_ICL"].astype(float),
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError("Selected ICL does not equal the matched curve ICL")
    selected_paths = merged["selected_membership_path"].map(normal_path)
    curve_paths = merged["curve_membership_path"].map(normal_path)
    if not selected_paths.eq(curve_paths).all():
        raise RuntimeError("Selected membership path differs from matched ICL curve path")

    merged["membership_path"] = selected_paths
    merged = merged.merge(
        metadata_table(),
        on=["scenario_id", "external_run_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_manifest"),
    )
    if not (
        merged["condition_id"].astype(str)
        == merged["condition_id_manifest"].astype(str)
    ).all():
        raise RuntimeError("Condition mismatch against master manifest")
    merged["Q"] = merged["selected_Q"].astype(int)
    merged = merged.sort_values(
        ["condition_id", "scenario_id", "external_run_id"]
    ).reset_index(drop=True)
    merged["selection_index"] = np.arange(1, len(merged) + 1)

    observed_distribution = {
        q: int(merged["Q"].eq(q).sum()) for q in range(2, 15)
    }
    if observed_distribution != EXPECTED_Q_DISTRIBUTION:
        raise RuntimeError(
            "Expanded Q distribution differs from the audited locked input: "
            f"{observed_distribution}"
        )
    for path_text in merged["membership_path"]:
        path = Path(path_text)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/empty selected membership: {path}")
        if validate_membership_headers:
            header = pd.read_csv(path, nrows=0)
            week_cols = [c for c in header.columns if c.startswith("week_")]
            if "node_id" not in header.columns or len(week_cols) != protocol.T_WEEKS:
                raise RuntimeError(f"Invalid membership header: {path}")
    return merged


def score_one(
    row: pd.Series,
    truth_cache: dict[tuple[str, str], list],
    label_cache: dict[tuple[str, str], list[list[int]]],
) -> tuple[dict, list[dict]]:
    scenario_id = str(row["scenario_id"])
    split = str(row["split"])
    key = (split, scenario_id)
    if key not in truth_cache:
        truth_cache[key] = load_truth_episodes(split, scenario_id)
    if key not in label_cache:
        label_cache[key] = load_true_labels(split, scenario_id)

    communities, pred_labels = load_membership_as_communities(
        Path(str(row["membership_path"]))
    )
    engine_result = c6_engine.run_evaluator(communities)
    predicted = predicted_episodes_to_c7(communities, engine_result)
    scored = score_scenario(predicted, truth_cache[key])
    snap = snapshot_metrics(pred_labels, label_cache[key])
    assignment = snapshot_assignment_summary(pred_labels, label_cache[key])

    macro_event_f1 = scored["macro_event_f1"]
    if macro_event_f1 is None or not math.isfinite(float(macro_event_f1)):
        raise RuntimeError(f"Undefined macro Event-F1 for {scenario_id}")
    if int(scored["n_defined_types"]) != len(SEVEN_CATEGORIES):
        raise RuntimeError(
            f"{scenario_id}: expected {len(SEVEN_CATEGORIES)} defined event types, "
            f"found {scored['n_defined_types']}"
        )

    per_type_rows: list[dict] = []
    for _, metric in scored["event_type_metrics"].iterrows():
        per_type_rows.append(
            {
                "selection_index": int(row["selection_index"]),
                "scenario_id": scenario_id,
                "condition_id": row["condition_id"],
                "external_run_id": int(row["external_run_id"]),
                "selected_Q": int(row["Q"]),
                **metric.to_dict(),
            }
        )

    episodes = engine_result["episodes"]
    counts = (
        episodes["event_type"].value_counts().to_dict()
        if not episodes.empty
        else {}
    )
    result = {
        "selection_index": int(row["selection_index"]),
        "scenario_id": scenario_id,
        "condition_id": row["condition_id"],
        "split": split,
        "mu": float(row["mu"]),
        "sparsity": row["sparsity"],
        "seed_num": int(row["seed_num"]),
        "external_run_id": int(row["external_run_id"]),
        "selected_Q": int(row["Q"]),
        "second_best_Q": int(row["second_best_Q"]),
        "ICL_best": float(row["ICL_best"]),
        "ICL_gap_best_minus_second": float(row["ICL_gap_best_minus_second"]),
        "selected_membership_path": str(row["membership_path"]),
        "macro_event_f1": float(macro_event_f1),
        "n_defined_types": int(scored["n_defined_types"]),
        "n_predicted_episodes": int(len(predicted)),
        "n_truth_episodes": int(len(truth_cache[key])),
        "mean_node_classification_macro_f1": float(
            assignment["mean_assignment_macro_f1"]
        ),
        "median_node_classification_macro_f1": float(
            assignment["median_assignment_macro_f1"]
        ),
        "evaluator_rule_version": RULE_VERSION,
        "selection_route": "native_ICL_expanded_Q2_Q14",
        "fitted_model_reused": True,
        "bounded_weight_gaussian_misspecification_caveat": True,
        "overall_status": "PASS",
        **snap,
    }
    for event_type in SEVEN_CATEGORIES:
        result[f"n_pred_{event_type}"] = int(counts.get(event_type, 0))
        metric = scored["per_type"][event_type]
        result[f"f1_{event_type}"] = metric["f1"]
        result[f"tp_{event_type}"] = int(metric["tp"])
        result[f"fp_{event_type}"] = int(metric["fp"])
        result[f"fn_{event_type}"] = int(metric["fn"])
    return result, per_type_rows


def score_rows(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    task_rows: list[dict] = []
    per_type_rows: list[dict] = []
    truth_cache: dict[tuple[str, str], list] = {}
    label_cache: dict[tuple[str, str], list[list[int]]] = {}
    for index, (_, row) in enumerate(rows.iterrows(), start=1):
        task, per_type = score_one(row, truth_cache, label_cache)
        task_rows.append(task)
        per_type_rows.extend(per_type)
        print(
            json.dumps(
                {
                    "status": "progress",
                    "scored": index,
                    "total": len(rows),
                    "selection_index": int(row["selection_index"]),
                }
            )
        )
    return pd.DataFrame(task_rows), pd.DataFrame(per_type_rows)


def preflight() -> None:
    ensure_dirs()
    selected = load_selected_tasks(validate_membership_headers=True)
    report = {
        "status": "PASS",
        "scope": "Fail-closed preflight for expanded native-ICL weighted dSBM scoring",
        "n_selected_rows": int(len(selected)),
        "n_scenarios": int(selected["scenario_id"].nunique()),
        "n_conditions": int(selected["condition_id"].nunique()),
        "repeats_per_scenario_min": int(
            selected.groupby("scenario_id")["external_run_id"].nunique().min()
        ),
        "selected_Q_distribution": {
            str(q): int(selected["Q"].eq(q).sum()) for q in range(2, 15)
        },
        "Q14_selected_rows": int(selected["Q"].eq(14).sum()),
        "all_membership_paths_exist_and_headers_valid": True,
        "corrected_C6_source_check": "PASS",
        "held_out_inspected": False,
        "weighted_Qcal_route_used": False,
        "expanded_selection_sha256": sha256(EXPANDED_SELECTED),
        "expanded_curve_sha256": sha256(EXPANDED_CURVE),
        "postcollect_report_sha256": sha256(POSTCOLLECT_REPORT),
        "scorer_sha256": sha256(Path(__file__)),
        "evaluator_rule_version": RULE_VERSION,
    }
    if (
        report["n_scenarios"] != EXPECTED_SCENARIOS
        or report["n_conditions"] != EXPECTED_CONDITIONS
        or report["repeats_per_scenario_min"] != EXPECTED_REPEATS
    ):
        raise RuntimeError(f"Preflight coverage failure: {report}")
    PREFLIGHT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def smoke(selection_index: int | None, prefer_q14: bool) -> None:
    ensure_dirs()
    selected = load_selected_tasks()
    if prefer_q14:
        q14 = selected[selected["Q"].eq(14)].sort_values("selection_index")
        if q14.empty:
            raise RuntimeError("Q14 smoke requested but no Q14 selection exists")
        selection_index = int(q14.iloc[0]["selection_index"])
    if selection_index is None:
        selection_index = 1
    row = selected[selected["selection_index"].eq(int(selection_index))]
    if len(row) != 1:
        raise RuntimeError(f"selection_index not found: {selection_index}")
    scores, per_type = score_rows(row)
    report = {
        "status": "SMOKE_PASS",
        "selection_index": int(selection_index),
        "selected_Q": int(scores.iloc[0]["selected_Q"]),
        "macro_event_f1": float(scores.iloc[0]["macro_event_f1"]),
        "n_per_type_rows": int(len(per_type)),
        "evaluator_rule_version": RULE_VERSION,
    }
    (REPORT_DIR / "weighted_dsbm_native_corrected_smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def shard_paths(run_id: str, shard_id: int, n_shards: int) -> tuple[Path, Path, Path]:
    root = SHARD_ROOT / f"job_{run_id}"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"shard_{shard_id:03d}_of_{n_shards:03d}"
    return (
        root / f"task_scores_{stem}.csv",
        root / f"per_type_{stem}.csv",
        root / f"report_{stem}.json",
    )


def score_shard(shard_id: int, n_shards: int, run_id: str) -> None:
    ensure_dirs()
    if not 1 <= shard_id <= n_shards:
        raise RuntimeError(f"Invalid shard {shard_id}/{n_shards}")
    selected = load_selected_tasks()
    selected["_shard_id"] = (
        (selected["selection_index"].astype(int) - 1) % int(n_shards)
    ) + 1
    shard = selected[selected["_shard_id"].eq(int(shard_id))].copy()
    if shard.empty:
        raise RuntimeError(f"Empty shard {shard_id}/{n_shards}")
    scores, per_type = score_rows(shard)
    score_path, type_path, report_path = shard_paths(
        str(run_id), shard_id, n_shards
    )
    scores.to_csv(score_path, index=False)
    per_type.to_csv(type_path, index=False)
    report = {
        "status": "PASS",
        "run_id": str(run_id),
        "shard_id": int(shard_id),
        "n_shards": int(n_shards),
        "n_scored_rows": int(len(scores)),
        "n_per_type_rows": int(len(per_type)),
        "selection_index_min": int(scores["selection_index"].min()),
        "selection_index_max": int(scores["selection_index"].max()),
        "evaluator_rule_version": RULE_VERSION,
        "score_path": str(score_path),
        "per_type_path": str(type_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def merge_shards(n_shards: int, run_id: str) -> None:
    ensure_dirs()
    score_paths = []
    type_paths = []
    report_paths = []
    for shard_id in range(1, n_shards + 1):
        score_path, type_path, report_path = shard_paths(
            str(run_id), shard_id, n_shards
        )
        score_paths.append(score_path)
        type_paths.append(type_path)
        report_paths.append(report_path)
    missing = [
        str(path)
        for path in score_paths + type_paths + report_paths
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing shard products:\n" + "\n".join(missing[:30])
        )
    shard_reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in report_paths
    ]
    if any(report.get("status") != "PASS" for report in shard_reports):
        raise RuntimeError("At least one shard report is not PASS")
    scores = pd.concat((pd.read_csv(path) for path in score_paths), ignore_index=True)
    per_type = pd.concat((pd.read_csv(path) for path in type_paths), ignore_index=True)
    if len(scores) != EXPECTED_SELECTIONS:
        raise RuntimeError(f"Expected 378 merged scores, found {len(scores)}")
    if len(per_type) != EXPECTED_PER_TYPE_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_PER_TYPE_ROWS} per-type rows, found {len(per_type)}"
        )
    if scores["selection_index"].duplicated().any():
        raise RuntimeError("Duplicate selection_index after shard merge")
    if set(scores["selection_index"].astype(int)) != set(
        range(1, EXPECTED_SELECTIONS + 1)
    ):
        raise RuntimeError("Merged selection indices are not exactly 1..378")
    per_type_key = ["selection_index", "event_type"]
    if per_type.duplicated(per_type_key).any():
        raise RuntimeError("Duplicate selection/event_type rows after merge")
    if not scores["overall_status"].astype(str).eq("PASS").all():
        raise RuntimeError("Non-PASS scored rows after merge")
    if not scores["evaluator_rule_version"].astype(str).eq(RULE_VERSION).all():
        raise RuntimeError("Evaluator version mismatch after merge")

    selected = load_selected_tasks()
    expected_q = selected.set_index("selection_index")["Q"].astype(int)
    observed_q = scores.set_index("selection_index")["selected_Q"].astype(int)
    if not expected_q.sort_index().equals(observed_q.sort_index()):
        raise RuntimeError("Merged scores do not preserve expanded selected Q")

    scores.sort_values("selection_index").to_csv(FINAL_TASK_SCORES, index=False)
    per_type.sort_values(per_type_key).to_csv(FINAL_PER_TYPE, index=False)
    report = {
        "status": "PASS",
        "run_id": str(run_id),
        "n_shards": int(n_shards),
        "n_task_scores": int(len(scores)),
        "n_per_type_rows": int(len(per_type)),
        "n_unique_scenarios": int(scores["scenario_id"].nunique()),
        "n_conditions": int(scores["condition_id"].nunique()),
        "selected_Q_distribution": {
            str(q): int(scores["selected_Q"].eq(q).sum()) for q in range(2, 15)
        },
        "evaluator_rule_version": RULE_VERSION,
        "task_scores_sha256": sha256(FINAL_TASK_SCORES),
        "per_type_sha256": sha256(FINAL_PER_TYPE),
    }
    (REPORT_DIR / "weighted_dsbm_native_corrected_merge_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def summarise() -> None:
    ensure_dirs()
    require(FINAL_TASK_SCORES)
    require(FINAL_PER_TYPE)
    scores = pd.read_csv(FINAL_TASK_SCORES)
    per_type = pd.read_csv(FINAL_PER_TYPE)
    if len(scores) != EXPECTED_SELECTIONS or len(per_type) != EXPECTED_PER_TYPE_ROWS:
        raise RuntimeError("Final merged inputs have incorrect row counts")

    metrics = [
        "macro_event_f1",
        "mean_nmi",
        "mean_vi",
        "mean_k_error",
        "mean_k_detected",
        "mean_singleton_rate",
        "mean_largest_community_share",
        "mean_node_classification_macro_f1",
        "n_predicted_episodes",
        "n_truth_episodes",
        "selected_Q",
    ]
    scenario_aggs = {metric: (metric, "median") for metric in metrics}
    scenario_aggs["n_repeats"] = ("external_run_id", "nunique")
    scenario = (
        scores.groupby(["scenario_id", "condition_id"], as_index=False)
        .agg(**scenario_aggs)
        .sort_values(["condition_id", "scenario_id"])
    )
    if len(scenario) != EXPECTED_SCENARIOS or scenario["n_repeats"].min() != 3:
        raise RuntimeError("Scenario aggregation coverage failure")
    scenario.to_csv(SCENARIO_SUMMARY, index=False)

    condition_aggs = {metric: (metric, "mean") for metric in metrics}
    condition_aggs["n_scenarios"] = ("scenario_id", "nunique")
    condition = (
        scenario.groupby("condition_id", as_index=False)
        .agg(**condition_aggs)
        .sort_values("condition_id")
    )
    if len(condition) != EXPECTED_CONDITIONS or condition["n_scenarios"].sum() != 126:
        raise RuntimeError("Condition aggregation coverage failure")
    condition.to_csv(CONDITION_SUMMARY, index=False)

    type_scenario = (
        per_type.groupby(["scenario_id", "condition_id", "event_type"], as_index=False)
        .agg(
            scenario_repeat_median_f1=("f1", "median"),
            scenario_repeat_median_precision=("precision", "median"),
            scenario_repeat_median_recall=("recall", "median"),
            n_repeats=("external_run_id", "nunique"),
        )
    )
    type_condition = (
        type_scenario.groupby(["condition_id", "event_type"], as_index=False)
        .agg(
            condition_mean_f1=("scenario_repeat_median_f1", "mean"),
            condition_mean_precision=("scenario_repeat_median_precision", "mean"),
            condition_mean_recall=("scenario_repeat_median_recall", "mean"),
            n_scenarios=("scenario_id", "nunique"),
            min_repeats=("n_repeats", "min"),
        )
    )
    type_c9 = (
        type_condition.groupby("event_type", as_index=False)
        .agg(
            c9_equal_condition_mean_f1=("condition_mean_f1", "mean"),
            c9_equal_condition_mean_precision=("condition_mean_precision", "mean"),
            c9_equal_condition_mean_recall=("condition_mean_recall", "mean"),
            worst_condition_f1=("condition_mean_f1", "min"),
            best_condition_f1=("condition_mean_f1", "max"),
            n_conditions=("condition_id", "nunique"),
            total_scenarios=("n_scenarios", "sum"),
            min_repeats=("min_repeats", "min"),
        )
        .sort_values("event_type")
    )
    if len(type_c9) != len(SEVEN_CATEGORIES):
        raise RuntimeError("Per-type C9 aggregation does not contain seven event types")
    type_c9.to_csv(PER_TYPE_C9, index=False)

    headline = {
        metric: float(condition[metric].mean()) for metric in metrics
    }
    report = {
        "status": "PASS",
        "scope": (
            "Corrected C6/C7 scoring of weighted dSBM expanded native-ICL "
            "Q2..14 selections"
        ),
        "aggregation": (
            "repeat median -> scenario -> condition mean -> "
            "equal mean across nine conditions"
        ),
        "n_scored_rows": int(len(scores)),
        "n_scenarios": int(len(scenario)),
        "n_conditions": int(len(condition)),
        "repeats_per_scenario": int(scenario["n_repeats"].min()),
        "corrected_macro_event_f1": headline["macro_event_f1"],
        "macro_nmi": headline["mean_nmi"],
        "macro_vi": headline["mean_vi"],
        "macro_k_error": headline["mean_k_error"],
        "node_classification_macro_f1": headline[
            "mean_node_classification_macro_f1"
        ],
        "mean_predicted_episodes": headline["n_predicted_episodes"],
        "mean_truth_episodes": headline["n_truth_episodes"],
        "episode_inflation_ratio": (
            headline["n_predicted_episodes"] / headline["n_truth_episodes"]
        ),
        "mean_selected_Q": headline["selected_Q"],
        "selected_Q_distribution": {
            str(q): int(scores["selected_Q"].eq(q).sum()) for q in range(2, 15)
        },
        "Q14_selected_count": int(scores["selected_Q"].eq(14).sum()),
        "boundary_status": "UNRESOLVED_BUT_LOCALISED_STOP_AT_Q14",
        "gaussian_assumption_caveat": (
            "Bounded synthetic weights are misspecified under dynSBM's "
            "continuous Gaussian edge model; weighted results are robustness "
            "evidence, not primary confirmatory evidence."
        ),
        "post_hoc_disclosure": (
            "The C6 duration correction supersedes legacy Event-F1 scoring. "
            "No model was refitted or reselected using held-out outcomes."
        ),
        "held_out_inspected": False,
        "weighted_Qcal_route_used": False,
        "evaluator_rule_version": RULE_VERSION,
        "task_scores_path": str(FINAL_TASK_SCORES),
        "scenario_path": str(SCENARIO_SUMMARY),
        "condition_path": str(CONDITION_SUMMARY),
        "per_type_c9_path": str(PER_TYPE_C9),
        "task_scores_sha256": sha256(FINAL_TASK_SCORES),
        "condition_summary_sha256": sha256(CONDITION_SUMMARY),
        "per_type_c9_sha256": sha256(PER_TYPE_C9),
    }
    HEADLINE_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def self_test() -> None:
    assert_corrected_evaluator()
    indices = pd.Series(range(1, EXPECTED_SELECTIONS + 1))
    assignments = ((indices - 1) % 120) + 1
    if set(assignments) != set(range(1, 121)):
        raise RuntimeError("120-shard coverage test failed")
    if not all(int((assignments == shard).sum()) in (3, 4) for shard in range(1, 121)):
        raise RuntimeError("120-shard balance test failed")

    toy = pd.DataFrame(
        {
            "scenario_id": ["a", "a", "b", "b"],
            "condition_id": ["c1", "c1", "c2", "c2"],
            "external_run_id": [1, 2, 1, 2],
            "macro_event_f1": [0.0, 1.0, 0.2, 0.4],
        }
    )
    scenario = (
        toy.groupby(["scenario_id", "condition_id"], as_index=False)
        .agg(value=("macro_event_f1", "median"))
    )
    result = float(
        scenario.groupby("condition_id")["value"].mean().mean()
    )
    if not math.isclose(result, 0.4, abs_tol=1e-12):
        raise RuntimeError(f"C9 aggregation self-test failed: {result}")
    print("ALL EXPANDED NATIVE WEIGHTED dSBM STATIC TESTS PASSED")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    sub.add_parser("preflight")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--selection-index", type=int, default=None)
    smoke_parser.add_argument("--prefer-q14", action="store_true")
    shard_parser = sub.add_parser("score-shard")
    shard_parser.add_argument("--shard-id", type=int, required=True)
    shard_parser.add_argument("--n-shards", type=int, required=True)
    shard_parser.add_argument("--run-id", required=True)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--n-shards", type=int, required=True)
    merge_parser.add_argument("--run-id", required=True)
    sub.add_parser("summarise")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "preflight":
        preflight()
    elif args.command == "smoke":
        smoke(args.selection_index, args.prefer_q14)
    elif args.command == "score-shard":
        score_shard(args.shard_id, args.n_shards, args.run_id)
    elif args.command == "merge":
        merge_shards(args.n_shards, args.run_id)
    elif args.command == "summarise":
        summarise()
    else:
        raise RuntimeError(args.command)


if __name__ == "__main__":
    main()
