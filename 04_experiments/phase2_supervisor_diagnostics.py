#!/usr/bin/env python3
"""Supervisor-requested diagnostics for low Event-F1.

This script does not refit any model. It reads existing membership files,
reconstructs predicted lifecycle episodes with the locked C3-C6 engine, keeps
primary C7 unchanged, and writes additional post-hoc diagnostic metrics:

  * snapshot community-assignment macro-F1 after one-to-one label alignment;
  * fixed-prediction-set episode count inflation;
  * anchor-based diagnostic event ladder;
  * one-at-a-time condition relaxations;
  * anchor-matched onset error;
  * anchor-matched event-type confusion matrix.

The diagnostics are for calibration/reporting explanation only. They must not
replace the locked macro Event-F1 or be used for parameter reselection.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import phase2_v4_protocol as protocol
from phase2_c7_adapter_v9_FF import ground_truth_to_c7, predicted_episodes_to_c7
from phase2_step06_pilot5_v9_gate_FF import run_evaluator
from phase2_v9_event_f1_evaluator_FF import (
    Episode,
    SEVEN_CATEGORIES,
    direction_agreement,
    jaccard,
    score_scenario,
)

from phase2_symmetric_node_f1 import (
    DEFINITION_VERSION as SYMMETRIC_NODE_F1_VERSION,
    snapshot_assignment_summary,
    symmetric_node_classification_f1,
)

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - CSF/Anaconda should provide scipy.
    linear_sum_assignment = None


OUT_ROOT = protocol.PROJECT_ROOT / "03_experiments" / "phase2_supervisor_diagnostics"
TABLE_DIR = OUT_ROOT / "tables"
REPORT_DIR = OUT_ROOT / "reports"


@dataclass(frozen=True)
class Profile:
    name: str
    task_path: Path
    membership_root: Path
    membership_pattern: str
    summary_root: Path | None = None
    summary_pattern: str | None = None
    pass_status_required: bool = False
    explode_louvain_seed_rows: bool = False


PROFILES = {
    "dsbm_binary_allq": Profile(
        name="dsbm_binary_allq",
        task_path=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_dsbm_binary_full_calibration"
        / "configs"
        / "dsbm_binary_full_q_tasks.csv",
        membership_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_dsbm_binary_full_calibration"
        / "q_memberships",
        membership_pattern="repeat_{repeat_task_index:04d}_task_{task_index:04d}_Q{Q:02d}_membership.csv.gz",
        summary_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_dsbm_binary_full_calibration"
        / "q_task_results",
        summary_pattern="task_{task_index:04d}_repeat_{repeat_task_index:04d}_Q{Q:02d}_summary.csv",
        pass_status_required=True,
    ),
    "louvain_binary_v9": Profile(
        name="louvain_binary_v9",
        task_path=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_louvain_v9_binary"
        / "configs"
        / "louvain_v9_binary_tasks.csv",
        membership_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_louvain_v9_binary"
        / "memberships",
        membership_pattern="task_{task_index:04d}_seed_{algorithm_seed:03d}_membership.csv",
        summary_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_louvain_v9_binary"
        / "task_results",
        summary_pattern="task_{task_index:04d}_summary.csv",
        pass_status_required=True,
        explode_louvain_seed_rows=True,
    ),
    "mucha_binary_m1": Profile(
        name="mucha_binary_m1",
        task_path=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "configs"
        / "mucha_binary_m1_tasks.csv",
        membership_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "memberships",
        membership_pattern="task_{task_index:04d}_membership.csv",
        summary_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "task_results",
        summary_pattern="task_{task_index:04d}_summary.csv",
        pass_status_required=True,
    ),
    "mucha_binary_m2": Profile(
        name="mucha_binary_m2",
        task_path=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "configs"
        / "mucha_binary_m2_tasks.csv",
        membership_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "m2_calibration"
        / "memberships",
        membership_pattern="task_{task_index:04d}_membership.csv",
        summary_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "m2_calibration"
        / "task_results",
        summary_pattern="task_{task_index:04d}_summary.csv",
        pass_status_required=True,
    ),
    "mucha_binary_m3": Profile(
        name="mucha_binary_m3",
        task_path=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "configs"
        / "mucha_binary_m3_new_tasks.csv",
        membership_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "m3_refinement"
        / "memberships",
        membership_pattern="task_{task_index:04d}_membership.csv",
        summary_root=protocol.PROJECT_ROOT
        / "03_experiments"
        / "phase2_mucha_genlouvain"
        / "m3_refinement"
        / "task_results",
        summary_pattern="task_{task_index:04d}_summary.csv",
        pass_status_required=True,
    ),
}


@dataclass(frozen=True)
class MatchRule:
    name: str
    timing_tolerance: int
    jaccard_threshold: float
    require_type: bool
    require_direction: bool
    family: str


LADDER_RULES = [
    MatchRule("L0_anchor", 2, 0.10, False, False, "ladder"),
    MatchRule("L1_timing_primary", 1, 0.10, False, False, "ladder"),
    MatchRule("L2_type_added", 1, 0.10, True, False, "ladder"),
    MatchRule("L3_direction_added", 1, 0.10, True, True, "ladder"),
    MatchRule("L4_overlap_tightened", 1, 0.30, True, True, "ladder"),
]

RELAXATION_RULES = [
    MatchRule("R_time_relaxed", 2, 0.30, True, True, "single_relaxation"),
    # Direction is type-specific; when type is ignored, direction is marked not
    # applicable rather than forced across unlike event types.
    MatchRule("R_type_relaxed_direction_not_applicable", 1, 0.30, False, False, "single_relaxation"),
    MatchRule("R_direction_relaxed", 1, 0.30, True, False, "single_relaxation"),
    MatchRule("R_overlap_relaxed", 1, 0.10, True, True, "single_relaxation"),
]

ANCHOR_SENSITIVITY_RULES = [
    MatchRule(f"A_t{tol}_j{str(jac).replace('.', 'p')}", tol, jac, False, False, "anchor_sensitivity")
    for tol in (1, 2)
    for jac in (0.05, 0.10, 0.20)
]


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def gt_path(split: str, scenario_id: str, suffix: str) -> Path:
    return protocol.CASE_ROOT / split / "ground_truth" / f"{scenario_id}_{suffix}.csv"


def load_truth_episodes(split: str, scenario_id: str) -> list[Episode]:
    events = pd.read_csv(gt_path(split, scenario_id, "events"))
    lineage = pd.read_csv(gt_path(split, scenario_id, "lineage"))
    labels = pd.read_csv(gt_path(split, scenario_id, "node_labels"))
    truth = ground_truth_to_c7(events, lineage, labels)
    if len(truth) != 8:
        raise RuntimeError(f"Expected 8 GT episodes for {scenario_id}, got {len(truth)}")
    return truth


def load_true_labels(split: str, scenario_id: str) -> list[list[int]]:
    labels = pd.read_csv(gt_path(split, scenario_id, "node_labels"))
    required = {"week", "node_id", "true_community"}
    missing = required - set(labels.columns)
    if missing:
        raise RuntimeError(f"Missing GT label columns {missing} for {scenario_id}")
    out: list[list[int]] = []
    for week in range(protocol.T_WEEKS):
        wk = labels[labels["week"].astype(int).eq(week)].sort_values("node_id")
        if len(wk) != protocol.N_NODES:
            raise RuntimeError(f"{scenario_id} week {week}: labels={len(wk)}, expected={protocol.N_NODES}")
        out.append(pd.factorize(wk["true_community"].astype(str), sort=True)[0].astype(int).tolist())
    return out


def load_membership_labels(path: Path) -> list[list[int]]:
    if not path.exists():
        raise FileNotFoundError(path)
    m = pd.read_csv(path)
    if "node_id" not in m.columns:
        raise RuntimeError(f"Membership file lacks node_id column: {path}")
    week_cols = sorted(c for c in m.columns if c.startswith("week_"))
    if len(week_cols) != protocol.T_WEEKS:
        raise RuntimeError(f"Expected {protocol.T_WEEKS} week columns, found {len(week_cols)} in {path}")
    out: list[list[int]] = []
    for col in week_cols:
        wk = m[["node_id", col]].sort_values("node_id")
        if len(wk) != protocol.N_NODES:
            raise RuntimeError(f"{path} {col}: rows={len(wk)}, expected={protocol.N_NODES}")
        out.append(pd.factorize(wk[col].astype(str), sort=True)[0].astype(int).tolist())
    return out


def labels_to_communities(labels_by_week: list[list[int]]) -> list[dict[str, set[int]]]:
    weeks: list[dict[str, set[int]]] = []
    for labels in labels_by_week:
        wk: dict[str, set[int]] = {}
        for node, label in enumerate(labels):
            wk.setdefault(str(int(label)), set()).add(int(node))
        weeks.append(wk)
    return weeks


def assignment_macro_f1(true_labels: Iterable[int], pred_labels: Iterable[int]) -> float:
    """Backward-compatible name for the locked D3.13 symmetric definition."""
    return symmetric_node_classification_f1(true_labels, pred_labels)


def onset_ok(pred: Episode, true: Episode, tolerance: int) -> bool:
    return (true.start_week - tolerance) <= pred.onset_week <= (true.end_week + tolerance)


def pair_eligible(pred: Episode, true: Episode, rule: MatchRule) -> bool:
    if rule.require_type and pred.event_type != true.event_type:
        return False
    if not onset_ok(pred, true, rule.timing_tolerance):
        return False
    if jaccard(pred.participant_set, true.participant_set) + 1e-9 < rule.jaccard_threshold:
        return False
    if rule.require_direction:
        if pred.event_type != true.event_type:
            return False
        if direction_agreement(pred, true) < 1.0:
            return False
    return True


def pair_quality(pred: Episode, true: Episode) -> tuple[float, float, float]:
    return (
        jaccard(pred.participant_set, true.participant_set),
        -abs(pred.onset_week - true.start_week),
        1.0 if pred.event_type == true.event_type else 0.0,
    )


def match_events(predicted: list[Episode], truth: list[Episode], rule: MatchRule) -> tuple[list[dict], pd.DataFrame]:
    pred_rank = {idx: rank for rank, idx in enumerate(sorted(range(len(predicted)), key=lambda i: predicted[i].episode_id))}
    true_rank = {idx: rank for rank, idx in enumerate(sorted(range(len(truth)), key=lambda i: truth[i].episode_id))}
    pairs: list[dict] = []
    for pi, pred in enumerate(predicted):
        for ti, true in enumerate(truth):
            if pair_eligible(pred, true, rule):
                pj, neg_abs_onset, type_same = pair_quality(pred, true)
                pairs.append(
                    {
                        "pred_idx": pi,
                        "true_idx": ti,
                        "pred_episode_id": pred.episode_id,
                        "true_episode_id": true.episode_id,
                        "pred_type": pred.event_type,
                        "true_type": true.event_type,
                        "participant_jaccard": pj,
                        "abs_onset_error": abs(pred.onset_week - true.start_week),
                        "onset_signed_error": pred.onset_week - true.start_week,
                        "direction_agreement": direction_agreement(pred, true) if pred.event_type == true.event_type else math.nan,
                        "_row": pred_rank[pi],
                        "_col": true_rank[ti],
                        # Cardinality, participant overlap and onset displacement
                        # are ordered lexicographically.  Canonical episode-ID
                        # ranks make exact ties invariant to input row order.
                        "_weight": 1_000_000_000.0 + 1_000_000.0 * pj + 1_000.0 * neg_abs_onset,
                    }
                )
    if not pairs:
        return [], pd.DataFrame()
    if linear_sum_assignment is None:
        if len(predicted) > 12 or len(truth) > 12:
            raise RuntimeError("scipy is required for diagnostic event matching at this size")
        return exact_small_match(pairs), pd.DataFrame(pairs)
    cost = np.zeros((len(predicted), len(truth)), dtype=float)
    eligible = np.zeros((len(predicted), len(truth)), dtype=bool)
    pair_by_key: dict[tuple[int, int], dict] = {}
    for pair in pairs:
        row, col = pair["_row"], pair["_col"]
        # A very small canonical term breaks otherwise exact assignment ties.
        canonical_bonus = 1e-3 / (1 + row * max(1, len(truth)) + col)
        cost[row, col] = -(pair["_weight"] + canonical_bonus)
        eligible[row, col] = True
        pair_by_key[(row, col)] = pair
    big = 1e12
    cost[~eligible] = big
    rows, cols = linear_sum_assignment(cost)
    chosen = [pair_by_key[(int(r), int(c))] for r, c in zip(rows, cols) if eligible[int(r), int(c)]]
    chosen = sorted(chosen, key=lambda x: (x["pred_idx"], x["true_idx"]))
    return chosen, pd.DataFrame(pairs)


def exact_small_match(pairs: list[dict]) -> list[dict]:
    pairs_by_pred: dict[int, list[dict]] = {}
    for pair in pairs:
        pairs_by_pred.setdefault(pair["pred_idx"], []).append(pair)
    pred_ids = sorted(pairs_by_pred)
    best_key: tuple = (-1, float("-inf"), ())
    best: list[dict] = []

    def rec(pos: int, used_true: set[int], chosen: list[dict]) -> None:
        nonlocal best, best_key
        if pos == len(pred_ids):
            key = (
                len(chosen),
                sum(p["_weight"] for p in chosen),
                tuple((p["pred_idx"], p["true_idx"]) for p in sorted(chosen, key=lambda x: (x["pred_idx"], x["true_idx"]))),
            )
            if key[0] > best_key[0] or (key[0] == best_key[0] and key[1] > best_key[1]) or (
                key[0] == best_key[0] and abs(key[1] - best_key[1]) <= 1e-9 and key[2] < best_key[2]
            ):
                best_key = key
                best = list(chosen)
            return
        rec(pos + 1, used_true, chosen)
        for pair in pairs_by_pred[pred_ids[pos]]:
            if pair["true_idx"] in used_true:
                continue
            used_true.add(pair["true_idx"])
            chosen.append(pair)
            rec(pos + 1, used_true, chosen)
            chosen.pop()
            used_true.remove(pair["true_idx"])

    rec(0, set(), [])
    return sorted(best, key=lambda x: (x["pred_idx"], x["true_idx"]))


def f1_from_counts(tp: int, n_pred: int, n_truth: int) -> tuple[float, float, float]:
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_truth if n_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def diagnostic_rows(predicted: list[Episode], truth: list[Episode], base: dict) -> tuple[list[dict], list[dict], list[dict]]:
    metric_rows: list[dict] = []
    match_rows: list[dict] = []
    confusion_rows: list[dict] = []
    n_pred = len(predicted)
    n_truth = len(truth)
    for rule in [*LADDER_RULES, *RELAXATION_RULES, *ANCHOR_SENSITIVITY_RULES]:
        chosen, pair_table = match_events(predicted, truth, rule)
        precision, recall, f1 = f1_from_counts(len(chosen), n_pred, n_truth)
        onset_errors = [p["abs_onset_error"] for p in chosen]
        signed = [p["onset_signed_error"] for p in chosen]
        participant_jaccards = [p["participant_jaccard"] for p in chosen]
        direction_values = [p["direction_agreement"] for p in chosen if not math.isnan(p["direction_agreement"])]
        metric_rows.append(
            {
                **base,
                "rule_family": rule.family,
                "diagnostic_rule": rule.name,
                "timing_tolerance": rule.timing_tolerance,
                "jaccard_threshold": rule.jaccard_threshold,
                "require_type": rule.require_type,
                "require_direction": rule.require_direction,
                "n_predicted_episodes_fixed": n_pred,
                "n_truth_episodes_fixed": n_truth,
                "tp_matches": len(chosen),
                "precision": precision,
                "recall": recall,
                "pooled_f1": f1,
                "mean_abs_onset_error": float(np.mean(onset_errors)) if onset_errors else math.nan,
                "median_abs_onset_error": float(np.median(onset_errors)) if onset_errors else math.nan,
                "onset_iqr": float(np.percentile(onset_errors, 75) - np.percentile(onset_errors, 25)) if onset_errors else math.nan,
                "mean_participant_jaccard": float(np.mean(participant_jaccards)) if participant_jaccards else math.nan,
                "median_participant_jaccard": float(np.median(participant_jaccards)) if participant_jaccards else math.nan,
                "direction_applicable_n": len(direction_values),
                "direction_agreement_rate": float(np.mean(direction_values)) if direction_values else math.nan,
                "early_share": float(np.mean([x < 0 for x in signed])) if signed else math.nan,
                "on_time_share": float(np.mean([x == 0 for x in signed])) if signed else math.nan,
                "late_share": float(np.mean([x > 0 for x in signed])) if signed else math.nan,
                "n_candidate_pairs": int(len(pair_table)),
            }
        )
        for pair in chosen:
            match_rows.append({**base, "diagnostic_rule": rule.name, **{k: v for k, v in pair.items() if not k.startswith("_")}})
        if rule.name == "L0_anchor":
            confusion_rows.extend(confusion_from_anchor(chosen, predicted, truth, base))
    return metric_rows, match_rows, confusion_rows


def confusion_from_anchor(chosen: list[dict], predicted: list[Episode], truth: list[Episode], base: dict) -> list[dict]:
    rows: list[dict] = []
    matched_pred = {p["pred_idx"] for p in chosen}
    matched_true = {p["true_idx"] for p in chosen}
    for pair in chosen:
        rows.append({**base, "true_type": pair["true_type"], "pred_type": pair["pred_type"], "count": 1, "cell_kind": "matched"})
    for ti, true in enumerate(truth):
        if ti not in matched_true:
            rows.append({**base, "true_type": true.event_type, "pred_type": "UNMATCHED_FN", "count": 1, "cell_kind": "false_negative"})
    for pi, pred in enumerate(predicted):
        if pi not in matched_pred:
            rows.append({**base, "true_type": "UNMATCHED_FP", "pred_type": pred.event_type, "count": 1, "cell_kind": "false_positive"})
    return rows


def add_louvain_seed_rows(tasks: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    if not profile.explode_louvain_seed_rows:
        return tasks
    rows: list[dict] = []
    for _, task in tasks.iterrows():
        summary_path = profile.summary_root / profile.summary_pattern.format(**task.to_dict())  # type: ignore[union-attr]
        if not summary_path.exists():
            continue
        summary = pd.read_csv(summary_path)
        for _, seed_row in summary.iterrows():
            if profile.pass_status_required and str(seed_row.get("overall_status", "")) != "PASS":
                continue
            rows.append({**task.to_dict(), **seed_row.to_dict()})
    return pd.DataFrame(rows)


def load_profile_tasks(profile: Profile, limit: int | None, filter_csv: Path | None) -> pd.DataFrame:
    if not profile.task_path.exists():
        raise FileNotFoundError(profile.task_path)
    tasks = pd.read_csv(profile.task_path)
    if filter_csv is not None:
        filt = pd.read_csv(filter_csv)
        # Native dSBM selection tables use selected_task_index/selected_Q,
        # whereas the fit manifest uses task_index/Q.  Rename these keys so a
        # selected-Q filter retains exactly one fitted membership per
        # scenario-run rather than all Q candidates for that scenario-run.
        rename = {}
        if "selected_task_index" in filt.columns and "task_index" in tasks.columns:
            rename["selected_task_index"] = "task_index"
        if "selected_Q" in filt.columns and "Q" in tasks.columns and "Q" not in filt.columns:
            rename["selected_Q"] = "Q"
        filt = filt.rename(columns=rename)
        common = [c for c in filt.columns if c in tasks.columns]
        if not common:
            raise RuntimeError(f"Filter CSV has no columns in common with task manifest: {filter_csv}")
        tasks = tasks.merge(filt[common].drop_duplicates(), on=common, how="inner")
    tasks = add_louvain_seed_rows(tasks, profile)
    if profile.summary_root is not None and profile.summary_pattern is not None and not profile.explode_louvain_seed_rows:
        keep_rows = []
        for _, task in tasks.iterrows():
            task_dict = task.to_dict()
            summary_path = profile.summary_root / profile.summary_pattern.format(**format_dict(task_dict))
            if not summary_path.exists():
                continue
            if profile.pass_status_required:
                summary = pd.read_csv(summary_path)
                if summary.empty or str(summary.iloc[0].get("overall_status", "")) != "PASS":
                    continue
            keep_rows.append(task_dict)
        tasks = pd.DataFrame(keep_rows)
    tasks = tasks.sort_values([c for c in ["task_index", "repeat_task_index", "Q", "algorithm_seed"] if c in tasks.columns])
    if limit is not None:
        tasks = tasks.head(int(limit)).copy()
    if tasks.empty:
        raise RuntimeError(f"No usable tasks found for profile {profile.name}")
    return tasks.reset_index(drop=True)


def format_dict(row: dict) -> dict:
    out = dict(row)
    for key, value in list(out.items()):
        if isinstance(value, (np.integer, int)):
            out[key] = int(value)
        elif isinstance(value, float) and value.is_integer():
            out[key] = int(value)
    return out


def membership_path_for(profile: Profile, row: pd.Series) -> Path:
    return profile.membership_root / profile.membership_pattern.format(**format_dict(row.to_dict()))


def score_profile(profile_name: str, limit: int | None, filter_csv: Path | None) -> dict:
    ensure_dirs()
    profile = PROFILES[profile_name]
    tasks = load_profile_tasks(profile, limit, filter_csv)
    task_rows: list[dict] = []
    ladder_rows: list[dict] = []
    match_rows: list[dict] = []
    confusion_rows: list[dict] = []
    truth_cache: dict[tuple[str, str], list[Episode]] = {}
    label_cache: dict[tuple[str, str], list[list[int]]] = {}

    for pos, (_, task) in enumerate(tasks.iterrows(), start=1):
        scenario_id = str(task["scenario_id"])
        split = str(task["split"])
        key = (split, scenario_id)
        if key not in truth_cache:
            truth_cache[key] = load_truth_episodes(split, scenario_id)
        if key not in label_cache:
            label_cache[key] = load_true_labels(split, scenario_id)

        membership_path = membership_path_for(profile, task)
        pred_labels = load_membership_labels(membership_path)
        communities = labels_to_communities(pred_labels)
        engine_result = run_evaluator(communities)
        predicted = predicted_episodes_to_c7(communities, engine_result)
        truth = truth_cache[key]
        primary = score_scenario(predicted, truth)
        assignment = snapshot_assignment_summary(pred_labels, label_cache[key])

        base = {
            "profile": profile_name,
            "task_index": int(task["task_index"]),
            "scenario_id": scenario_id,
            "condition_id": str(task["condition_id"]),
            "split": split,
            "membership_path": str(membership_path),
        }
        for col in ["Q", "external_run_id", "repeat_task_index", "gamma", "alpha", "repeat_id", "algorithm_seed", "seed_num", "data_seed_number"]:
            if col in task.index and not pd.isna(task[col]):
                value = task[col]
                base[col] = int(value) if isinstance(value, (np.integer, int)) or (isinstance(value, float) and value.is_integer()) else float(value) if isinstance(value, float) else value

        strict_tp = sum(int(primary["per_type"][et]["tp"]) for et in SEVEN_CATEGORIES)
        strict_fp = sum(int(primary["per_type"][et]["fp"]) for et in SEVEN_CATEGORIES)
        strict_fn = sum(int(primary["per_type"][et]["fn"]) for et in SEVEN_CATEGORIES)
        task_rows.append(
            {
                **base,
                "primary_macro_event_f1": primary["macro_event_f1"],
                "primary_strict_tp_total": strict_tp,
                "primary_strict_fp_total": strict_fp,
                "primary_strict_fn_total": strict_fn,
                "n_predicted_episodes": len(predicted),
                "n_truth_episodes": len(truth),
                "episode_inflation_ratio": len(predicted) / len(truth) if truth else math.nan,
                **assignment,
                "assignment_f1_definition_version": SYMMETRIC_NODE_F1_VERSION,
                "overall_status": "PASS",
            }
        )
        diag, matches, conf = diagnostic_rows(predicted, truth, base)
        ladder_rows.extend(diag)
        match_rows.extend(matches)
        confusion_rows.extend(conf)
        if pos % 25 == 0 or pos == len(tasks):
            print(json.dumps({"status": "progress", "profile": profile_name, "scored": pos, "total": len(tasks)}))

    prefix = profile_name
    task_path = TABLE_DIR / f"{prefix}_supervisor_task_diagnostics.csv"
    ladder_path = TABLE_DIR / f"{prefix}_event_decomposition_rules.csv"
    match_path = TABLE_DIR / f"{prefix}_event_decomposition_matches.csv"
    confusion_path = TABLE_DIR / f"{prefix}_anchor_confusion_long.csv"
    c9_path = TABLE_DIR / f"{prefix}_c9_summary.csv"

    task_df = pd.DataFrame(task_rows)
    ladder_df = pd.DataFrame(ladder_rows)
    match_df = pd.DataFrame(match_rows)
    confusion_df = pd.DataFrame(confusion_rows)
    task_df.to_csv(task_path, index=False)
    ladder_df.to_csv(ladder_path, index=False)
    match_df.to_csv(match_path, index=False)
    confusion_df.to_csv(confusion_path, index=False)
    c9 = c9_summary(task_df, ladder_df)
    c9.to_csv(c9_path, index=False)

    report = {
        "status": "PASS",
        "profile": profile_name,
        "n_scored_rows": int(len(task_df)),
        "post_hoc_diagnostic_disclosure": (
            "Primary outcome remains locked C7 macro Event-F1; decomposition metrics are post-hoc diagnostics "
            "added after supervisor feedback and are not used for parameter reselection."
        ),
        "task_diagnostics_path": str(task_path),
        "event_decomposition_path": str(ladder_path),
        "event_matches_path": str(match_path),
        "anchor_confusion_path": str(confusion_path),
        "c9_summary_path": str(c9_path),
    }
    report_path = REPORT_DIR / f"{prefix}_supervisor_diagnostics_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def c9_summary(task_df: pd.DataFrame, ladder_df: pd.DataFrame) -> pd.DataFrame:
    # Locked C9 hierarchy: repeat median within scenario, then scenario mean
    # within condition, then an equal-weight mean across conditions.
    id_cols = [c for c in ["profile", "condition_id", "scenario_id"] if c in task_df.columns]
    task_metrics = [
        "primary_macro_event_f1",
        "n_predicted_episodes",
        "n_truth_episodes",
        "episode_inflation_ratio",
        "mean_assignment_macro_f1",
        "median_assignment_macro_f1",
    ]
    task_long = task_df.melt(id_vars=id_cols, value_vars=[c for c in task_metrics if c in task_df.columns], var_name="metric", value_name="value")
    task_scenario = task_long.groupby([*id_cols, "metric"], as_index=False).agg(repeat_median=("value", "median"), n_repeats=("value", "count"))
    task_condition = task_scenario.groupby(["profile", "condition_id", "metric"], as_index=False).agg(condition_mean=("repeat_median", "mean"), n_scenarios=("scenario_id", "nunique"))
    task_overall = task_condition.groupby(["profile", "metric"], as_index=False).agg(c9_equal_condition_mean=("condition_mean", "mean"), worst_condition=("condition_mean", "min"), best_condition=("condition_mean", "max"), n_conditions=("condition_id", "nunique"))
    task_overall["rule_family"] = "task_metric"
    task_overall["diagnostic_rule"] = ""

    ladder_metrics = [
        "pooled_f1",
        "precision",
        "recall",
        "mean_abs_onset_error",
        "median_abs_onset_error",
        "mean_participant_jaccard",
        "median_participant_jaccard",
        "direction_agreement_rate",
    ]
    ladder_long = ladder_df.melt(
        id_vars=[c for c in ["profile", "condition_id", "scenario_id", "rule_family", "diagnostic_rule"] if c in ladder_df.columns],
        value_vars=[c for c in ladder_metrics if c in ladder_df.columns],
        var_name="metric",
        value_name="value",
    )
    ladder_scenario = ladder_long.groupby(["profile", "condition_id", "scenario_id", "rule_family", "diagnostic_rule", "metric"], as_index=False).agg(repeat_median=("value", "median"), n_repeats=("value", "count"))
    ladder_condition = ladder_scenario.groupby(["profile", "condition_id", "rule_family", "diagnostic_rule", "metric"], as_index=False).agg(condition_mean=("repeat_median", "mean"), n_scenarios=("scenario_id", "nunique"))
    ladder_overall = ladder_condition.groupby(["profile", "rule_family", "diagnostic_rule", "metric"], as_index=False).agg(c9_equal_condition_mean=("condition_mean", "mean"), worst_condition=("condition_mean", "min"), best_condition=("condition_mean", "max"), n_conditions=("condition_id", "nunique"))
    return pd.concat([task_overall, ladder_overall], ignore_index=True, sort=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["list-profiles", "score-profile"])
    parser.add_argument("--profile", choices=sorted(PROFILES), default="dsbm_binary_allq")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--filter-csv", type=Path, default=None, help="Optional CSV whose shared columns filter the task manifest.")
    args = parser.parse_args()
    if args.command == "list-profiles":
        print(json.dumps({k: {"task_path": str(v.task_path), "membership_root": str(v.membership_root)} for k, v in PROFILES.items()}, indent=2))
        return
    report = score_profile(args.profile, args.limit, args.filter_csv)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
