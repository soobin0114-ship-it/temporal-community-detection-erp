#!/usr/bin/env python3
"""Regenerate corrected diagnostics for six locked calibration profiles.

This is a scoring-only audit.  It reuses the exact locked memberships, the
corrected C6 duration implementation and the shared D3.13 symmetric node-F1
helper.  It produces:

  * primary Event-F1 reproduction and seven-type P/R/F1;
  * cumulative diagnostic ladder;
  * one-at-a-time relaxation rescues;
  * anchor event-type confusion matrices;
  * symmetric node-classification F1 and episode inflation;
  * one cross-profile, equal-precision C9 audit.

No fitting, parameter selection or held-out access occurs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_supervisor_diagnostics as diagnostics
import phase2_v4_protocol as protocol
from phase2_c7_adapter_v9_FF import predicted_episodes_to_c7
from phase2_step06_pilot5_v9_gate_FF import run_evaluator
from phase2_symmetric_node_f1 import DEFINITION_VERSION
from phase2_v9_event_f1_evaluator_FF import SEVEN_CATEGORIES, score_scenario


ROOT = Path(__file__).resolve().parents[1]
C6_ROOT = ROOT / "03_experiments" / "phase2_c6_duration_fix_rescore"
BASE = C6_ROOT / "corrected_six_profile_diagnostics"
CONFIGS = BASE / "configs"
RUNS = BASE / "runs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"
LOGS = BASE / "logs"

SOURCE_MANIFEST = (
    C6_ROOT
    / "symmetric_node_classification_f1"
    / "configs"
    / "six_profile_locked_memberships.csv"
)
MANIFEST = CONFIGS / "six_profile_locked_diagnostic_tasks.csv"
PREFLIGHT_REPORT = REPORTS / "corrected_six_profile_diagnostics_preflight.json"
FINAL_REPORT = REPORTS / "corrected_six_profile_diagnostics_report.json"

EXPECTED_COUNTS = {
    "binary_louvain": 1260,
    "binary_mucha": 630,
    "binary_dsbm_native": 378,
    "weighted_louvain": 1260,
    "weighted_mucha": 630,
    "weighted_dsbm_native": 378,
}
EXPECTED_REPEATS = {
    "binary_louvain": 10,
    "binary_mucha": 5,
    "binary_dsbm_native": 3,
    "weighted_louvain": 10,
    "weighted_mucha": 5,
    "weighted_dsbm_native": 3,
}
EXPECTED_PRIMARY = {
    "binary_louvain": 0.0829408812402009,
    "binary_mucha": 0.1052779011112344,
    "binary_dsbm_native": 0.044643782143782146,
    "weighted_louvain": 0.163017,
    "weighted_mucha": 0.15814770187434127,
    "weighted_dsbm_native": 0.20602803561253225,
}
EXPECTED_SYMMETRIC_F1 = {
    "binary_louvain": 0.39460915006926855,
    "binary_mucha": 0.5263681904873394,
    "binary_dsbm_native": 0.5777999801963747,
    "weighted_louvain": 0.5991361070491779,
    "weighted_mucha": 0.5471369442809894,
    "weighted_dsbm_native": 0.6028255358923332,
}
PRIMARY_TOLERANCE = 1e-5
NODE_F1_TOLERANCE = 5e-6
N_RULES = (
    len(diagnostics.LADDER_RULES)
    + len(diagnostics.RELAXATION_RULES)
    + len(diagnostics.ANCHOR_SENSITIVITY_RULES)
)
EVENT_TYPES = list(SEVEN_CATEGORIES)
LADDER_ORDER = [rule.name for rule in diagnostics.LADDER_RULES]


def ensure_dirs() -> None:
    for path in (CONFIGS, RUNS, TABLES, REPORTS, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for name in (
        "c6_corrected_six_profile_diagnostics.py",
        "phase2_supervisor_diagnostics.py",
        "phase2_symmetric_node_f1.py",
        "phase2_step06_pilot5_v9_gate_FF.py",
        "phase2_c7_adapter_v9_FF.py",
        "phase2_v9_event_f1_evaluator_FF.py",
    ):
        path = ROOT / "02_code" / name
        digest.update(name.encode("utf-8"))
        digest.update(require(path).read_bytes())
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def preflight() -> None:
    ensure_dirs()
    frame = pd.read_csv(require(SOURCE_MANIFEST), low_memory=False)
    required = {
        "row_id", "profile", "condition_id", "scenario_id", "split",
        "repeat_key", "membership_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Source manifest lacks {sorted(missing)}")
    if len(frame) != sum(EXPECTED_COUNTS.values()):
        raise RuntimeError(f"Expected 4536 rows, found {len(frame)}")
    if frame["row_id"].duplicated().any():
        raise RuntimeError("Duplicate row_id values")
    if set(frame["row_id"].astype(int)) != set(range(1, len(frame) + 1)):
        raise RuntimeError("row_id coverage is not contiguous")
    for profile, expected in EXPECTED_COUNTS.items():
        hit = frame.loc[frame["profile"].eq(profile)]
        if len(hit) != expected:
            raise RuntimeError(
                f"{profile}: expected {expected} rows, found {len(hit)}"
            )
        if hit["condition_id"].nunique() != 9:
            raise RuntimeError(f"{profile}: expected 9 conditions")
        if hit["scenario_id"].nunique() != 126:
            raise RuntimeError(f"{profile}: expected 126 scenarios")
        repeats = hit.groupby(["condition_id", "scenario_id"]).size()
        if not repeats.eq(EXPECTED_REPEATS[profile]).all():
            raise RuntimeError(f"{profile}: repeat coverage mismatch")
    if frame["membership_path"].astype(str).str.contains(
        "held.?out", case=False, regex=True
    ).any():
        raise RuntimeError("Held-out path detected in calibration manifest")
    bad_paths = [
        path
        for path in frame["membership_path"].map(Path)
        if not path.exists() or path.stat().st_size == 0
    ]
    if bad_paths:
        raise FileNotFoundError(
            "Missing/empty memberships:\n"
            + "\n".join(str(path) for path in bad_paths[:20])
        )

    frame = frame.sort_values("row_id").copy()
    frame["diagnostic_manifest_version"] = (
        "C6_durationfix_D3.13_symmetric_six_profile_v1"
    )
    atomic_csv(frame, MANIFEST)
    report = {
        "status": "PASS",
        "scope": "Fail-closed preflight for six locked calibration diagnostics",
        "n_rows": int(len(frame)),
        "profile_counts": {
            key: int(value)
            for key, value in frame["profile"].value_counts().to_dict().items()
        },
        "n_rules_per_task": N_RULES,
        "expected_rule_rows": int(len(frame) * N_RULES),
        "expected_per_type_rows": int(len(frame) * len(EVENT_TYPES)),
        "membership_paths_valid": True,
        "corrected_C6_tests_required_before_submission": True,
        "symmetric_node_f1_version": DEFINITION_VERSION,
        "held_out_inspected": False,
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "source_sha256": source_hash(),
    }
    atomic_json(report, PREFLIGHT_REPORT)
    print(json.dumps(report, indent=2))


def run_dir(run_id: str) -> Path:
    if not run_id or any(char not in "0123456789_-" for char in run_id):
        raise ValueError(f"Unsafe run_id: {run_id!r}")
    return RUNS / run_id


def shard_paths(run_id: str, shard_id: int, n_shards: int) -> dict[str, Path]:
    base = run_dir(run_id) / "shards"
    suffix = f"{shard_id:03d}_of_{n_shards:03d}.csv"
    return {
        "task": base / f"task_{suffix}",
        "per_type": base / f"per_type_{suffix}",
        "rules": base / f"rules_{suffix}",
        "confusion": base / f"confusion_{suffix}",
    }


def score_shard(
    run_id: str,
    shard_id: int,
    n_shards: int,
    limit: int | None = None,
) -> None:
    ensure_dirs()
    manifest = pd.read_csv(require(MANIFEST), low_memory=False)
    if shard_id < 1 or shard_id > n_shards:
        raise ValueError(f"Invalid shard {shard_id}/{n_shards}")
    shard = manifest.iloc[shard_id - 1 :: n_shards].copy()
    if limit is not None:
        shard = shard.head(limit)
    if shard.empty:
        raise RuntimeError(f"Empty shard {shard_id}/{n_shards}")

    task_rows: list[dict] = []
    per_type_rows: list[dict] = []
    rule_rows: list[dict] = []
    confusion_rows: list[dict] = []
    truth_episode_cache: dict[tuple[str, str], list] = {}
    truth_label_cache: dict[tuple[str, str], list] = {}
    code_hash = source_hash()
    manifest_hash = sha256(MANIFEST)

    for position, (_, row) in enumerate(shard.iterrows(), start=1):
        split = str(row["split"])
        scenario_id = str(row["scenario_id"])
        key = (split, scenario_id)
        if key not in truth_episode_cache:
            truth_episode_cache[key] = diagnostics.load_truth_episodes(
                split, scenario_id
            )
        if key not in truth_label_cache:
            truth_label_cache[key] = diagnostics.load_true_labels(
                split, scenario_id
            )
        membership_path = Path(str(row["membership_path"]))
        predicted_labels = diagnostics.load_membership_labels(membership_path)
        communities = diagnostics.labels_to_communities(predicted_labels)
        engine_result = run_evaluator(communities)
        predicted = predicted_episodes_to_c7(communities, engine_result)
        truth = truth_episode_cache[key]
        primary = score_scenario(predicted, truth)
        assignment = diagnostics.snapshot_assignment_summary(
            predicted_labels, truth_label_cache[key]
        )

        base = {
            "row_id": int(row["row_id"]),
            "profile": str(row["profile"]),
            "condition_id": str(row["condition_id"]),
            "scenario_id": scenario_id,
            "split": split,
            "repeat_key": int(row["repeat_key"]),
            "membership_path": str(membership_path),
            "manifest_sha256": manifest_hash,
            "source_sha256": code_hash,
        }
        strict_tp = sum(
            int(primary["per_type"][event_type]["tp"])
            for event_type in EVENT_TYPES
        )
        strict_fp = sum(
            int(primary["per_type"][event_type]["fp"])
            for event_type in EVENT_TYPES
        )
        strict_fn = sum(
            int(primary["per_type"][event_type]["fn"])
            for event_type in EVENT_TYPES
        )
        task_rows.append(
            {
                **base,
                "primary_macro_event_f1": primary["macro_event_f1"],
                "primary_strict_tp_total": strict_tp,
                "primary_strict_fp_total": strict_fp,
                "primary_strict_fn_total": strict_fn,
                "n_predicted_episodes": len(predicted),
                "n_truth_episodes": len(truth),
                "episode_inflation_ratio": (
                    len(predicted) / len(truth) if truth else math.nan
                ),
                **assignment,
                "overall_status": "PASS",
            }
        )
        for event_type in EVENT_TYPES:
            values = primary["per_type"][event_type]
            per_type_rows.append(
                {
                    **base,
                    "event_type": event_type,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1"],
                    "tp": int(values["tp"]),
                    "fp": int(values["fp"]),
                    "fn": int(values["fn"]),
                }
            )
        metrics, _, confusion = diagnostics.diagnostic_rows(
            predicted, truth, base
        )
        rule_rows.extend(metrics)
        confusion_rows.extend(confusion)
        if position % 10 == 0 or position == len(shard):
            print(
                json.dumps(
                    {
                        "status": "progress",
                        "shard": shard_id,
                        "scored": position,
                        "total": len(shard),
                    }
                )
            )

    if len(rule_rows) != len(task_rows) * N_RULES:
        raise RuntimeError("Unexpected diagnostic-rule row count")
    if len(per_type_rows) != len(task_rows) * len(EVENT_TYPES):
        raise RuntimeError("Unexpected per-type row count")
    paths = shard_paths(run_id, shard_id, n_shards)
    atomic_csv(pd.DataFrame(task_rows), paths["task"])
    atomic_csv(pd.DataFrame(per_type_rows), paths["per_type"])
    atomic_csv(pd.DataFrame(rule_rows), paths["rules"])
    atomic_csv(pd.DataFrame(confusion_rows), paths["confusion"])
    print(
        json.dumps(
            {
                "status": "PASS",
                "run_id": run_id,
                "shard_id": shard_id,
                "n_shards": n_shards,
                "n_task_rows": len(task_rows),
                "n_per_type_rows": len(per_type_rows),
                "n_rule_rows": len(rule_rows),
                "n_confusion_rows": len(confusion_rows),
            }
        )
    )


def merge(run_id: str, n_shards: int) -> None:
    ensure_dirs()
    kinds = ("task", "per_type", "rules", "confusion")
    frames: dict[str, list[pd.DataFrame]] = {kind: [] for kind in kinds}
    for shard_id in range(1, n_shards + 1):
        paths = shard_paths(run_id, shard_id, n_shards)
        for kind in kinds:
            frames[kind].append(
                pd.read_csv(require(paths[kind]), low_memory=False)
            )
    merged = {
        kind: pd.concat(parts, ignore_index=True)
        for kind, parts in frames.items()
    }
    expected = sum(EXPECTED_COUNTS.values())
    if len(merged["task"]) != expected:
        raise RuntimeError(
            f"Expected {expected} task rows, found {len(merged['task'])}"
        )
    if merged["task"]["row_id"].duplicated().any():
        raise RuntimeError("Duplicate task row_id after merge")
    if len(merged["per_type"]) != expected * len(EVENT_TYPES):
        raise RuntimeError("Per-type merge coverage failure")
    if merged["per_type"].duplicated(["row_id", "event_type"]).any():
        raise RuntimeError("Duplicate row/event_type after merge")
    if len(merged["rules"]) != expected * N_RULES:
        raise RuntimeError("Rule merge coverage failure")
    if merged["rules"].duplicated(
        ["row_id", "rule_family", "diagnostic_rule"]
    ).any():
        raise RuntimeError("Duplicate row/rule after merge")
    expected_manifest_hash = sha256(MANIFEST)
    expected_source_hash = source_hash()
    for kind, frame in merged.items():
        if set(frame["manifest_sha256"].astype(str)) != {
            expected_manifest_hash
        }:
            raise RuntimeError(f"{kind}: stale or mixed manifest hash")
        if set(frame["source_sha256"].astype(str)) != {
            expected_source_hash
        }:
            raise RuntimeError(f"{kind}: stale or mixed source hash")
        atomic_csv(frame, TABLES / f"six_profile_{kind}_task.csv")
    report = {
        "status": "PASS",
        "run_id": run_id,
        "n_shards": n_shards,
        "n_task_rows": int(len(merged["task"])),
        "n_per_type_rows": int(len(merged["per_type"])),
        "n_rule_rows": int(len(merged["rules"])),
        "n_confusion_rows": int(len(merged["confusion"])),
        "manifest_sha256": expected_manifest_hash,
        "source_sha256": expected_source_hash,
    }
    atomic_json(report, REPORTS / "corrected_six_profile_merge_report.json")
    print(json.dumps(report, indent=2))


def hierarchical(
    frame: pd.DataFrame,
    metrics: list[str],
    extra: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = [metric for metric in metrics if metric in frame.columns]
    id_columns = ["profile", "condition_id", "scenario_id", *extra]
    long = frame.melt(
        id_vars=id_columns,
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    scenario = long.groupby(
        [*id_columns, "metric"], as_index=False, dropna=False
    ).agg(
        repeat_median=("value", "median"),
        n_repeats=("value", "count"),
    )
    condition = scenario.groupby(
        ["profile", "condition_id", *extra, "metric"],
        as_index=False,
        dropna=False,
    ).agg(
        condition_mean=("repeat_median", "mean"),
        n_scenarios=("scenario_id", "nunique"),
        min_repeats=("n_repeats", "min"),
        max_repeats=("n_repeats", "max"),
    )
    macro = condition.groupby(
        ["profile", *extra, "metric"],
        as_index=False,
        dropna=False,
    ).agg(
        c9_equal_condition_mean=("condition_mean", "mean"),
        worst_condition=("condition_mean", "min"),
        best_condition=("condition_mean", "max"),
        n_conditions=("condition_id", "nunique"),
    )
    return scenario, condition, macro


def scalar(
    frame: pd.DataFrame,
    profile: str,
    metric: str,
    rule: str | None = None,
) -> float:
    hit = frame.loc[
        frame["profile"].eq(profile) & frame["metric"].eq(metric)
    ]
    if rule is not None:
        hit = hit.loc[hit["diagnostic_rule"].eq(rule)]
    if len(hit) != 1:
        raise RuntimeError(
            f"Expected one scalar for {profile}/{metric}/{rule}; got {len(hit)}"
        )
    return float(hit.iloc[0]["c9_equal_condition_mean"])


def confusion_c9(
    raw: pd.DataFrame,
    tasks: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_columns = [
        "row_id", "profile", "condition_id", "scenario_id"
    ]
    runs = tasks[run_columns].drop_duplicates()
    true_levels = [*EVENT_TYPES, "UNMATCHED_FP"]
    predicted_levels = [*EVENT_TYPES, "UNMATCHED_FN"]
    cells = pd.MultiIndex.from_product(
        [true_levels, predicted_levels],
        names=["true_type", "pred_type"],
    ).to_frame(index=False)
    full = runs.merge(cells, how="cross")
    observed = raw.groupby(
        [*run_columns, "true_type", "pred_type"], as_index=False
    )["count"].sum()
    full = full.merge(
        observed,
        on=[*run_columns, "true_type", "pred_type"],
        how="left",
    )
    full["count"] = full["count"].fillna(0.0)
    scenario = full.groupby(
        [
            "profile", "condition_id", "scenario_id",
            "true_type", "pred_type",
        ],
        as_index=False,
    ).agg(
        repeat_median_count=("count", "median"),
        n_repeats=("count", "count"),
    )
    condition = scenario.groupby(
        ["profile", "condition_id", "true_type", "pred_type"],
        as_index=False,
    ).agg(
        condition_mean_count=("repeat_median_count", "mean"),
        n_scenarios=("scenario_id", "nunique"),
    )
    macro = condition.groupby(
        ["profile", "true_type", "pred_type"], as_index=False
    ).agg(
        c9_expected_count_per_run=("condition_mean_count", "mean"),
        n_conditions=("condition_id", "nunique"),
    )
    macro["row_total"] = macro.groupby(
        ["profile", "true_type"]
    )["c9_expected_count_per_run"].transform("sum")
    macro["row_share"] = np.where(
        macro["row_total"] > 0,
        macro["c9_expected_count_per_run"] / macro["row_total"],
        np.nan,
    )
    wide = macro.pivot(
        index=["profile", "true_type"],
        columns="pred_type",
        values="c9_expected_count_per_run",
    ).reset_index()
    return macro, wide


def summarise() -> None:
    ensure_dirs()
    task = pd.read_csv(
        require(TABLES / "six_profile_task_task.csv"), low_memory=False
    )
    per_type = pd.read_csv(
        require(TABLES / "six_profile_per_type_task.csv"), low_memory=False
    )
    rules = pd.read_csv(
        require(TABLES / "six_profile_rules_task.csv"), low_memory=False
    )
    confusion = pd.read_csv(
        require(TABLES / "six_profile_confusion_task.csv"), low_memory=False
    )
    task_s, task_c, task_m = hierarchical(
        task,
        [
            "primary_macro_event_f1",
            "n_predicted_episodes",
            "n_truth_episodes",
            "episode_inflation_ratio",
            "mean_assignment_macro_f1",
            "median_assignment_macro_f1",
        ],
        [],
    )
    type_s, type_c, type_m = hierarchical(
        per_type, ["precision", "recall", "f1"], ["event_type"]
    )
    rule_s, rule_c, rule_m = hierarchical(
        rules,
        [
            "pooled_f1", "precision", "recall",
            "mean_abs_onset_error", "median_abs_onset_error", "onset_iqr",
            "early_share", "on_time_share", "late_share",
            "mean_participant_jaccard", "median_participant_jaccard",
            "direction_agreement_rate",
        ],
        ["rule_family", "diagnostic_rule"],
    )
    outputs = {
        "task_scenario": task_s,
        "task_condition": task_c,
        "task_macro": task_m,
        "per_type_scenario": type_s,
        "per_type_condition": type_c,
        "per_type_macro": type_m,
        "rules_scenario": rule_s,
        "rules_condition": rule_c,
        "rules_macro": rule_m,
    }
    for name, frame in outputs.items():
        atomic_csv(frame, TABLES / f"six_profile_{name}.csv")

    ladder = rule_m.loc[
        rule_m["rule_family"].eq("ladder")
        & rule_m["metric"].eq("pooled_f1")
    ].copy()
    ladder["stage_order"] = ladder["diagnostic_rule"].map(
        {name: index for index, name in enumerate(LADDER_ORDER)}
    )
    ladder = ladder.sort_values(["profile", "stage_order"])
    ladder["drop_from_previous"] = ladder.groupby(
        "profile"
    )["c9_equal_condition_mean"].transform(
        lambda values: values.shift(1) - values
    )
    ladder["anchor_f1"] = ladder.groupby(
        "profile"
    )["c9_equal_condition_mean"].transform("first")
    ladder["retained_fraction_of_anchor"] = np.where(
        ladder["anchor_f1"] > 0,
        ladder["c9_equal_condition_mean"] / ladder["anchor_f1"],
        np.nan,
    )
    atomic_csv(ladder, TABLES / "six_profile_c9_ladder_headline.csv")

    relax = rule_m.loc[
        rule_m["rule_family"].eq("single_relaxation")
        & rule_m["metric"].eq("pooled_f1")
    ].copy()
    l4 = ladder.loc[
        ladder["diagnostic_rule"].eq("L4_overlap_tightened"),
        ["profile", "c9_equal_condition_mean"],
    ].rename(
        columns={"c9_equal_condition_mean": "l4_fully_constrained_f1"}
    )
    relax = relax.merge(l4, on="profile", how="left", validate="many_to_one")
    relax["f1_rescued_vs_l4"] = (
        relax["c9_equal_condition_mean"]
        - relax["l4_fully_constrained_f1"]
    )
    atomic_csv(
        relax, TABLES / "six_profile_c9_single_relaxation_headline.csv"
    )

    confusion_long, confusion_wide = confusion_c9(confusion, task)
    atomic_csv(
        confusion_long, TABLES / "six_profile_c9_anchor_confusion_long.csv"
    )
    atomic_csv(
        confusion_wide, TABLES / "six_profile_c9_anchor_confusion_matrix.csv"
    )

    validation = []
    for profile in EXPECTED_COUNTS:
        primary = scalar(
            task_m, profile, "primary_macro_event_f1"
        )
        symmetric_f1 = scalar(
            task_m, profile, "mean_assignment_macro_f1"
        )
        primary_delta = abs(primary - EXPECTED_PRIMARY[profile])
        node_delta = abs(symmetric_f1 - EXPECTED_SYMMETRIC_F1[profile])
        validation.append(
            {
                "profile": profile,
                "primary_macro_event_f1": primary,
                "expected_primary_macro_event_f1": EXPECTED_PRIMARY[profile],
                "primary_abs_delta": primary_delta,
                "symmetric_node_f1": symmetric_f1,
                "expected_symmetric_node_f1": EXPECTED_SYMMETRIC_F1[
                    profile
                ],
                "symmetric_node_f1_abs_delta": node_delta,
                "status": (
                    "PASS"
                    if primary_delta <= PRIMARY_TOLERANCE
                    and node_delta <= NODE_F1_TOLERANCE
                    else "FAIL"
                ),
            }
        )
    if any(row["status"] != "PASS" for row in validation):
        raise RuntimeError(
            "Primary Event-F1 or symmetric node-F1 reproduction failed:\n"
            + json.dumps(validation, indent=2)
        )
    validation_frame = pd.DataFrame(validation)
    atomic_csv(
        validation_frame,
        TABLES / "six_profile_cross_method_reproduction_audit.csv",
    )
    report = {
        "status": "PASS",
        "scope": (
            "Corrected C6 ladder, single relaxation, anchor confusion and "
            "D3.13 symmetric node-F1 for six locked calibration profiles"
        ),
        "aggregation": (
            "repeat median -> scenario -> condition mean -> "
            "equal nine-condition macro mean"
        ),
        "n_task_rows": int(len(task)),
        "n_per_type_rows": int(len(per_type)),
        "n_rule_rows": int(len(rules)),
        "n_profiles": int(task["profile"].nunique()),
        "n_scenarios_per_profile": 126,
        "n_conditions_per_profile": 9,
        "primary_and_symmetric_reproduction": validation,
        "symmetric_node_f1_version": DEFINITION_VERSION,
        "corrected_C6_duration_used": True,
        "fits_reused": True,
        "parameter_reselection": False,
        "held_out_inspected": False,
        "post_hoc_diagnostic_disclosure": (
            "The diagnostic ladder, relaxations and anchor confusion explain "
            "locked calibration behaviour and are not selection outcomes."
        ),
        "tables": {
            "ladder": str(
                TABLES / "six_profile_c9_ladder_headline.csv"
            ),
            "single_relaxation": str(
                TABLES / "six_profile_c9_single_relaxation_headline.csv"
            ),
            "anchor_confusion": str(
                TABLES / "six_profile_c9_anchor_confusion_matrix.csv"
            ),
            "event_type": str(TABLES / "six_profile_per_type_macro.csv"),
            "condition": str(TABLES / "six_profile_task_condition.csv"),
            "reproduction_audit": str(
                TABLES / "six_profile_cross_method_reproduction_audit.csv"
            ),
        },
        "hashes": {
            name: sha256(path)
            for name, path in {
                "ladder": TABLES / "six_profile_c9_ladder_headline.csv",
                "single_relaxation": (
                    TABLES
                    / "six_profile_c9_single_relaxation_headline.csv"
                ),
                "anchor_confusion": (
                    TABLES / "six_profile_c9_anchor_confusion_matrix.csv"
                ),
                "event_type": TABLES / "six_profile_per_type_macro.csv",
                "condition": TABLES / "six_profile_task_condition.csv",
            }.items()
        },
    }
    atomic_json(report, FINAL_REPORT)
    print(json.dumps(report, indent=2))


def self_test() -> None:
    from phase2_symmetric_node_f1 import self_test as node_f1_self_test

    node_f1_self_test()
    if N_RULES != 15:
        raise AssertionError(f"Expected 15 diagnostic rules, found {N_RULES}")
    if len(EVENT_TYPES) != 7:
        raise AssertionError(f"Expected seven event types, found {EVENT_TYPES}")
    toy = pd.DataFrame(
        [
            {
                "profile": "p",
                "condition_id": "a",
                "scenario_id": "a1",
                "metric_value": 0.8,
            },
            {
                "profile": "p",
                "condition_id": "a",
                "scenario_id": "a1",
                "metric_value": 1.0,
            },
            {
                "profile": "p",
                "condition_id": "b",
                "scenario_id": "b1",
                "metric_value": 0.4,
            },
        ]
    )
    _, _, macro = hierarchical(toy, ["metric_value"], [])
    value = float(macro.iloc[0]["c9_equal_condition_mean"])
    if not np.isclose(value, 0.65):
        raise AssertionError(f"C9 hierarchy self-test failed: {value}")
    print("ALL SIX-PROFILE CORRECTED DIAGNOSTIC TESTS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "self-test", "preflight", "score-shard", "merge", "summarise",
        ],
    )
    parser.add_argument("--run-id")
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--n-shards", type=int, default=120)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "preflight":
        preflight()
    elif args.command == "score-shard":
        if args.run_id is None or args.shard_id is None:
            raise RuntimeError("--run-id and --shard-id are required")
        score_shard(
            args.run_id, args.shard_id, args.n_shards, args.limit
        )
    elif args.command == "merge":
        if args.run_id is None:
            raise RuntimeError("--run-id is required")
        merge(args.run_id, args.n_shards)
    else:
        summarise()


if __name__ == "__main__":
    main()

