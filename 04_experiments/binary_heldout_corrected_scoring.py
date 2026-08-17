#!/usr/bin/env python3
"""Score locked binary held-out memberships with the corrected evaluator.

The script is intentionally scoring-only:
  * Louvain gamma=0.60, ten preserved repeats per scenario;
  * Mucha gamma=0.60 and alpha=0.25, five preserved repeats;
  * dynSBM native ICL over Q=2..12, three preserved external runs;
  * fixed-Q=5 dynSBM synthetic-only comparator, reusing the same fits.

It freezes the calibration provenance before opening held-out outcomes, checks
all blind-fit outputs, selects dynSBM Q only by the predeclared ICL rule, and
then computes the primary and diagnostic outputs with corrected C6 and the
D3.13 symmetric node-F1 definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import c6_corrected_six_profile_diagnostics as common
import dsbm_weighted_expanded_native_corrected as snapshot_util
import phase2_supervisor_diagnostics as diagnostics
import phase2_v4_protocol as protocol
from phase2_c7_adapter_v9_FF import predicted_episodes_to_c7
from phase2_step06_pilot5_v9_gate_FF import run_evaluator
from phase2_symmetric_node_f1 import DEFINITION_VERSION
from phase2_v9_event_f1_evaluator_FF import SEVEN_CATEGORIES, score_scenario


ROOT = Path(__file__).resolve().parents[1]
FIT_ROOT = (
    ROOT / "03_experiments" / "phase2_binary_heldout_blind_fit"
)
BASE = ROOT / "03_experiments" / "phase2_binary_heldout_corrected_scoring"
CONFIGS = BASE / "configs"
RUNS = BASE / "runs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"
LOGS = BASE / "logs"

LOUVAIN_TASKS = FIT_ROOT / "configs" / "binary_heldout_louvain_fit_tasks.csv"
MUCHA_TASKS = FIT_ROOT / "configs" / "binary_heldout_mucha_fit_tasks.csv"
DSBM_TASKS = FIT_ROOT / "configs" / "binary_heldout_dsbm_q_tasks.csv"

MANIFEST = CONFIGS / "binary_heldout_locked_memberships.csv"
FREEZE_REPORT = (
    ROOT
    / "03_experiments"
    / "phase2_integrated_protocol_lock"
    / "reports"
    / "integrated_protocol_lock.json"
)
PREFLIGHT_REPORT = REPORTS / "binary_heldout_scoring_preflight.json"
FINAL_REPORT = REPORTS / "binary_heldout_corrected_scoring_report.json"

CALIBRATION_REPORT = (
    ROOT
    / "03_experiments"
    / "phase2_c6_duration_fix_rescore"
    / "corrected_six_profile_diagnostics"
    / "reports"
    / "corrected_six_profile_diagnostics_report.json"
)
SYMMETRIC_REPORT = (
    ROOT
    / "03_experiments"
    / "phase2_c6_duration_fix_rescore"
    / "symmetric_node_classification_f1"
    / "reports"
    / "symmetric_node_f1_report.json"
)

PROFILES = [
    "binary_louvain",
    "binary_mucha",
    "binary_dsbm_native",
    "binary_dsbm_qcal",
]
PRIMARY_PROFILES = PROFILES[:3]
SECONDARY_PROFILES = ["binary_dsbm_qcal"]
OUTPUT_PREFIX = "binary_heldout"
TRACK_LABEL = "binary"
PAIRED_CONTRASTS = (
    ("binary_mucha", "binary_louvain"),
    ("binary_dsbm_native", "binary_louvain"),
    ("binary_dsbm_native", "binary_mucha"),
    ("binary_dsbm_qcal", "binary_dsbm_native"),
)
EXPECTED_COUNTS = {
    "binary_louvain": 540,
    "binary_mucha": 270,
    "binary_dsbm_native": 162,
    "binary_dsbm_qcal": 162,
}
EXPECTED_REPEATS = {
    "binary_louvain": 10,
    "binary_mucha": 5,
    "binary_dsbm_native": 3,
    "binary_dsbm_qcal": 3,
}
EVENT_TYPES = list(SEVEN_CATEGORIES)
N_RULES = (
    len(diagnostics.LADDER_RULES)
    + len(diagnostics.RELAXATION_RULES)
    + len(diagnostics.ANCHOR_SENSITIVITY_RULES)
)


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
        "binary_heldout_corrected_scoring.py",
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


def task_summary(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(require(path), low_memory=False)
    if frame.empty:
        raise RuntimeError(f"Empty task summary: {path}")
    return frame


def load_json(path: Path) -> dict:
    return json.loads(require(path).read_text(encoding="utf-8"))


def check_calibration_freeze() -> dict:
    integrated = load_json(FREEZE_REPORT)
    if integrated.get("status") != "PASS":
        raise RuntimeError("Integrated protocol lock is not PASS")
    if integrated.get("held_out_open_authorized") is not True:
        raise RuntimeError("Integrated protocol lock does not authorize held-out")
    locks = integrated.get("method_locks", {}).get("binary", {})
    if not math.isclose(float(locks["louvain"]["gamma"]), 0.60):
        raise RuntimeError("Integrated binary Louvain lock mismatch")
    if not (
        math.isclose(float(locks["mucha"]["gamma"]), 0.60)
        and math.isclose(float(locks["mucha"]["alpha"]), 0.25)
    ):
        raise RuntimeError("Integrated binary Mucha lock mismatch")
    if (
        int(locks["dsbm_native"]["Q_min"]) != 2
        or int(locks["dsbm_native"]["Q_max"]) != 12
        or int(locks["dsbm_qcal_secondary"]["Q"]) != 5
    ):
        raise RuntimeError("Integrated binary dynSBM lock mismatch")
    calibration = load_json(CALIBRATION_REPORT)
    symmetric = load_json(SYMMETRIC_REPORT)
    if calibration.get("status") != "PASS":
        raise RuntimeError("Corrected six-profile calibration report is not PASS")
    if symmetric.get("status") != "PASS":
        raise RuntimeError("Symmetric node-F1 report is not PASS")
    if calibration.get("held_out_inspected") is not False:
        raise RuntimeError("Calibration report does not preserve blind status")
    if calibration.get("symmetric_node_f1_version") != DEFINITION_VERSION:
        raise RuntimeError("Symmetric node-F1 version mismatch")
    reproduced = {
        row["profile"]: row
        for row in calibration["primary_and_symmetric_reproduction"]
    }
    if set(PROFILES[:3]) - set(reproduced):
        raise RuntimeError("Binary calibration profiles missing from lock report")
    freeze = {
        "status": "PASS",
        "scope": "Binary primary held-out scoring configuration",
        "locked_methods": {
            "binary_louvain": {
                "gamma": 0.60,
                "stochastic_repeats": 10,
            },
            "binary_mucha": {
                "gamma": 0.60,
                "alpha": 0.25,
                "stochastic_repeats": 5,
            },
            "binary_dsbm_native": {
                "Q_values": list(range(2, 13)),
                "selection": (
                    "maximum ICL; exact/near tie within 1e-8 selects smaller Q"
                ),
                "external_runs": 3,
                "nstart": 5,
            },
            "binary_dsbm_qcal": {
                "fixed_Q": 5,
                "external_runs": 3,
                "refit": False,
                "role": "synthetic-only secondary comparator",
            },
        },
        "primary_outcome": (
            "run-level seven-type macro Event-F1 followed by C9"
        ),
        "diagnostic_rules": {
            "ladder": [rule.__dict__ for rule in diagnostics.LADDER_RULES],
            "single_relaxation": [
                rule.__dict__ for rule in diagnostics.RELAXATION_RULES
            ],
            "anchor_sensitivity": [
                rule.__dict__ for rule in diagnostics.ANCHOR_SENSITIVITY_RULES
            ],
        },
        "aggregation": (
            "repeat median -> scenario -> condition mean -> "
            "equal nine-condition macro mean"
        ),
        "symmetric_node_f1_version": DEFINITION_VERSION,
        "calibration_primary_and_symmetric_values": {
            profile: {
                "primary_macro_event_f1": reproduced[profile][
                    "primary_macro_event_f1"
                ],
                "symmetric_node_f1": reproduced[profile][
                    "symmetric_node_f1"
                ],
            }
            for profile in PROFILES[:3]
        },
        "integrated_protocol_lock": str(FREEZE_REPORT),
        "integrated_protocol_lock_sha256": sha256(FREEZE_REPORT),
        "calibration_report": str(CALIBRATION_REPORT),
        "calibration_report_sha256": sha256(CALIBRATION_REPORT),
        "symmetric_report": str(SYMMETRIC_REPORT),
        "symmetric_report_sha256": sha256(SYMMETRIC_REPORT),
        "scoring_source_sha256": source_hash(),
        "parameter_reselection_after_heldout": False,
    }
    return freeze


def louvain_rows() -> pd.DataFrame:
    tasks = pd.read_csv(require(LOUVAIN_TASKS), low_memory=False)
    if len(tasks) != 54 or not np.allclose(tasks["gamma"], 0.60):
        raise RuntimeError("Louvain held-out task lock mismatch")
    rows = []
    for task in tasks.itertuples(index=False):
        summary_path = (
            FIT_ROOT
            / "louvain"
            / "task_results"
            / f"task_{int(task.task_index):04d}_summary.csv"
        )
        summary = task_summary(summary_path)
        if len(summary) != 10 or not summary["overall_status"].eq("PASS").all():
            raise RuntimeError(f"Louvain fit integrity failed: {summary_path}")
        if not np.allclose(summary["gamma"], 0.60):
            raise RuntimeError(f"Louvain gamma mismatch: {summary_path}")
        for item in summary.itertuples(index=False):
            membership = Path(str(item.membership_path))
            if not membership.is_absolute():
                membership = ROOT / membership
            rows.append(
                {
                    "profile": "binary_louvain",
                    "condition_id": str(task.condition_id),
                    "scenario_id": str(task.scenario_id),
                    "split": "test",
                    "repeat_key": int(item.algorithm_seed),
                    "membership_path": str(membership),
                    "fit_task_index": int(task.task_index),
                    "selected_Q": np.nan,
                    "selection_value": np.nan,
                }
            )
    return pd.DataFrame(rows)


def mucha_rows() -> pd.DataFrame:
    tasks = pd.read_csv(require(MUCHA_TASKS), low_memory=False)
    if len(tasks) != 270:
        raise RuntimeError("Expected 270 Mucha held-out tasks")
    if not np.allclose(tasks["gamma"], 0.60) or not np.allclose(
        tasks["alpha"], 0.25
    ):
        raise RuntimeError("Mucha held-out parameter lock mismatch")
    rows = []
    for task in tasks.itertuples(index=False):
        summary_path = (
            FIT_ROOT
            / "mucha"
            / "task_results"
            / f"task_{int(task.task_index):04d}_summary.csv"
        )
        summary = task_summary(summary_path)
        if len(summary) != 1 or str(
            summary.iloc[0].get("overall_status", "")
        ) != "PASS":
            raise RuntimeError(f"Mucha fit integrity failed: {summary_path}")
        membership = (
            FIT_ROOT
            / "mucha"
            / "memberships"
            / f"task_{int(task.task_index):04d}_membership.csv"
        )
        rows.append(
            {
                "profile": "binary_mucha",
                "condition_id": str(task.condition_id),
                "scenario_id": str(task.scenario_id),
                "split": "test",
                "repeat_key": int(task.repeat_id),
                "membership_path": str(membership),
                "fit_task_index": int(task.task_index),
                "selected_Q": np.nan,
                "selection_value": np.nan,
            }
        )
    return pd.DataFrame(rows)


def dsbm_rows() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tasks = pd.read_csv(require(DSBM_TASKS), low_memory=False)
    if len(tasks) != 1782:
        raise RuntimeError("Expected 1,782 dynSBM held-out Q tasks")
    if sorted(tasks["Q"].astype(int).unique()) != list(range(2, 13)):
        raise RuntimeError("dynSBM Q grid is not Q=2..12")
    summary_rows = []
    for task in tasks.itertuples(index=False):
        path = (
            FIT_ROOT
            / "dsbm"
            / "q_task_results"
            / (
                f"task_{int(task.task_index):04d}_"
                f"repeat_{int(task.repeat_task_index):04d}_"
                f"Q{int(task.Q):02d}_summary.csv"
            )
        )
        summary = task_summary(path)
        if len(summary) != 1:
            raise RuntimeError(f"Expected one dynSBM summary row: {path}")
        row = summary.iloc[0].to_dict()
        if str(row.get("overall_status", "")) != "PASS":
            raise RuntimeError(f"Non-PASS dynSBM fit: {path}")
        if not np.isfinite(float(row["ICL"])):
            raise RuntimeError(f"Non-finite dynSBM ICL: {path}")
        summary_rows.append(row)
    all_q = pd.DataFrame(summary_rows)
    selected_rows = []
    qcal_rows = []
    audit_rows = []
    for repeat_task_index, group in all_q.groupby("repeat_task_index"):
        group = group.copy()
        if sorted(group["Q"].astype(int).unique()) != list(range(2, 13)):
            raise RuntimeError(
                f"Incomplete Q sweep for repeat_task_index={repeat_task_index}"
            )
        best_icl = float(group["ICL"].max())
        tied = group.loc[
            (group["ICL"].astype(float) - best_icl).abs().le(1e-8)
        ].sort_values("Q")
        selected = tied.iloc[0]
        membership = Path(str(selected["membership_path"]))
        if not membership.is_absolute():
            membership = ROOT / membership
        selected_rows.append(
            {
                "profile": "binary_dsbm_native",
                "condition_id": str(selected["condition_id"]),
                "scenario_id": str(selected["scenario_id"]),
                "split": "test",
                "repeat_key": int(selected["external_run_id"]),
                "membership_path": str(membership),
                "fit_task_index": int(selected["task_index"]),
                "selected_Q": int(selected["Q"]),
                "selection_value": best_icl,
            }
        )
        q5 = group.loc[group["Q"].astype(int).eq(5)]
        if len(q5) != 1:
            raise RuntimeError(
                f"Expected exactly one Q=5 fit for repeat_task_index={repeat_task_index}"
            )
        q5 = q5.iloc[0]
        q5_membership = Path(str(q5["membership_path"]))
        if not q5_membership.is_absolute():
            q5_membership = ROOT / q5_membership
        qcal_rows.append(
            {
                "profile": "binary_dsbm_qcal",
                "condition_id": str(q5["condition_id"]),
                "scenario_id": str(q5["scenario_id"]),
                "split": "test",
                "repeat_key": int(q5["external_run_id"]),
                "membership_path": str(q5_membership),
                "fit_task_index": int(q5["task_index"]),
                "selected_Q": 5,
                "selection_value": float(q5["ICL"]),
            }
        )
        ordered = group.sort_values(
            ["ICL", "Q"], ascending=[False, True]
        )
        second = ordered.iloc[1]
        audit_rows.append(
            {
                "repeat_task_index": int(repeat_task_index),
                "scenario_id": str(selected["scenario_id"]),
                "condition_id": str(selected["condition_id"]),
                "external_run_id": int(selected["external_run_id"]),
                "selected_Q": int(selected["Q"]),
                "selected_ICL": best_icl,
                "second_best_Q": int(second["Q"]),
                "ICL_gap_best_minus_second": (
                    best_icl - float(second["ICL"])
                ),
                "selected_membership_path": str(membership),
            }
        )
    return (
        pd.DataFrame(selected_rows),
        pd.DataFrame(qcal_rows),
        pd.DataFrame(audit_rows),
    )


def preflight() -> None:
    ensure_dirs()
    freeze = check_calibration_freeze()
    dsbm, dsbm_qcal, dsbm_audit = dsbm_rows()
    frames = [louvain_rows(), mucha_rows(), dsbm, dsbm_qcal]
    manifest = pd.concat(frames, ignore_index=True)
    manifest.insert(0, "row_id", np.arange(1, len(manifest) + 1))
    for profile, expected in EXPECTED_COUNTS.items():
        hit = manifest.loc[manifest["profile"].eq(profile)]
        if len(hit) != expected:
            raise RuntimeError(
                f"{profile}: expected {expected}, found {len(hit)}"
            )
        if hit["condition_id"].nunique() != 9:
            raise RuntimeError(f"{profile}: expected nine conditions")
        if hit["scenario_id"].nunique() != 54:
            raise RuntimeError(f"{profile}: expected 54 scenarios")
        scenario_counts = hit.groupby(
            ["condition_id", "scenario_id"]
        ).size()
        if not scenario_counts.eq(EXPECTED_REPEATS[profile]).all():
            raise RuntimeError(f"{profile}: repeat coverage mismatch")
    if manifest.duplicated(
        ["profile", "scenario_id", "repeat_key"]
    ).any():
        raise RuntimeError("Duplicate profile/scenario/repeat membership")
    missing = [
        path
        for path in manifest["membership_path"].map(Path)
        if not path.exists() or path.stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            "Missing/empty held-out memberships:\n"
            + "\n".join(str(path) for path in missing[:30])
        )
    manifest["freeze_sha256"] = sha256(FREEZE_REPORT)
    manifest["source_sha256"] = source_hash()
    common.atomic_csv(manifest, MANIFEST)
    common.atomic_csv(
        dsbm_audit, TABLES / "binary_heldout_dsbm_native_Q_selection.csv"
    )
    report = {
        "status": "PASS",
        "scope": "Fail-closed preflight for locked binary held-out scoring",
        "held_out_scoring_authorized": True,
        "integrated_config_freeze_status": freeze["status"],
        "n_test_scenarios": 54,
        "n_conditions": 9,
        "profile_counts": {
            key: int(value)
            for key, value in manifest["profile"].value_counts().to_dict().items()
        },
        "n_rows": int(len(manifest)),
        "n_expected_per_type_rows": int(
            len(manifest) * len(EVENT_TYPES)
        ),
        "n_expected_rule_rows": int(len(manifest) * N_RULES),
        "all_blind_fit_outputs_PASS": True,
        "all_membership_paths_valid": True,
        "dsbm_selected_Q_distribution": {
            str(q): int((dsbm["selected_Q"] == q).sum())
            for q in range(2, 13)
        },
        "dsbm_qcal_fixed_Q": 5,
        "dsbm_qcal_refit": False,
        "symmetric_node_f1_version": DEFINITION_VERSION,
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "freeze_report": str(FREEZE_REPORT),
        "freeze_sha256": sha256(FREEZE_REPORT),
        "source_sha256": source_hash(),
    }
    common.atomic_json(report, PREFLIGHT_REPORT)
    print(json.dumps(report, indent=2))


def run_dir(run_id: str) -> Path:
    if not run_id or any(c not in "0123456789_-" for c in run_id):
        raise ValueError(f"Unsafe run_id: {run_id!r}")
    return RUNS / run_id


def shard_paths(run_id: str, shard_id: int, n_shards: int) -> dict[str, Path]:
    root = run_dir(run_id) / "shards"
    suffix = f"{shard_id:03d}_of_{n_shards:03d}.csv"
    return {
        "task": root / f"task_{suffix}",
        "per_type": root / f"per_type_{suffix}",
        "rules": root / f"rules_{suffix}",
        "confusion": root / f"confusion_{suffix}",
    }


def score_shard(
    run_id: str,
    shard_id: int,
    n_shards: int,
    limit: int | None = None,
) -> None:
    manifest = pd.read_csv(require(MANIFEST), low_memory=False)
    if shard_id < 1 or shard_id > n_shards:
        raise ValueError(f"Invalid shard {shard_id}/{n_shards}")
    shard = manifest.iloc[shard_id - 1 :: n_shards].copy()
    if limit is not None:
        shard = shard.head(limit)
    if shard.empty:
        raise RuntimeError(f"Empty shard {shard_id}/{n_shards}")
    task_rows, type_rows, rule_rows, confusion_rows = [], [], [], []
    truth_episode_cache, truth_label_cache = {}, {}
    manifest_hash = sha256(MANIFEST)
    code_hash = source_hash()

    for position, (_, row) in enumerate(shard.iterrows(), start=1):
        key = (str(row["split"]), str(row["scenario_id"]))
        if key not in truth_episode_cache:
            truth_episode_cache[key] = diagnostics.load_truth_episodes(*key)
        if key not in truth_label_cache:
            truth_label_cache[key] = diagnostics.load_true_labels(*key)
        membership = Path(str(row["membership_path"]))
        predicted_labels = diagnostics.load_membership_labels(membership)
        communities = diagnostics.labels_to_communities(predicted_labels)
        engine_result = run_evaluator(communities)
        predicted = predicted_episodes_to_c7(communities, engine_result)
        truth = truth_episode_cache[key]
        primary = score_scenario(predicted, truth)
        assignment = diagnostics.snapshot_assignment_summary(
            predicted_labels, truth_label_cache[key]
        )
        snapshot = snapshot_util.snapshot_metrics(
            predicted_labels, truth_label_cache[key]
        )
        base = {
            "row_id": int(row["row_id"]),
            "profile": str(row["profile"]),
            "condition_id": str(row["condition_id"]),
            "scenario_id": str(row["scenario_id"]),
            "split": "test",
            "repeat_key": int(row["repeat_key"]),
            "membership_path": str(membership),
            "selected_Q": row["selected_Q"],
            "manifest_sha256": manifest_hash,
            "source_sha256": code_hash,
        }
        task_rows.append(
            {
                **base,
                "primary_macro_event_f1": primary["macro_event_f1"],
                "n_predicted_episodes": len(predicted),
                "n_truth_episodes": len(truth),
                "episode_inflation_ratio": (
                    len(predicted) / len(truth) if truth else math.nan
                ),
                **snapshot,
                **assignment,
                "overall_status": "PASS",
            }
        )
        for event_type in EVENT_TYPES:
            values = primary["per_type"][event_type]
            type_rows.append(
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
        rules, _, confusion = diagnostics.diagnostic_rows(
            predicted, truth, base
        )
        rule_rows.extend(rules)
        confusion_rows.extend(confusion)
        if position % 5 == 0 or position == len(shard):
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
    if len(type_rows) != len(task_rows) * 7:
        raise RuntimeError("Held-out per-type row count mismatch")
    if len(rule_rows) != len(task_rows) * N_RULES:
        raise RuntimeError("Held-out diagnostic-rule row count mismatch")
    paths = shard_paths(run_id, shard_id, n_shards)
    common.atomic_csv(pd.DataFrame(task_rows), paths["task"])
    common.atomic_csv(pd.DataFrame(type_rows), paths["per_type"])
    common.atomic_csv(pd.DataFrame(rule_rows), paths["rules"])
    common.atomic_csv(pd.DataFrame(confusion_rows), paths["confusion"])
    print(
        json.dumps(
            {
                "status": "PASS",
                "run_id": run_id,
                "shard_id": shard_id,
                "n_task_rows": len(task_rows),
                "n_per_type_rows": len(type_rows),
                "n_rule_rows": len(rule_rows),
                "n_confusion_rows": len(confusion_rows),
            }
        )
    )


def merge(run_id: str, n_shards: int) -> None:
    kinds = ("task", "per_type", "rules", "confusion")
    parts = {kind: [] for kind in kinds}
    for shard_id in range(1, n_shards + 1):
        paths = shard_paths(run_id, shard_id, n_shards)
        for kind in kinds:
            parts[kind].append(
                pd.read_csv(require(paths[kind]), low_memory=False)
            )
    merged = {
        kind: pd.concat(frames, ignore_index=True)
        for kind, frames in parts.items()
    }
    expected = sum(EXPECTED_COUNTS.values())
    if len(merged["task"]) != expected:
        raise RuntimeError("Held-out task merge coverage failed")
    if merged["task"]["row_id"].duplicated().any():
        raise RuntimeError("Duplicate held-out task rows")
    if len(merged["per_type"]) != expected * 7:
        raise RuntimeError("Held-out per-type merge coverage failed")
    if len(merged["rules"]) != expected * N_RULES:
        raise RuntimeError("Held-out rule merge coverage failed")
    manifest_hash, code_hash = sha256(MANIFEST), source_hash()
    for kind, frame in merged.items():
        if set(frame["manifest_sha256"].astype(str)) != {manifest_hash}:
            raise RuntimeError(f"{kind}: mixed/stale manifest hash")
        if set(frame["source_sha256"].astype(str)) != {code_hash}:
            raise RuntimeError(f"{kind}: mixed/stale source hash")
        common.atomic_csv(frame, TABLES / f"{OUTPUT_PREFIX}_{kind}_task.csv")
    report = {
        "status": "PASS",
        "run_id": run_id,
        "n_shards": n_shards,
        "n_task_rows": int(len(merged["task"])),
        "n_per_type_rows": int(len(merged["per_type"])),
        "n_rule_rows": int(len(merged["rules"])),
        "n_confusion_rows": int(len(merged["confusion"])),
        "manifest_sha256": manifest_hash,
        "source_sha256": code_hash,
    }
    common.atomic_json(report, REPORTS / "binary_heldout_merge_report.json")
    print(json.dumps(report, indent=2))


def paired_scenario_differences(task_scenario: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [
        "primary_macro_event_f1",
        "mean_nmi",
        "mean_vi",
        "mean_k_error",
        "mean_assignment_macro_f1",
        "episode_inflation_ratio",
    ]
    for metric in metrics:
        sub = task_scenario.loc[
            task_scenario["metric"].eq(metric),
            ["profile", "condition_id", "scenario_id", "repeat_median"],
        ]
        wide = sub.pivot(
            index=["condition_id", "scenario_id"],
            columns="profile",
            values="repeat_median",
        )
        if list(wide.columns.sort_values()) != sorted(PROFILES):
            raise RuntimeError(f"Unmatched scenarios for paired metric {metric}")
        for left, right in (
            *PAIRED_CONTRASTS,
        ):
            difference = (wide[left] - wide[right]).rename("difference")
            frame = difference.reset_index()
            condition = frame.groupby("condition_id", as_index=False).agg(
                condition_mean_difference=("difference", "mean"),
                n_scenarios=("scenario_id", "nunique"),
            )
            rows.append(
                {
                    "metric": metric,
                    "contrast": f"{left}_minus_{right}",
                    "equal_condition_mean_difference": float(
                        condition["condition_mean_difference"].mean()
                    ),
                    "worst_condition_difference": float(
                        condition["condition_mean_difference"].min()
                    ),
                    "best_condition_difference": float(
                        condition["condition_mean_difference"].max()
                    ),
                    "n_conditions": int(condition["condition_id"].nunique()),
                    "n_paired_scenarios": int(len(frame)),
                }
            )
    return pd.DataFrame(rows)


def summarise() -> None:
    task = pd.read_csv(
        require(TABLES / f"{OUTPUT_PREFIX}_task_task.csv"), low_memory=False
    )
    per_type = pd.read_csv(
        require(TABLES / f"{OUTPUT_PREFIX}_per_type_task.csv"), low_memory=False
    )
    rules = pd.read_csv(
        require(TABLES / f"{OUTPUT_PREFIX}_rules_task.csv"), low_memory=False
    )
    confusion = pd.read_csv(
        require(TABLES / f"{OUTPUT_PREFIX}_confusion_task.csv"), low_memory=False
    )
    task_s, task_c, task_m = common.hierarchical(
        task,
        [
            "primary_macro_event_f1",
            "n_predicted_episodes",
            "n_truth_episodes",
            "episode_inflation_ratio",
            "mean_nmi",
            "mean_vi",
            "mean_k_error",
            "mean_k_detected",
            "mean_singleton_rate",
            "mean_largest_community_share",
            "mean_assignment_macro_f1",
            "median_assignment_macro_f1",
            "selected_Q",
        ],
        [],
    )
    type_s, type_c, type_m = common.hierarchical(
        per_type, ["precision", "recall", "f1"], ["event_type"]
    )
    rule_s, rule_c, rule_m = common.hierarchical(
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
    for name, frame in {
        "task_scenario": task_s,
        "task_condition": task_c,
        "task_macro": task_m,
        "per_type_scenario": type_s,
        "per_type_condition": type_c,
        "per_type_macro": type_m,
        "rules_scenario": rule_s,
        "rules_condition": rule_c,
        "rules_macro": rule_m,
    }.items():
        common.atomic_csv(frame, TABLES / f"{OUTPUT_PREFIX}_{name}.csv")

    ladder = rule_m.loc[
        rule_m["rule_family"].eq("ladder")
        & rule_m["metric"].eq("pooled_f1")
    ].copy()
    order = {rule.name: i for i, rule in enumerate(diagnostics.LADDER_RULES)}
    ladder["stage_order"] = ladder["diagnostic_rule"].map(order)
    ladder = ladder.sort_values(["profile", "stage_order"])
    ladder["drop_from_previous"] = ladder.groupby(
        "profile"
    )["c9_equal_condition_mean"].transform(
        lambda values: values.shift(1) - values
    )
    common.atomic_csv(ladder, TABLES / f"{OUTPUT_PREFIX}_c9_ladder.csv")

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
    common.atomic_csv(
        relax, TABLES / f"{OUTPUT_PREFIX}_c9_single_relaxation.csv"
    )

    confusion_long, confusion_wide = common.confusion_c9(confusion, task)
    common.atomic_csv(
        confusion_long, TABLES / f"{OUTPUT_PREFIX}_c9_confusion_long.csv"
    )
    common.atomic_csv(
        confusion_wide, TABLES / f"{OUTPUT_PREFIX}_c9_confusion_matrix.csv"
    )

    paired = paired_scenario_differences(task_s)
    common.atomic_csv(
        paired, TABLES / f"{OUTPUT_PREFIX}_paired_method_differences.csv"
    )

    headline_rows = []
    for profile in PROFILES:
        row = {"profile": profile}
        for metric in (
            "primary_macro_event_f1",
            "mean_nmi",
            "mean_vi",
            "mean_k_error",
            "mean_assignment_macro_f1",
            "n_predicted_episodes",
            "n_truth_episodes",
            "episode_inflation_ratio",
        ):
            row[metric] = common.scalar(task_m, profile, metric)
        headline_rows.append(row)
    headline = pd.DataFrame(headline_rows)
    common.atomic_csv(headline, TABLES / f"{OUTPUT_PREFIX}_headline.csv")

    calibration = load_json(CALIBRATION_REPORT)
    calibration_lookup = {
        row["profile"]: row
        for row in calibration["primary_and_symmetric_reproduction"]
    }
    comparison = headline[
        ["profile", "primary_macro_event_f1", "mean_assignment_macro_f1"]
    ].copy()
    comparison["calibration_primary_macro_event_f1"] = comparison["profile"].map(
        lambda profile: (
            calibration_lookup[profile]["primary_macro_event_f1"]
            if profile in calibration_lookup
            else 0.049282
        )
    )
    comparison["calibration_symmetric_node_f1"] = comparison["profile"].map(
        lambda profile: (
            calibration_lookup[profile]["symmetric_node_f1"]
            if profile in calibration_lookup
            else np.nan
        )
    )
    comparison["heldout_minus_calibration_event_f1"] = (
        comparison["primary_macro_event_f1"]
        - comparison["calibration_primary_macro_event_f1"]
    )
    comparison["heldout_minus_calibration_symmetric_f1"] = (
        comparison["mean_assignment_macro_f1"]
        - comparison["calibration_symmetric_node_f1"]
    )
    common.atomic_csv(
        comparison, TABLES / f"{TRACK_LABEL}_calibration_vs_heldout.csv"
    )

    paths = {
        "headline": TABLES / f"{OUTPUT_PREFIX}_headline.csv",
        "event_type": TABLES / f"{OUTPUT_PREFIX}_per_type_macro.csv",
        "ladder": TABLES / f"{OUTPUT_PREFIX}_c9_ladder.csv",
        "single_relaxation": (
            TABLES / f"{OUTPUT_PREFIX}_c9_single_relaxation.csv"
        ),
        "confusion": TABLES / f"{OUTPUT_PREFIX}_c9_confusion_matrix.csv",
        "paired_differences": (
            TABLES / f"{OUTPUT_PREFIX}_paired_method_differences.csv"
        ),
        "calibration_comparison": (
            TABLES / f"{TRACK_LABEL}_calibration_vs_heldout.csv"
        ),
    }
    report = {
        "status": "PASS",
        "scope": (
            f"Locked {TRACK_LABEL} held-out primary scoring and corrected diagnostics"
        ),
        "n_profiles": len(PROFILES),
        "primary_profiles": PRIMARY_PROFILES,
        "secondary_profiles": SECONDARY_PROFILES,
        "n_test_scenarios": 54,
        "n_conditions": 9,
        "n_task_rows": int(len(task)),
        "n_per_type_rows": int(len(per_type)),
        "n_rule_rows": int(len(rules)),
        "aggregation": (
            "repeat median -> scenario -> condition mean -> "
            "equal nine-condition macro mean"
        ),
        "headline": headline.to_dict("records"),
        "symmetric_node_f1_version": DEFINITION_VERSION,
        "corrected_C6_duration_used": True,
        "parameter_reselection": False,
        "held_out_scoring_status": "OPENED_AFTER_INTEGRATED_LOCK",
        "primary_conclusion_rule": (
            "Final binary method comparison is based on held-out primary "
            "macro Event-F1; diagnostics do not replace the primary outcome."
        ),
        "tables": {key: str(path) for key, path in paths.items()},
        "hashes": {key: sha256(path) for key, path in paths.items()},
        "freeze_sha256": sha256(FREEZE_REPORT),
        "source_sha256": source_hash(),
    }
    common.atomic_json(report, FINAL_REPORT)
    print(json.dumps(report, indent=2))


def self_test() -> None:
    from phase2_symmetric_node_f1 import self_test as node_f1_test

    node_f1_test()
    if N_RULES != 15 or len(EVENT_TYPES) != 7:
        raise AssertionError("Diagnostic rule/event type definition mismatch")
    toy = pd.DataFrame(
        [
            {
                "profile": profile,
                "condition_id": condition,
                "scenario_id": f"{condition}_s1",
                "metric": 1.0 if profile == "binary_mucha" else 0.5,
            }
            for profile in PROFILES
            for condition in ("a", "b")
        ]
    )
    _, _, macro = common.hierarchical(toy, ["metric"], [])
    if len(macro) != 4:
        raise AssertionError("Held-out C9 self-test failed")
    print("ALL BINARY HELD-OUT CORRECTED SCORING TESTS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["self-test", "preflight", "score-shard", "merge", "summarise"],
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
        score_shard(args.run_id, args.shard_id, args.n_shards, args.limit)
    elif args.command == "merge":
        if args.run_id is None:
            raise RuntimeError("--run-id is required")
        merge(args.run_id, args.n_shards)
    else:
        summarise()


if __name__ == "__main__":
    main()
