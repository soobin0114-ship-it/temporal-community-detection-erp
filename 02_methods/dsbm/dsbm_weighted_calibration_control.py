#!/usr/bin/env python3
"""Prepare and monitor the weighted dSBM sensitivity calibration.

One master manifest is the source of truth for every weighted dSBM fit:

* pilot: seed007 in all nine conditions, runs 1-3, Q=2..12 (297 fits)
* stability extension: the same cells, runs 4-5 (198 fits)
* full calibration: all 126 scenarios, runs 1-3, Q=2..12 (4,158 fits)

The pilot rows are literal rows from the full design. A completed output is
reused only when it is PASS and its identifying metadata matches the manifest.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


PHASE2_ROOT = Path("03_experiments/phase2_method_comparison_v4")
METHOD_ROOT = Path("03_experiments/phase2_dsbm_weighted_calibration")
CONFIG_DIR = METHOD_ROOT / "configs"
TABLE_DIR = METHOD_ROOT / "tables"
REPORT_DIR = METHOD_ROOT / "reports"
RESULT_DIR = METHOD_ROOT / "q_task_results"
MEMBERSHIP_DIR = METHOD_ROOT / "q_memberships"
TRANSITION_DIR = METHOD_ROOT / "q_transition_matrices"
LOG_DIR = METHOD_ROOT / "logs"

TASK_PATH = CONFIG_DIR / "dsbm_weighted_master_q_tasks.csv"
PILOT_SPEC_PATH = TABLE_DIR / "dsbm_weighted_pilot_R1_R3_remaining.txt"
STABILITY_SPEC_PATH = TABLE_DIR / "dsbm_weighted_stability_R4_R5_remaining.txt"
FULL_SPEC_PATH = TABLE_DIR / "dsbm_weighted_full_R1_R3_remaining.txt"
POST_PILOT_SPEC_PATH = TABLE_DIR / "dsbm_weighted_post_pilot_R1_R3_remaining.txt"
REUSE_AUDIT_PATH = TABLE_DIR / "dsbm_weighted_reuse_audit.csv"
REPORT_PATH = REPORT_DIR / "dsbm_weighted_manifest_report.json"
STATUS_PATH = REPORT_DIR / "dsbm_weighted_status_report.json"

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
Q_VALUES = list(range(2, 13))
FULL_RUNS = [1, 2, 3]
STABILITY_EXTRA_RUNS = [4, 5]
NSTART = 5
ITER_MAX = 50
PERTURBATION_RATE = 0.2
N_SCENARIOS = 126
N_FULL = 126 * 3 * 11
N_PILOT = 9 * 3 * 11
N_STABILITY_EXTRA = 9 * 2 * 11
N_MASTER = N_FULL + N_STABILITY_EXTRA


def ensure_dirs() -> None:
    for path in (
        CONFIG_DIR,
        TABLE_DIR,
        REPORT_DIR,
        RESULT_DIR,
        MEMBERSHIP_DIR,
        TRANSITION_DIR,
        LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def compact_array_spec(values: list[int]) -> str:
    values = sorted(set(int(value) for value in values))
    if not values:
        return ""
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def load_scenarios() -> pd.DataFrame:
    manifest = pd.read_csv(PHASE2_ROOT / "data/scenario_manifest_v4.csv")
    manifest = manifest[
        manifest["status"].eq("PASS") & manifest["split"].eq("calibrate")
    ].copy()
    if len(manifest) != N_SCENARIOS:
        raise RuntimeError(f"Expected {N_SCENARIOS} calibration scenarios, found {len(manifest)}")
    unexpected = sorted(set(manifest["condition_id"]) - set(CONDITION_ORDER))
    if unexpected:
        raise RuntimeError(f"Unexpected condition_id values: {unexpected}")
    manifest["condition_index"] = manifest["condition_id"].map(
        {condition: index + 1 for index, condition in enumerate(CONDITION_ORDER)}
    )
    return manifest.sort_values(["condition_index", "seed_num", "scenario_id"]).reset_index(drop=True)


def add_run_rows(
    rows: list[dict],
    scenarios: pd.DataFrame,
    external_run_id: int,
    repeat_counter: int,
) -> int:
    for scenario in scenarios.itertuples(index=False):
        repeat_counter += 1
        # Paired sensitivity design: use the same locked seed formula as the
        # completed binary full calibration; representation changes the data,
        # not the optimiser seed stream.
        base_fit_seed = (
            300000
            + int(scenario.condition_index) * 10000
            + int(scenario.seed_num) * 100
            + int(external_run_id)
        )
        for q in Q_VALUES:
            rows.append(
                {
                    "task_index": len(rows) + 1,
                    "repeat_task_index": repeat_counter,
                    "scenario_id": scenario.scenario_id,
                    "condition_id": scenario.condition_id,
                    "condition_index": int(scenario.condition_index),
                    "split": scenario.split,
                    "mu": scenario.mu,
                    "sparsity": scenario.sparsity,
                    "seed": scenario.seed,
                    "seed_num": int(scenario.seed_num),
                    "representation": "weighted",
                    "method": "dsbm",
                    "method_variant": "dsbm_continuous_weighted_sensitivity",
                    "calibration_stage": (
                        "weighted_full_calibration_R3"
                        if external_run_id in FULL_RUNS
                        else "weighted_seed007_R5_stability_extension"
                    ),
                    "external_run_id": int(external_run_id),
                    "base_fit_seed": int(base_fit_seed),
                    "fit_seed": int(base_fit_seed * 100 + q),
                    "Q": int(q),
                    "Qmin": int(q),
                    "Qmax": int(q),
                    "nstart": NSTART,
                    "perturbation_rate": PERTURBATION_RATE,
                    "iter_max": ITER_MAX,
                    "nb_cores": 1,
                    "input_graph_dir": str(
                        Path("01_data/synthetic/case2") / str(scenario.split) / "graphs"
                    ).replace("\\", "/"),
                    "output_dir": str(METHOD_ROOT).replace("\\", "/"),
                }
            )
    return repeat_counter


def validate_manifest(tasks: pd.DataFrame) -> None:
    if len(tasks) != N_MASTER:
        raise RuntimeError(f"Expected {N_MASTER} master tasks, got {len(tasks)}")
    if tasks["task_index"].duplicated().any():
        raise RuntimeError("Duplicate task_index values")
    if tasks["fit_seed"].duplicated().any():
        raise RuntimeError("Duplicate fit_seed values")
    if sorted(tasks["Q"].unique()) != Q_VALUES:
        raise RuntimeError("Unexpected Q grid")
    if set(tasks["representation"]) != {"weighted"}:
        raise RuntimeError("Master manifest contains a non-weighted row")
    full = tasks[tasks["external_run_id"].isin(FULL_RUNS)]
    pilot = full[full["seed_num"].eq(7)]
    extra = tasks[tasks["external_run_id"].isin(STABILITY_EXTRA_RUNS)]
    if len(full) != N_FULL or len(pilot) != N_PILOT or len(extra) != N_STABILITY_EXTRA:
        raise RuntimeError(
            f"Design count mismatch: full={len(full)}, pilot={len(pilot)}, extra={len(extra)}"
        )
    if not extra["seed_num"].eq(7).all():
        raise RuntimeError("R4-R5 stability rows must be seed007 only")


def prepare() -> None:
    ensure_dirs()
    scenarios = load_scenarios()
    seed007 = scenarios[scenarios["seed_num"].eq(7)].copy()
    if len(seed007) != 9:
        raise RuntimeError(f"Expected one seed007 scenario per condition, found {len(seed007)}")

    rows: list[dict] = []
    repeat_counter = 0
    for run in FULL_RUNS:
        repeat_counter = add_run_rows(rows, scenarios, run, repeat_counter)
    for run in STABILITY_EXTRA_RUNS:
        repeat_counter = add_run_rows(rows, seed007, run, repeat_counter)
    tasks = pd.DataFrame(rows)
    validate_manifest(tasks)
    tasks.to_csv(TASK_PATH, index=False)

    report = {
        "status": "PASS",
        "stage": "dsbm_weighted_master_manifest",
        "representation": "weighted_continuous_sensitivity",
        "edge_type": "continuous",
        "task_path": str(TASK_PATH),
        "method_root": str(METHOD_ROOT),
        "n_master_tasks": int(len(tasks)),
        "n_full_R1_R3": N_FULL,
        "n_pilot_R1_R3_seed007": N_PILOT,
        "n_stability_R4_R5_seed007": N_STABILITY_EXTRA,
        "n_full_remaining_after_complete_pilot": N_FULL - N_PILOT,
        "q_values": Q_VALUES,
        "nstart": NSTART,
        "iter_max": ITER_MAX,
        "pilot_reuse_contract": "pilot rows are literal full-manifest rows",
        "seed_pairing": "same fit_seed formula as binary full calibration",
        "synthetic_weight_semantics": "original planted weights; no cosine transform",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    refresh_specs(print_report=False)
    print(json.dumps(report, indent=2))


def load_tasks() -> pd.DataFrame:
    if not TASK_PATH.exists():
        raise FileNotFoundError(f"Run prepare first: {TASK_PATH}")
    tasks = pd.read_csv(TASK_PATH)
    for column in ("task_index", "external_run_id", "seed_num", "fit_seed", "Q", "nstart"):
        tasks[column] = tasks[column].astype(int)
    validate_manifest(tasks)
    return tasks


def summary_path(task: pd.Series) -> Path:
    return RESULT_DIR / (
        f"task_{int(task['task_index']):04d}_repeat_{int(task['repeat_task_index']):04d}_"
        f"Q{int(task['Q']):02d}_summary.csv"
    )


def validate_completed_row(task: pd.Series) -> dict:
    path = summary_path(task)
    audit = {
        "task_index": int(task["task_index"]),
        "summary_path": str(path),
        "file_exists": path.exists(),
        "metadata_match": False,
        "overall_status": "MISSING",
        "reusable": False,
        "reason": "missing_summary",
    }
    if not path.exists():
        return audit
    try:
        summary = pd.read_csv(path)
    except Exception as exc:
        audit["reason"] = f"read_error:{type(exc).__name__}"
        return audit
    if len(summary) != 1:
        audit["reason"] = f"summary_rows={len(summary)}"
        return audit
    row = summary.iloc[0]
    checks = [
        str(row.get("scenario_id", "")) == str(task["scenario_id"]),
        str(row.get("condition_id", "")) == str(task["condition_id"]),
        str(row.get("representation", "")).lower() == "weighted",
        int(row.get("external_run_id", -1)) == int(task["external_run_id"]),
        int(row.get("fit_seed", -1)) == int(task["fit_seed"]),
        int(row.get("Q", -1)) == int(task["Q"]),
        int(row.get("nstart", -1)) == int(task["nstart"]),
    ]
    audit["metadata_match"] = bool(all(checks))
    audit["overall_status"] = str(row.get("overall_status", ""))
    audit["reusable"] = bool(audit["metadata_match"] and audit["overall_status"] == "PASS")
    audit["reason"] = "PASS_MATCH" if audit["reusable"] else "nonpass_or_metadata_mismatch"
    return audit


def completed_audit(tasks: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([validate_completed_row(task) for _, task in tasks.iterrows()])


def refresh_specs(print_report: bool = True) -> dict:
    ensure_dirs()
    tasks = load_tasks()
    audit = completed_audit(tasks)
    audit.to_csv(REUSE_AUDIT_PATH, index=False)
    reusable = set(audit.loc[audit["reusable"], "task_index"].astype(int))

    pilot_ids = set(
        tasks.loc[
            tasks["external_run_id"].isin(FULL_RUNS) & tasks["seed_num"].eq(7),
            "task_index",
        ].astype(int)
    )
    stability_ids = set(
        tasks.loc[tasks["external_run_id"].isin(STABILITY_EXTRA_RUNS), "task_index"].astype(int)
    )
    full_ids = set(
        tasks.loc[tasks["external_run_id"].isin(FULL_RUNS), "task_index"].astype(int)
    )
    specs = {
        PILOT_SPEC_PATH: sorted(pilot_ids - reusable),
        STABILITY_SPEC_PATH: sorted(stability_ids - reusable),
        FULL_SPEC_PATH: sorted(full_ids - reusable),
        # Safe to submit while the pilot array is still active: every pilot ID
        # is excluded, including tasks that are pending or running.
        POST_PILOT_SPEC_PATH: sorted((full_ids - pilot_ids) - reusable),
    }
    for path, values in specs.items():
        path.write_text(compact_array_spec(values), encoding="utf-8")

    report = {
        "status": "PASS",
        "n_reusable_master": len(reusable),
        "pilot_done": len(pilot_ids & reusable),
        "pilot_remaining": len(pilot_ids - reusable),
        "stability_R4_R5_done": len(stability_ids & reusable),
        "stability_R4_R5_remaining": len(stability_ids - reusable),
        "full_R1_R3_done": len(full_ids & reusable),
        "full_R1_R3_remaining": len(full_ids - reusable),
        "post_pilot_R1_R3_remaining": len((full_ids - pilot_ids) - reusable),
        "expected_full_remaining_after_pilot": N_FULL - N_PILOT,
        "reuse_audit_path": str(REUSE_AUDIT_PATH),
        "pilot_spec": PILOT_SPEC_PATH.read_text(encoding="utf-8"),
        "stability_spec": STABILITY_SPEC_PATH.read_text(encoding="utf-8"),
        "full_spec": FULL_SPEC_PATH.read_text(encoding="utf-8"),
        "post_pilot_spec": POST_PILOT_SPEC_PATH.read_text(encoding="utf-8"),
    }
    if print_report:
        print(json.dumps(report, indent=2))
    return report


def status() -> None:
    report = refresh_specs(print_report=False)
    report["stage"] = "dsbm_weighted_status"
    report["full_completion_pct"] = round(100 * report["full_R1_R3_done"] / N_FULL, 4)
    report["pilot_completion_pct"] = round(100 * report["pilot_done"] / N_PILOT, 4)
    STATUS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def checkpoint(min_completed: int, require_ready: bool = False) -> None:
    tasks = load_tasks()
    pilot = tasks[
        tasks["external_run_id"].isin(FULL_RUNS) & tasks["seed_num"].eq(7)
    ].copy()
    audit = completed_audit(pilot)
    completed = audit[audit["file_exists"]].copy()
    reusable = completed[completed["reusable"]]
    pass_rate = len(reusable) / len(completed) if len(completed) else 0.0
    result = {
        "status": "READY_FOR_REVIEW" if len(completed) >= min_completed else "WAIT_FOR_CHECKPOINT",
        "stage": "dsbm_weighted_pilot_checkpoint",
        "minimum_completed_for_review": int(min_completed),
        "pilot_files_completed": int(len(completed)),
        "pilot_reusable_PASS": int(len(reusable)),
        "pilot_pass_rate": float(pass_rate),
        "pilot_metadata_nonmatch_or_nonpass": int(len(completed) - len(reusable)),
        "decision": "Review PASS rate, Q-specific runtime, sacct MaxRSS and failures before submitting full remainder.",
        "automatic_full_submission": False,
    }
    print(json.dumps(result, indent=2))
    if require_ready and len(completed) < min_completed:
        raise SystemExit(2)


def summarise() -> None:
    """Summarise only the full R1-R3 calibration; never mix in R4-R5."""
    tasks = load_tasks()
    full = tasks[tasks["external_run_id"].isin(FULL_RUNS)].copy()
    summary_rows: list[dict] = []
    for _, task in full.iterrows():
        path = summary_path(task)
        if not path.exists():
            continue
        one = pd.read_csv(path)
        if len(one) != 1:
            continue
        row = one.iloc[0].to_dict()
        row["summary_path"] = str(path)
        summary_rows.append(row)
    summaries = pd.DataFrame(summary_rows)
    if summaries.empty:
        raise RuntimeError("No weighted dSBM summaries found")
    summaries["task_index"] = pd.to_numeric(summaries["task_index"], errors="coerce").astype("Int64")
    summaries = summaries.drop_duplicates("task_index", keep="last")
    summary_only = summaries.drop(
        columns=[
            column
            for column in ("scenario_id", "condition_id", "external_run_id", "Q")
            if column in summaries.columns
        ]
    )
    merged = full.merge(summary_only, on="task_index", how="left", suffixes=("", "_summary"))
    merged.to_csv(TABLE_DIR / "dsbm_weighted_full_q_task_summary.csv", index=False)
    passed = merged[merged["overall_status"].eq("PASS")].copy()

    curve_columns = [
        "task_index", "scenario_id", "condition_id", "split", "mu", "sparsity",
        "seed_num", "external_run_id", "Q", "ICL", "loglikelihood", "iter",
        "max_iter_reached", "non_empty_groups", "runtime_seconds", "membership_path",
        "transition_path", "overall_status",
    ]
    curve_columns = [column for column in curve_columns if column in passed.columns]
    passed[curve_columns].sort_values(
        ["condition_id", "scenario_id", "external_run_id", "Q"]
    ).to_csv(TABLE_DIR / "dsbm_weighted_full_icl_curve_long.csv", index=False)

    runtime = (
        passed.groupby("Q", as_index=False)
        .agg(
            count=("runtime_seconds", "count"),
            min_runtime_seconds=("runtime_seconds", "min"),
            median_runtime_seconds=("runtime_seconds", "median"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
            max_runtime_seconds=("runtime_seconds", "max"),
        )
        .sort_values("Q")
    )
    for column in [
        "min_runtime_seconds", "median_runtime_seconds", "mean_runtime_seconds", "max_runtime_seconds"
    ]:
        runtime[column.replace("_seconds", "_hours")] = runtime[column] / 3600.0
    runtime.to_csv(TABLE_DIR / "dsbm_weighted_full_runtime_by_Q.csv", index=False)

    counts = (
        passed.groupby(["scenario_id", "external_run_id"])["Q"]
        .nunique()
        .reset_index(name="completed_Q_count")
    )
    expected = full[["scenario_id", "condition_id", "external_run_id"]].drop_duplicates()
    incomplete = expected.merge(counts, on=["scenario_id", "external_run_id"], how="left")
    incomplete["completed_Q_count"] = incomplete["completed_Q_count"].fillna(0).astype(int)
    incomplete = incomplete[incomplete["completed_Q_count"].ne(len(Q_VALUES))].copy()
    incomplete.to_csv(TABLE_DIR / "dsbm_weighted_full_incomplete_selections.csv", index=False)

    selected_rows: list[dict] = []
    for (scenario_id, external_run_id), group in passed.groupby(["scenario_id", "external_run_id"]):
        if group["Q"].nunique() != len(Q_VALUES):
            continue
        ranked = group.sort_values(["ICL", "Q"], ascending=[False, True]).reset_index(drop=True)
        best, second = ranked.iloc[0], ranked.iloc[1]
        selected_rows.append({
            "scenario_id": scenario_id,
            "condition_id": best["condition_id"],
            "external_run_id": int(external_run_id),
            "selected_Q": int(best["Q"]),
            "second_best_Q": int(second["Q"]),
            "ICL_best": float(best["ICL"]),
            "ICL_second": float(second["ICL"]),
            "ICL_gap_best_minus_second": float(best["ICL"] - second["ICL"]),
            "selected_task_index": int(best["task_index"]),
            "selected_membership_path": best["membership_path"],
            "best_is_Q12": int(best["Q"]) == 12,
            "second_best_is_Q12": int(second["Q"]) == 12,
        })
    selected = pd.DataFrame(selected_rows)
    if not selected.empty:
        selected = selected.sort_values(["condition_id", "scenario_id", "external_run_id"])
    selected.to_csv(TABLE_DIR / "dsbm_weighted_full_icl_selected_Q.csv", index=False)

    full_pass = len(passed) == N_FULL and len(selected) == 126 * 3 and incomplete.empty
    report = {
        "status": "PASS" if full_pass else "INCOMPLETE_OR_WARN",
        "stage": "dsbm_weighted_full_calibration_summary",
        "representation": "weighted_continuous_sensitivity",
        "n_expected_tasks": N_FULL,
        "n_pass_tasks": int(len(passed)),
        "n_expected_selections": 126 * 3,
        "n_complete_selections": int(len(selected)),
        "n_incomplete_selections": int(len(incomplete)),
        "boundary_best_Q12_count": int(selected["best_is_Q12"].sum()) if len(selected) else 0,
        "boundary_second_best_Q12_count": int(selected["second_best_is_Q12"].sum()) if len(selected) else 0,
        "boundary_best_Q12_rate": float(selected["best_is_Q12"].mean()) if len(selected) else None,
        "continuous_icl_guardrail": "Synthetic bounded-uniform weights are misspecified under dynsbm continuous Gaussian edges; report failures and do not treat ICL as independently validated primary evidence.",
    }
    path = REPORT_DIR / "dsbm_weighted_full_calibration_summary_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def task_complete(task_index: int) -> None:
    tasks = load_tasks()
    row = tasks[tasks["task_index"].eq(int(task_index))]
    if len(row) != 1:
        raise RuntimeError(f"Expected one task_index={task_index}, found {len(row)}")
    audit = validate_completed_row(row.iloc[0])
    print(json.dumps(audit, indent=2))
    raise SystemExit(0 if audit["reusable"] else 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("refresh-specs")
    sub.add_parser("status")
    sub.add_parser("summarise")
    checkpoint_parser = sub.add_parser("checkpoint")
    checkpoint_parser.add_argument("--min-completed", type=int, default=100)
    checkpoint_parser.add_argument("--require-ready", action="store_true")
    complete_parser = sub.add_parser("task-complete")
    complete_parser.add_argument("--task-index", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "refresh-specs":
        refresh_specs()
    elif args.command == "status":
        status()
    elif args.command == "summarise":
        summarise()
    elif args.command == "checkpoint":
        checkpoint(args.min_completed, args.require_ready)
    elif args.command == "task-complete":
        task_complete(args.task_index)


if __name__ == "__main__":
    main()
