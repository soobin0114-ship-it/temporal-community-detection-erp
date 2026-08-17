#!/usr/bin/env python3
"""Prepare and monitor dSBM binary full calibration tasks.

This stage uses the D3-locked dSBM search range for the synthetic
calibration split:

    Q = 2..12, nstart = 5, external repeats R = 3

The R runner is still ``dsbm_binary_stability_pilot.R run-q-task``, but it
is pointed at this stage's manifest/output tree via environment variables
set by the companion Slurm script. This avoids overwriting the D3
Q-range diagnostic manifests while they are still useful.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


PHASE2_ROOT = Path("03_experiments/phase2_method_comparison_v4")
METHOD_ROOT = Path("03_experiments/phase2_dsbm_binary_full_calibration")
CONFIG_DIR = METHOD_ROOT / "configs"
TABLE_DIR = METHOD_ROOT / "tables"
REPORT_DIR = METHOD_ROOT / "reports"
Q_RESULT_DIR = METHOD_ROOT / "q_task_results"
Q_MEMBERSHIP_DIR = METHOD_ROOT / "q_memberships"
Q_TRANSITION_DIR = METHOD_ROOT / "q_transition_matrices"
LOG_DIR = METHOD_ROOT / "logs"

TASK_PATH = CONFIG_DIR / "dsbm_binary_full_q_tasks.csv"
ARRAY_SPEC_PATH = TABLE_DIR / "dsbm_binary_full_q_array_spec.txt"
REPORT_PATH = REPORT_DIR / "dsbm_binary_full_q_manifest_report.json"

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
EXTERNAL_RUNS = [1, 2, 3]
NSTART = 5
ITER_MAX = 50
PERTURBATION_RATE = 0.2
N_EXPECTED_SCENARIOS = 126
N_EXPECTED_TASKS = N_EXPECTED_SCENARIOS * len(Q_VALUES) * len(EXTERNAL_RUNS)


def ensure_dirs() -> None:
    for path in [
        CONFIG_DIR,
        TABLE_DIR,
        REPORT_DIR,
        Q_RESULT_DIR,
        Q_MEMBERSHIP_DIR,
        Q_TRANSITION_DIR,
        LOG_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def compact_array_spec(values: list[int]) -> str:
    if not values:
        return ""
    values = sorted(set(int(v) for v in values))
    ranges: list[str] = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = value
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def prepare() -> None:
    ensure_dirs()
    manifest_path = PHASE2_ROOT / "data/scenario_manifest_v4.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[
        manifest["status"].eq("PASS") & manifest["split"].eq("calibrate")
    ].copy()
    if len(manifest) != N_EXPECTED_SCENARIOS:
        raise RuntimeError(
            f"Expected {N_EXPECTED_SCENARIOS} calibration scenarios, found {len(manifest)}"
        )

    missing_conditions = sorted(set(manifest["condition_id"]) - set(CONDITION_ORDER))
    if missing_conditions:
        raise RuntimeError(f"Unexpected condition_id values: {missing_conditions}")

    manifest["condition_index"] = manifest["condition_id"].map(
        {condition: i + 1 for i, condition in enumerate(CONDITION_ORDER)}
    )
    manifest = manifest.sort_values(["condition_index", "seed_num"]).reset_index(drop=True)

    rows = []
    repeat_task_index = 0
    task_index = 0
    for external_run_id in EXTERNAL_RUNS:
        for _, scenario in manifest.iterrows():
            repeat_task_index += 1
            base_fit_seed = (
                300000
                + int(scenario["condition_index"]) * 10000
                + int(scenario["seed_num"]) * 100
                + external_run_id
            )
            for q in Q_VALUES:
                task_index += 1
                rows.append(
                    {
                        "task_index": task_index,
                        "repeat_task_index": repeat_task_index,
                        "scenario_id": scenario["scenario_id"],
                        "condition_id": scenario["condition_id"],
                        "condition_index": int(scenario["condition_index"]),
                        "split": scenario["split"],
                        "mu": scenario["mu"],
                        "sparsity": scenario["sparsity"],
                        "seed": scenario["seed"],
                        "seed_num": int(scenario["seed_num"]),
                        "representation": "binary",
                        "method": "dsbm",
                        "method_variant": "dsbm_icl",
                        "calibration_stage": "full_binary_calibration_R3",
                        "external_run_id": external_run_id,
                        "base_fit_seed": base_fit_seed,
                        "fit_seed": base_fit_seed * 100 + q,
                        "Q": q,
                        "Qmin": q,
                        "Qmax": q,
                        "nstart": NSTART,
                        "perturbation_rate": PERTURBATION_RATE,
                        "iter_max": ITER_MAX,
                        "nb_cores": 1,
                        "input_graph_dir": str(
                            Path("01_data/synthetic/case2")
                            / str(scenario["split"])
                            / "graphs"
                        ).replace("\\", "/"),
                        "output_dir": str(METHOD_ROOT).replace("\\", "/"),
                    }
                )

    tasks = pd.DataFrame(rows)
    if len(tasks) != N_EXPECTED_TASKS:
        raise RuntimeError(f"Expected {N_EXPECTED_TASKS} tasks, got {len(tasks)}")
    if tasks["task_index"].duplicated().any():
        raise RuntimeError("Duplicate task_index values")
    if sorted(tasks["Q"].unique()) != Q_VALUES:
        raise RuntimeError("Unexpected Q values in manifest")
    if sorted(tasks["external_run_id"].unique()) != EXTERNAL_RUNS:
        raise RuntimeError("Unexpected external_run_id values in manifest")
    if sorted(tasks["nstart"].unique()) != [NSTART]:
        raise RuntimeError("Unexpected nstart values in manifest")

    tasks.to_csv(TASK_PATH, index=False)
    ARRAY_SPEC_PATH.write_text(compact_array_spec(tasks["task_index"].tolist()))

    report = {
        "status": "PASS",
        "stage": "dsbm_binary_full_calibration_manifest",
        "task_path": str(TASK_PATH),
        "array_spec_path": str(ARRAY_SPEC_PATH),
        "method_root": str(METHOD_ROOT),
        "n_tasks": int(len(tasks)),
        "n_scenarios": int(tasks["scenario_id"].nunique()),
        "n_conditions": int(tasks["condition_id"].nunique()),
        "external_runs": EXTERNAL_RUNS,
        "q_values": Q_VALUES,
        "nstart": NSTART,
        "iter_max": ITER_MAX,
        "contingency": "Day-6 checkpoint: if completed < 50%, reduce remaining design to R=2.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def _summary_task_index(path: Path) -> int | None:
    match = re.search(r"task_0*([0-9]+)_", path.name)
    return int(match.group(1)) if match else None


def load_tasks() -> pd.DataFrame:
    if not TASK_PATH.exists():
        raise FileNotFoundError(f"Missing task manifest: {TASK_PATH}")
    return pd.read_csv(TASK_PATH)


def load_completed_summaries() -> pd.DataFrame:
    rows = []
    for path in Q_RESULT_DIR.glob("task_*_summary.csv"):
        try:
            one = pd.read_csv(path)
        except Exception:
            continue
        if len(one) == 0:
            continue
        row = one.iloc[0].to_dict()
        if "task_index" not in row or pd.isna(row.get("task_index")):
            row["task_index"] = _summary_task_index(path)
        row["summary_path"] = str(path)
        rows.append(row)
    return pd.DataFrame(rows)


def status() -> None:
    tasks = load_tasks()
    summaries = load_completed_summaries()
    if len(summaries):
        summaries["task_index"] = pd.to_numeric(summaries["task_index"], errors="coerce").astype("Int64")
        valid = summaries[summaries["overall_status"].eq("PASS")].copy()
        done_ids = set(valid["task_index"].dropna().astype(int))
    else:
        valid = pd.DataFrame()
        done_ids = set()

    task_ids = set(tasks["task_index"].astype(int))
    done = len(task_ids & done_ids)
    total = len(tasks)
    left = total - done
    pct = 100 * done / total if total else 0
    print("================ dSBM full binary calibration status ================")
    print(f"completed PASS summaries: {done} / {total} ({pct:.2f}%)")
    print(f"remaining: {left}")
    print(f"summary files found: {len(summaries)}")
    if len(summaries):
        print("\noverall_status:")
        print(summaries["overall_status"].value_counts(dropna=False).to_string())
    if len(valid):
        by_q = valid.groupby("Q").size().reset_index(name="PASS")
        print("\nPASS by Q:")
        print(by_q.to_string(index=False))
        by_cond = valid.groupby("condition_id").size().reset_index(name="PASS")
        print("\nPASS by condition:")
        print(by_cond.to_string(index=False))

    missing_ids = sorted(task_ids - done_ids)
    (TABLE_DIR / "dsbm_binary_full_missing_task_ids.txt").write_text(
        "\n".join(map(str, missing_ids))
    )
    (TABLE_DIR / "dsbm_binary_full_missing_array_spec.txt").write_text(
        compact_array_spec(missing_ids)
    )
    print("\nwrote missing id/spec files")


def summarise() -> None:
    tasks = load_tasks()
    summaries = load_completed_summaries()
    if len(summaries) == 0:
        raise RuntimeError("No summary files found")
    summaries["task_index"] = pd.to_numeric(summaries["task_index"], errors="coerce").astype("Int64")
    summaries = summaries.drop_duplicates(["task_index"], keep="last")
    merged = tasks.merge(
        summaries.drop(columns=[c for c in ["scenario_id", "condition_id", "external_run_id", "Q"] if c in summaries.columns]),
        on="task_index",
        how="left",
        suffixes=("", "_summary"),
    )
    merged.to_csv(TABLE_DIR / "dsbm_binary_full_q_task_summary.csv", index=False)

    pass_df = merged[merged["overall_status"].eq("PASS")].copy()
    icl_curve_cols = [
        "task_index",
        "scenario_id",
        "condition_id",
        "split",
        "mu",
        "sparsity",
        "seed_num",
        "external_run_id",
        "Q",
        "ICL",
        "loglikelihood",
        "iter",
        "max_iter_reached",
        "non_empty_groups",
        "runtime_seconds",
        "membership_path",
        "transition_path",
        "overall_status",
    ]
    icl_curve_cols = [col for col in icl_curve_cols if col in pass_df.columns]
    icl_curve_long = pass_df[icl_curve_cols].sort_values(
        ["condition_id", "scenario_id", "external_run_id", "Q"]
    )
    icl_curve_long.to_csv(TABLE_DIR / "dsbm_binary_full_icl_curve_long.csv", index=False)

    runtime_by_q = (
        pass_df.groupby("Q", as_index=False)
        .agg(
            count=("runtime_seconds", "count"),
            min_runtime_seconds=("runtime_seconds", "min"),
            median_runtime_seconds=("runtime_seconds", "median"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
            max_runtime_seconds=("runtime_seconds", "max"),
        )
        .sort_values("Q")
    )
    for col in [
        "min_runtime_seconds",
        "median_runtime_seconds",
        "mean_runtime_seconds",
        "max_runtime_seconds",
    ]:
        runtime_by_q[col.replace("_seconds", "_hours")] = runtime_by_q[col] / 3600.0
    runtime_by_q.to_csv(TABLE_DIR / "dsbm_binary_full_runtime_by_Q.csv", index=False)

    complete_counts = (
        pass_df.groupby(["scenario_id", "external_run_id"])["Q"]
        .nunique()
        .reset_index(name="completed_Q_count")
    )
    expected_groups = tasks[["scenario_id", "condition_id", "external_run_id"]].drop_duplicates()
    incomplete = expected_groups.merge(
        complete_counts,
        on=["scenario_id", "external_run_id"],
        how="left",
    )
    incomplete["completed_Q_count"] = incomplete["completed_Q_count"].fillna(0).astype(int)
    incomplete = incomplete[incomplete["completed_Q_count"].ne(len(Q_VALUES))].copy()
    if len(incomplete):
        completed_q_values = (
            pass_df.groupby(["scenario_id", "external_run_id"])["Q"]
            .apply(lambda x: ",".join(map(str, sorted(set(int(v) for v in x)))))
            .reset_index(name="completed_Q_values")
        )
        incomplete = incomplete.merge(
            completed_q_values,
            on=["scenario_id", "external_run_id"],
            how="left",
        )
        incomplete["completed_Q_values"] = incomplete["completed_Q_values"].fillna("")
    incomplete.to_csv(TABLE_DIR / "dsbm_binary_full_incomplete_selections.csv", index=False)

    selected_rows = []
    for (scenario_id, external_run_id), group in pass_df.groupby(["scenario_id", "external_run_id"]):
        if group["Q"].nunique() != len(Q_VALUES):
            continue
        ranked = group.sort_values("ICL", ascending=False).reset_index(drop=True)
        best = ranked.iloc[0]
        second = ranked.iloc[1]
        selected_rows.append(
            {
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
            }
        )
    selected = pd.DataFrame(selected_rows)
    if len(selected):
        selected = selected.sort_values(["condition_id", "scenario_id", "external_run_id"])
    selected.to_csv(TABLE_DIR / "dsbm_binary_full_icl_selected_Q.csv", index=False)

    boundary_rate = float(selected["best_is_Q12"].mean()) if len(selected) else None
    report = {
        "status": "PASS" if len(pass_df) == len(tasks) else "INCOMPLETE_OR_WARN",
        "stage": "dsbm_binary_full_calibration_summary",
        "n_tasks": int(len(tasks)),
        "n_pass_tasks": int(len(pass_df)),
        "n_expected_selections": int(tasks[["scenario_id", "external_run_id"]].drop_duplicates().shape[0]),
        "n_complete_selections": int(len(selected)),
        "n_incomplete_selections": int(len(incomplete)),
        "boundary_best_Q12_count": int(selected["best_is_Q12"].sum()) if len(selected) else 0,
        "boundary_second_best_Q12_count": int(selected["second_best_is_Q12"].sum()) if len(selected) else 0,
        "boundary_best_Q12_rate": boundary_rate,
        "boundary_rule": "If Q12 best rate >= 0.02, retain Q=2..12 for this study and report boundary pressure; do not expand mid-calibration.",
        "icl_curve_long_path": str(TABLE_DIR / "dsbm_binary_full_icl_curve_long.csv"),
        "runtime_by_Q_path": str(TABLE_DIR / "dsbm_binary_full_runtime_by_Q.csv"),
    }
    (REPORT_DIR / "dsbm_binary_full_calibration_summary_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "status", "summarise"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "status":
        status()
    elif args.command == "summarise":
        summarise()


if __name__ == "__main__":
    main()
