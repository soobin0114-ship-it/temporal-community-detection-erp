"""
Step 01 for FINAL WORK INSTRUCTION v4.

Create the locked protocol draft and a scenario manifest/discovery report.
This step does not run method fitting or the lifecycle evaluator.  It only
checks that the existing Case 2 synthetic benchmark has the expected split,
condition, and seed structure before later audit/evaluator code is added.

Run from project root:
    python tools/run_with_repo_paths.py \
        01_data_preparation/phase2_step01_protocol_manifest.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import phase2_v4_protocol as protocol


def ensure_dirs() -> None:
    for path in (protocol.CONFIG_DIR, protocol.DATA_DIR, protocol.REPORT_DIR, protocol.FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scenario_index() -> pd.DataFrame:
    if not protocol.SCENARIO_INDEX_PATH.exists():
        raise FileNotFoundError(f"Missing scenario index: {protocol.SCENARIO_INDEX_PATH}")
    df = pd.read_csv(protocol.SCENARIO_INDEX_PATH)
    expected_cols = {
        "scenario_id",
        "case",
        "split",
        "mu",
        "sparsity",
        "seed",
        "N",
        "T",
        "avg_degree_target",
        "status",
    }
    missing = expected_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Scenario index missing columns: {sorted(missing)}")
    return df


def build_manifest(index: pd.DataFrame) -> pd.DataFrame:
    manifest = index[index["case"].eq(protocol.CASE)].copy()
    manifest["seed_num"] = manifest["seed"].astype(str).str.extract(r"seed(\d{3})")[0].astype(int)
    manifest["condition_id"] = [
        protocol.condition_id(mu, sparsity)
        for mu, sparsity in zip(manifest["mu"], manifest["sparsity"])
    ]
    manifest["input_path"] = [
        str((protocol.CASE_ROOT / split).relative_to(protocol.PROJECT_ROOT))
        for split in manifest["split"]
    ]
    manifest["output_path"] = [
        str((protocol.PHASE2_ROOT / "data" / split / scenario_id).relative_to(protocol.PROJECT_ROOT))
        for split, scenario_id in zip(manifest["split"], manifest["scenario_id"])
    ]
    manifest.insert(0, "task_id", [f"scenario_{i:03d}" for i in range(1, len(manifest) + 1)])
    manifest = manifest.sort_values(["mu", "sparsity", "seed_num"]).reset_index(drop=True)
    return manifest


def validate_manifest(manifest: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    pass_manifest = manifest[manifest["status"].eq("PASS")]

    if len(pass_manifest) != 180:
        errors.append(f"Expected 180 PASS scenarios, found {len(pass_manifest)}.")

    split_counts = pass_manifest.groupby("split")["scenario_id"].nunique().to_dict()
    if split_counts.get("calibrate") != 126:
        errors.append(f"Expected 126 calibration scenarios, found {split_counts.get('calibrate', 0)}.")
    if split_counts.get("test") != 54:
        errors.append(f"Expected 54 test scenarios, found {split_counts.get('test', 0)}.")

    if sorted(pass_manifest["mu"].unique()) != protocol.MU_VALUES:
        errors.append(f"Unexpected mu values: {sorted(pass_manifest['mu'].unique())}.")
    if sorted(pass_manifest["sparsity"].unique()) != sorted(protocol.SPARSITY_TO_AVG_DEGREE):
        errors.append(f"Unexpected sparsity values: {sorted(pass_manifest['sparsity'].unique())}.")
    if set(pass_manifest["N"].astype(int)) != {protocol.N_NODES}:
        errors.append(f"N values are not all {protocol.N_NODES}.")
    if set(pass_manifest["T"].astype(int)) != {protocol.T_WEEKS}:
        errors.append(f"T values are not all {protocol.T_WEEKS}.")

    expected_by_condition = {
        ("calibrate", condition): 14
        for condition in sorted(pass_manifest["condition_id"].unique())
    }
    expected_by_condition.update(
        {
            ("test", condition): 6
            for condition in sorted(pass_manifest["condition_id"].unique())
        }
    )
    actual_by_condition = (
        pass_manifest.groupby(["split", "condition_id"])["scenario_id"].nunique().to_dict()
    )
    for key, expected in expected_by_condition.items():
        actual = actual_by_condition.get(key, 0)
        if actual != expected:
            errors.append(f"Expected {expected} scenarios for {key}, found {actual}.")

    calibration_seeds = sorted(pass_manifest.loc[pass_manifest["split"].eq("calibrate"), "seed_num"].unique())
    test_seeds = sorted(pass_manifest.loc[pass_manifest["split"].eq("test"), "seed_num"].unique())
    if calibration_seeds != protocol.CALIBRATION_SEEDS:
        errors.append(f"Calibration seeds mismatch: {calibration_seeds}.")
    if test_seeds != protocol.TEST_SEEDS:
        errors.append(f"Test seeds mismatch: {test_seeds}.")

    return errors


def protocol_yaml(index_checksum: str) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"""# Auto-generated draft from FINAL WORK INSTRUCTION v4.
# Generated by 01_data_preparation/phase2_step01_protocol_manifest.py at {now}
benchmark:
  case: {protocol.CASE}
  n_nodes: {protocol.N_NODES}
  t_weeks: {protocol.T_WEEKS}
  calibration_seeds: {protocol.CALIBRATION_SEEDS}
  test_seeds: {protocol.TEST_SEEDS}
  scenario_index: 01_data/synthetic/scenario_index.csv
  scenario_index_sha256: {index_checksum}

pilot_sequence:
  order: [pilot_5_lineage_and_episode_unit_test, pilot_0_dsbm_api_smoke_test, pilot_1, pilot_2, pilot_3, pilot_4]

event_evaluator:
  primary_threshold: {protocol.TAU_EVENT_PRIMARY:.2f}
  sensitivity_thresholds: {protocol.TAU_EVENT_SENSITIVITY}
  phase_specific_threshold: false
  method_specific_threshold: false
  n_active: {protocol.N_ACTIVE}
  min_event_size: {protocol.MIN_EVENT_SIZE}
  split_substantial_subset_definition: min_event_size_and_tau_event_only
  event_f1_categories: {protocol.EVENT_F1_CATEGORIES}
  persistence_included_in_event_f1: false
  episode_consolidation_rule_version: v4
  lineage_assignment_order: lineage_id_before_event_extraction
  threshold_sensitivity_rerun_scope: full_evaluator_pipeline_section_7_0_to_8_3
  output_schema_method_variant_complete: true

louvain:
  calibration_grid_dims: [gamma]
  gamma_coarse: {protocol.LOUVAIN_GAMMA_COARSE}
  tau_event_source: fixed_evaluator_param
  isolate_policy: retain_all_N1000
  algorithm_seed_meaning: louvain_optimiser_seed
  seeds: {protocol.LOUVAIN_SEEDS}
  runs: {len(protocol.LOUVAIN_SEEDS)}

mucha:
  gamma_coarse: {protocol.MUCHA_GAMMA_COARSE}
  alpha_coarse: {protocol.MUCHA_ALPHA_COARSE}
  screening_retention_rule: top5_or_within_5pct_top1_cap10
  isolate_policy: retain_all_N1000
  algorithm_seed_meaning: genlouvain_optimiser_seed
  runs: 10

dsbm:
  qmin: {protocol.DSBM_QMIN}
  qmax_initial: {protocol.DSBM_QMAX_INITIAL}
  perturbation_rate: {protocol.DSBM_PERTURBATION_RATE}
  iter_max: {protocol.DSBM_ITER_MAX}
  external_runs: {protocol.DSBM_EXTERNAL_RUNS}
  isolate_policy: retain_all_N1000_via_present_matrix
  reporting_layers: [native_ICL_primary, Qcal_fairness_sensitivity]
  algorithm_seed_meaning: external_run_id
  qcal_reuses_fit_seed: true
"""


def write_report(
    manifest: pd.DataFrame,
    errors: list[str],
    index_checksum: str,
    outputs: dict[str, Path],
) -> None:
    pass_manifest = manifest[manifest["status"].eq("PASS")]
    split_counts = pass_manifest.groupby("split")["scenario_id"].nunique()
    condition_counts = (
        pass_manifest.groupby(["split", "condition_id"])["scenario_id"]
        .nunique()
        .reset_index(name="n_scenarios")
        .sort_values(["split", "condition_id"])
    )
    condition_table = markdown_table(condition_counts)

    lines = [
        "# Step 01 Protocol Manifest Report",
        "",
        "## Status",
        "",
        "PASS" if not errors else "FAIL",
        "",
        "## Checks",
        "",
        f"- Scenario index checksum: `{index_checksum}`",
        f"- PASS scenarios: {len(pass_manifest)}",
        f"- Calibration scenarios: {int(split_counts.get('calibrate', 0))}",
        f"- Test scenarios: {int(split_counts.get('test', 0))}",
        f"- N_ACTIVE: {protocol.N_ACTIVE}",
        f"- MIN_EVENT_SIZE: {protocol.MIN_EVENT_SIZE}",
        f"- Primary tau_event: {protocol.TAU_EVENT_PRIMARY:.2f}",
        "",
        "## Condition Counts",
        "",
        condition_table,
        "",
        "## Outputs",
        "",
    ]
    for label, path in outputs.items():
        lines.append(f"- {label}: `{path.relative_to(protocol.PROJECT_ROOT)}`")

    if errors:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in errors)

    outputs["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    """Render a small DataFrame as markdown without optional dependencies."""
    columns = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    widths = [
        max(len(str(col)), *(len(row[idx]) for row in rows)) if rows else len(str(col))
        for idx, col in enumerate(columns)
    ]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(values)) + " |"

    header = fmt([str(col) for col in columns])
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [fmt(row) for row in rows]
    return "\n".join([header, separator, *body])


def main() -> None:
    ensure_dirs()
    index = load_scenario_index()
    manifest = build_manifest(index)
    errors = validate_manifest(manifest)
    index_checksum = sha256_file(protocol.SCENARIO_INDEX_PATH)

    outputs = {
        "protocol": protocol.CONFIG_DIR / "locked_protocol_draft_v4.yaml",
        "manifest": protocol.DATA_DIR / "scenario_manifest_v4.csv",
        "summary": protocol.DATA_DIR / "scenario_manifest_summary_v4.json",
        "report": protocol.REPORT_DIR / "step01_protocol_manifest_report.md",
    }

    outputs["protocol"].write_text(protocol_yaml(index_checksum), encoding="utf-8")
    manifest.to_csv(outputs["manifest"], index=False)

    summary = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "n_pass_scenarios": int(manifest["status"].eq("PASS").sum()),
        "split_counts": (
            manifest[manifest["status"].eq("PASS")]
            .groupby("split")["scenario_id"]
            .nunique()
            .to_dict()
        ),
        "n_active": protocol.N_ACTIVE,
        "min_event_size": protocol.MIN_EVENT_SIZE,
        "tau_event_primary": protocol.TAU_EVENT_PRIMARY,
    }
    outputs["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(manifest, errors, index_checksum, outputs)

    if errors:
        raise SystemExit("Step 01 failed. See report for details.")

    print("Step 01 PASS")
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
