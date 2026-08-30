#!/usr/bin/env python3
"""Fail-closed integrated calibration/configuration freeze.

This is the final gate before either held-out track may be scored or fitted.
It validates the final calibration reports, freezes every method parameter,
records the corrected evaluator/diagnostic definitions, and independently
hashes the final reports and their referenced output tables.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import phase2_supervisor_diagnostics as diagnostics
from phase2_symmetric_node_f1 import DEFINITION_VERSION
from phase2_v9_event_f1_evaluator_FF import SEVEN_CATEGORIES


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "03_experiments" / "phase2_integrated_protocol_lock"
REPORT_DIR = OUT_ROOT / "reports"
LOCK_PATH = REPORT_DIR / "integrated_protocol_lock.json"

REPORTS = {
    "priority_lock_audit": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/priority_selection_comparison.json",
    "stage2_lock_audit": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/stage2_lock_comparison.json",
    "weighted_mucha_lock": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/mucha_weighted_dual_basin_full/reports/global_lock_gate_report.json",
    "weighted_dsbm_boundary": ROOT / "03_experiments/phase2_dsbm_weighted_q13_q14_expansion/reports/dsbm_weighted_q14_postcollect_analysis.json",
    "weighted_dsbm_corrected": ROOT / "03_experiments/phase2_dsbm_weighted_expanded_native_corrected/reports/weighted_dsbm_native_corrected_report.json",
    "weighted_snapshot_metrics": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/weighted_missing_snapshot_metrics/reports/weighted_snapshot_metrics_report.json",
    "symmetric_node_f1": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/symmetric_node_classification_f1/reports/symmetric_node_f1_report.json",
    "six_profile_diagnostics": ROOT / "03_experiments/phase2_c6_duration_fix_rescore/corrected_six_profile_diagnostics/reports/corrected_six_profile_diagnostics_report.json",
}

WORK_ITEMS = {
    "I16": [
        "priority_lock_audit",
        "stage2_lock_audit",
        "weighted_mucha_lock",
    ],
    "I18": [
        "weighted_dsbm_boundary",
        "weighted_dsbm_corrected",
    ],
    "I19": [
        "weighted_snapshot_metrics",
    ],
    "I21": [
        "symmetric_node_f1",
    ],
    "I22": [
        "six_profile_diagnostics",
    ],
}

SOURCE_FILES = [
    ROOT / "03_evaluation/evaluator_v9_C3_C7/phase2_step06_pilot5_v9_gate_FF.py",
    ROOT / "03_evaluation/evaluator_v9_C3_C7/phase2_c7_adapter_v9_FF.py",
    ROOT / "03_evaluation/evaluator_v9_C3_C7/phase2_v9_event_f1_evaluator_FF.py",
    ROOT / "04_experiments/phase2_symmetric_node_f1.py",
    ROOT / "04_experiments/phase2_supervisor_diagnostics.py",
    ROOT / "04_experiments/c6_corrected_six_profile_diagnostics.py",
    ROOT / "04_experiments/integrated_protocol_freeze.py",
]

LOCKS = {
    "binary": {
        "role": "primary_confirmatory_track",
        "louvain": {"gamma": 0.60, "repeats": 10},
        "mucha": {"gamma": 0.60, "alpha": 0.25, "repeats": 5},
        "dsbm_native": {
            "Q_min": 2,
            "Q_max": 12,
            "selection": "network-specific maximum ICL",
            "external_runs": 3,
            "nstart": 5,
        },
        "dsbm_qcal_secondary": {
            "Q": 5,
            "role": "synthetic-only secondary comparator",
            "external_runs": 3,
            "refit_required": False,
        },
    },
    "weighted": {
        "role": "robustness_sensitivity_track",
        "louvain": {"gamma": 0.55, "repeats": 10},
        "mucha": {"gamma": 1.75, "alpha": 0.05, "repeats": 5},
        "dsbm_native": {
            "Q_min": 2,
            "Q_max": 14,
            "selection": "network-specific maximum ICL",
            "external_runs": 3,
            "nstart": 5,
            "boundary_status": "UNRESOLVED_BUT_LOCALISED_STOP_AT_Q14",
            "Q14_selected_count": 2,
            "Q14_full_378_rate": 2 / 378,
            "no_expansion_beyond_Q14": True,
        },
        "caveat": (
            "Bounded synthetic weights do not satisfy dynSBM's Gaussian "
            "continuous-edge assumption; weighted results are sensitivity "
            "evidence, not primary confirmatory evidence."
        ),
    },
}


def require(path: Path) -> Path:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with require(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(require(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


def is_pass(report: dict[str, Any], label: str) -> None:
    status = str(report.get("status", "")).upper()
    if status not in {"PASS", "COMPLETED"}:
        raise RuntimeError(f"{label}: status is not PASS/COMPLETED: {status!r}")


def close(a: float, b: float, tolerance: float = 1e-10) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)


def extract_paths(value: Any) -> set[Path]:
    found: set[Path] = set()
    if isinstance(value, dict):
        for nested in value.values():
            found.update(extract_paths(nested))
    elif isinstance(value, list):
        for nested in value:
            found.update(extract_paths(nested))
    elif isinstance(value, str):
        candidate = value.strip()
        if candidate.lower().endswith((".csv", ".json", ".md", ".yaml", ".yml")):
            path = Path(candidate)
            if not path.is_absolute():
                path = ROOT / path
            # Absolute CSF paths are preserved.  If a report was copied from
            # another project root, safely rebase only the 03_experiments tail.
            if not path.exists() and "03_experiments" in path.parts:
                tail = path.parts[path.parts.index("03_experiments") :]
                rebased = ROOT.joinpath(*tail)
                if rebased.exists():
                    path = rebased
            found.add(path)
    return found


def validate_reports(reports: dict[str, dict[str, Any]]) -> None:
    for label, report in reports.items():
        is_pass(report, label)

    mucha = reports["weighted_mucha_lock"]
    if mucha.get("lock_status") != "READY_TO_FREEZE_WEIGHTED_MUCHA_LOCK":
        raise RuntimeError("Weighted Mucha lock is not ready to freeze")
    winner = mucha.get("winner", {})
    if not close(winner.get("gamma"), 1.75) or not close(winner.get("alpha"), 0.05):
        raise RuntimeError("Weighted Mucha winner differs from locked (1.75, 0.05)")

    boundary = reports["weighted_dsbm_boundary"]
    if int(boundary.get("Q14_best_count", -1)) != 2:
        raise RuntimeError("Weighted dSBM Q14 count differs from final audit")
    integrity = boundary.get("expansion_fit_execution_integrity", {})
    all_38 = integrity.get("all_38_Q13_Q14_fits", {})
    if int(all_38.get("n_rows", -1)) != 38:
        raise RuntimeError("Weighted dSBM expansion does not contain 38 fits")
    for key in (
        "non_PASS_rows",
        "nonfinite_or_missing_ICL",
        "nonfinite_or_missing_loglikelihood",
        "max_iter_reached_rows",
        "validation_nonPASS_rows",
        "non_empty_groups_not_equal_Q_rows",
    ):
        if int(all_38.get(key, -1)) != 0:
            raise RuntimeError(f"Weighted dSBM expansion integrity failed: {key}")

    dsbm = reports["weighted_dsbm_corrected"]
    if dsbm.get("boundary_status") != "UNRESOLVED_BUT_LOCALISED_STOP_AT_Q14":
        raise RuntimeError("Weighted dSBM boundary caveat not frozen")
    if dsbm.get("weighted_Qcal_route_used") is not False:
        raise RuntimeError("Unexpected weighted dSBM Qcal route")
    if dsbm.get("held_out_inspected") is not False:
        raise RuntimeError("Weighted dSBM report indicates held-out inspection")

    symmetric = reports["symmetric_node_f1"]
    version = (
        symmetric.get("definition_version")
        or symmetric.get("symmetric_node_f1_version")
    )
    definition = str(symmetric.get("definition", ""))
    if version is not None and str(version) != DEFINITION_VERSION:
        raise RuntimeError("D3.13 symmetric node-F1 version mismatch")
    if not all(
        token in definition
        for token in ("K=max(K_true,K_pred)", "zero-pad", "Hungarian")
    ):
        raise RuntimeError("D3.13 symmetric node-F1 definition mismatch")
    if len(symmetric.get("profiles", [])) != 6:
        raise RuntimeError("Symmetric node-F1 six-profile coverage mismatch")

    diag = reports["six_profile_diagnostics"]
    if int(diag.get("n_task_rows", diag.get("n_rows", -1))) != 4536:
        raise RuntimeError("Corrected six-profile diagnostic coverage mismatch")
    if diag.get("symmetric_node_f1_version") != DEFINITION_VERSION:
        raise RuntimeError("Diagnostic symmetric node-F1 version mismatch")
    if diag.get("held_out_inspected") is not False:
        raise RuntimeError("Diagnostic report indicates held-out inspection")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {label: load_json(path) for label, path in REPORTS.items()}
    validate_reports(reports)

    artifacts: dict[str, dict[str, Any]] = {}
    work_item_status: dict[str, Any] = {}
    for item, labels in WORK_ITEMS.items():
        item_paths: set[Path] = set()
        for label in labels:
            report_path = REPORTS[label]
            item_paths.add(report_path)
            item_paths.update(extract_paths(reports[label]))
        missing = sorted(str(path) for path in item_paths if not path.exists())
        if missing:
            raise FileNotFoundError(
                f"{item}: referenced final artifacts are missing:\n"
                + "\n".join(missing[:50])
            )
        item_artifacts = []
        for path in sorted(item_paths, key=lambda p: str(p)):
            key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            record = {
                "path": key,
                "sha256": sha256(path),
                "bytes": int(path.stat().st_size),
            }
            artifacts[key] = record
            item_artifacts.append(key)
        work_item_status[item] = {
            "status": "RESOLVED",
            "reports": labels,
            "artifact_count": len(item_artifacts),
            "artifacts": item_artifacts,
        }

    source_hashes = {
        str(path.relative_to(ROOT)): sha256(path) for path in SOURCE_FILES
    }
    if any(value["status"] != "RESOLVED" for value in work_item_status.values()):
        raise RuntimeError("At least one I16-I22 work item remains unresolved")

    lock = {
        "status": "PASS",
        "scope": "Integrated pre-held-out protocol and configuration freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "held_out_open_authorized": True,
        "held_out_results_inspected_before_freeze": False,
        "work_items": work_item_status,
        "method_locks": LOCKS,
        "evaluator": {
            "corrected_C6_duration_fix": True,
            "C7_event_types": list(SEVEN_CATEGORIES),
            "C7_n_event_types": len(SEVEN_CATEGORIES),
            "symmetric_node_f1_version": DEFINITION_VERSION,
            "diagnostic_rules": {
                "ladder": [rule.__dict__ for rule in diagnostics.LADDER_RULES],
                "single_relaxation": [
                    rule.__dict__ for rule in diagnostics.RELAXATION_RULES
                ],
                "anchor_sensitivity": [
                    rule.__dict__ for rule in diagnostics.ANCHOR_SENSITIVITY_RULES
                ],
            },
            "C9_aggregation": (
                "repeat median -> scenario -> condition mean -> "
                "equal mean across nine conditions"
            ),
        },
        "artifact_inventory": artifacts,
        "source_sha256": source_hashes,
        "release_rule": (
            "Both binary scoring and weighted blind fitting may begin only "
            "after this exact file exists with status PASS."
        ),
        "parameter_reselection_after_heldout": False,
    }
    payload = json.dumps(lock, indent=2, sort_keys=True, allow_nan=False)
    temporary = LOCK_PATH.with_suffix(".json.tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(LOCK_PATH)
    print(payload)


if __name__ == "__main__":
    main()
