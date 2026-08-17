#!/usr/bin/env python3
"""Combine frozen binary and weighted held-out results without reselection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "03_experiments/phase2_heldout_integrated_comparison"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
FREEZE = ROOT / "03_experiments/phase2_integrated_protocol_lock/reports/integrated_protocol_lock.json"
BINARY_REPORT = ROOT / "03_experiments/phase2_binary_heldout_corrected_scoring/reports/binary_heldout_corrected_scoring_report.json"
WEIGHTED_REPORT = ROOT / "03_experiments/phase2_weighted_heldout_locked/corrected_scoring/reports/weighted_heldout_corrected_scoring_report.json"
BINARY_HEADLINE = ROOT / "03_experiments/phase2_binary_heldout_corrected_scoring/tables/binary_heldout_headline.csv"
WEIGHTED_HEADLINE = ROOT / "03_experiments/phase2_weighted_heldout_locked/corrected_scoring/tables/weighted_heldout_headline.csv"
CALIBRATION = ROOT / "03_experiments/phase2_c6_duration_fix_rescore/corrected_six_profile_diagnostics/reports/corrected_six_profile_diagnostics_report.json"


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


def load_pass(path: Path) -> dict:
    report = json.loads(require(path).read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError(f"Required report is not PASS: {path}")
    return report


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    freeze = load_pass(FREEZE)
    binary_report = load_pass(BINARY_REPORT)
    weighted_report = load_pass(WEIGHTED_REPORT)
    calibration = load_pass(CALIBRATION)
    if binary_report.get("freeze_sha256") != sha256(FREEZE):
        raise RuntimeError("Binary scoring used a different integrated freeze")
    if weighted_report.get("freeze_sha256") != sha256(FREEZE):
        raise RuntimeError("Weighted scoring used a different integrated freeze")

    binary = pd.read_csv(require(BINARY_HEADLINE))
    weighted = pd.read_csv(require(WEIGHTED_HEADLINE))
    binary["track"] = "binary"
    weighted["track"] = "weighted"
    combined = pd.concat([binary, weighted], ignore_index=True)
    combined["role"] = combined["track"].map(
        {
            "binary": "primary_confirmatory",
            "weighted": "robustness_sensitivity",
        }
    )
    combined.loc[
        combined["profile"].eq("binary_dsbm_qcal"), "role"
    ] = "synthetic_only_secondary_comparator"

    cal_lookup = {
        row["profile"]: row
        for row in calibration["primary_and_symmetric_reproduction"]
    }
    cal_event = []
    cal_f1 = []
    for profile in combined["profile"]:
        if profile == "binary_dsbm_qcal":
            cal_event.append(0.049282)
            cal_f1.append(float("nan"))
        else:
            cal_event.append(cal_lookup[profile]["primary_macro_event_f1"])
            cal_f1.append(cal_lookup[profile]["symmetric_node_f1"])
    combined["calibration_event_f1"] = cal_event
    combined["calibration_symmetric_f1"] = cal_f1
    combined["heldout_minus_calibration_event_f1"] = (
        combined["primary_macro_event_f1"] - combined["calibration_event_f1"]
    )
    combined["heldout_minus_calibration_symmetric_f1"] = (
        combined["mean_assignment_macro_f1"] - combined["calibration_symmetric_f1"]
    )
    combined["calibration_event_rank"] = (
        combined.groupby("track")["calibration_event_f1"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    combined["heldout_event_rank"] = (
        combined.groupby("track")["primary_macro_event_f1"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    combined["event_rank_maintained"] = (
        combined["calibration_event_rank"] == combined["heldout_event_rank"]
    )
    table_path = TABLES / "calibration_and_heldout_cross_method.csv"
    combined.to_csv(table_path, index=False)

    primary_binary = combined.loc[
        combined["profile"].isin(
            ["binary_louvain", "binary_mucha", "binary_dsbm_native"]
        )
    ].sort_values("heldout_event_rank")
    primary_weighted = combined.loc[
        combined["track"].eq("weighted")
    ].sort_values("heldout_event_rank")
    binary_order = primary_binary["profile"].tolist()
    weighted_order = primary_weighted["profile"].tolist()
    binary_maintained = binary_order == [
        "binary_mucha", "binary_louvain", "binary_dsbm_native"
    ]
    weighted_maintained = weighted_order == [
        "weighted_dsbm_native", "weighted_louvain", "weighted_mucha"
    ]

    report = {
        "status": "PASS",
        "scope": "Frozen calibration versus held-out method comparison",
        "integrated_freeze_sha256": sha256(FREEZE),
        "binary_primary_event_order": binary_order,
        "binary_calibration_order_maintained": binary_maintained,
        "weighted_event_order": weighted_order,
        "weighted_calibration_order_maintained": weighted_maintained,
        "binary_qcal_role": "synthetic-only secondary comparator",
        "weighted_role": "robustness_sensitivity_evidence",
        "weighted_gaussian_caveat": freeze["method_locks"]["weighted"]["caveat"],
        "results_sentence_lock": {
            "binary": (
                "On the primary binary held-out benchmark, "
                + " > ".join(name.replace("binary_", "") for name in binary_order)
                + " by corrected macro Event-F1."
            ),
            "weighted": (
                "In the weighted held-out sensitivity analysis, "
                + " > ".join(name.replace("weighted_", "") for name in weighted_order)
                + " by corrected macro Event-F1; this ordering is robustness "
                "evidence and not a confirmatory superiority claim."
            ),
        },
        "table": str(table_path),
        "table_sha256": sha256(table_path),
        "inputs": {
            str(path): sha256(path)
            for path in (
                FREEZE,
                BINARY_REPORT,
                WEIGHTED_REPORT,
                BINARY_HEADLINE,
                WEIGHTED_HEADLINE,
                CALIBRATION,
            )
        },
        "parameter_reselection": False,
    }
    out_path = REPORTS / "heldout_integrated_comparison_report.json"
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
