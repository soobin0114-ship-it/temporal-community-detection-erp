#!/usr/bin/env python3
"""Post-hoc paper strengthening analyses using completed held-out fits.

No model is refit.  C8 deliberately reruns the full C3-C7 evaluator over the
frozen membership files at the pre-specified sensitivity thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import dsbm_weighted_expanded_native_corrected as snapshot_util
import phase2_step06_pilot5_v9_gate_FF as engine
import phase2_supervisor_diagnostics as diagnostics
import phase2_v4_protocol as protocol
import phase2_v9_event_f1_evaluator_FF as c7
from phase2_c7_adapter_v9_FF import predicted_episodes_to_c7


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_reports/heldout_paper_strengthening"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
C8_ROOT = OUT / "c8_threshold_sweep"
C8_SHARDS = C8_ROOT / "shards"
AGREE_ROOT = OUT / "synthetic_agreement"
AGREE_TASKS = AGREE_ROOT / "tasks"

BINARY_ROOT = ROOT / "03_experiments/phase2_binary_heldout_corrected_scoring"
WEIGHTED_ROOT = (
    ROOT
    / "03_experiments/phase2_weighted_heldout_locked/corrected_scoring"
)
MANIFESTS = {
    "binary": BINARY_ROOT / "configs/binary_heldout_locked_memberships.csv",
    "weighted": (
        ROOT
        / "03_experiments/phase2_weighted_heldout_locked/configs/"
        / "weighted_heldout_locked_memberships.csv"
    ),
}
SCORING_TABLES = {
    "binary": BINARY_ROOT / "tables",
    "weighted": WEIGHTED_ROOT / "tables",
}
PREFIX = {"binary": "binary_heldout", "weighted": "weighted_heldout"}
PRIMARY = {
    "binary": ["binary_louvain", "binary_mucha", "binary_dsbm_native"],
    "weighted": ["weighted_louvain", "weighted_mucha", "weighted_dsbm_native"],
}
METHOD_PROFILE = {
    "binary": {
        "louvain": "binary_louvain",
        "mucha": "binary_mucha",
        "dsbm": "binary_dsbm_native",
    },
    "weighted": {
        "louvain": "weighted_louvain",
        "mucha": "weighted_mucha",
        "dsbm": "weighted_dsbm_native",
    },
}
EVENT_TYPES = list(c7.SEVEN_CATEGORIES)
C8_THRESHOLDS = [float(value) for value in protocol.TAU_EVENT_SENSITIVITY]
C8_N_SHARDS = 120
N_BOOT = 5000
SEED = 20260802


def ensure_dirs() -> None:
    for path in (
        OUT,
        TABLES,
        FIGURES,
        REPORTS,
        C8_SHARDS,
        AGREE_TASKS,
    ):
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(require(path), low_memory=False)


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with require(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scenario_table(kind: str = "task") -> pd.DataFrame:
    frames = []
    for track, directory in SCORING_TABLES.items():
        path = directory / f"{PREFIX[track]}_{kind}_scenario.csv"
        frame = read_csv(path)
        frame.insert(0, "track", track)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def condition_table() -> pd.DataFrame:
    frames = []
    for track, directory in SCORING_TABLES.items():
        frame = read_csv(directory / f"{PREFIX[track]}_task_condition.csv")
        frame.insert(0, "track", track)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def macro_table(kind: str = "task") -> pd.DataFrame:
    frames = []
    for track, directory in SCORING_TABLES.items():
        frame = read_csv(directory / f"{PREFIX[track]}_{kind}_macro.csv")
        frame.insert(0, "track", track)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    ranked = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    ranked = np.minimum(ranked, 1.0)
    result = np.empty_like(ranked)
    result[order] = ranked
    return result.tolist()


def rank_biserial(differences: np.ndarray) -> float:
    values = differences[np.isfinite(differences) & (differences != 0)]
    if len(values) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(values), method="average")
    positive = float(ranks[values > 0].sum())
    negative = float(ranks[values < 0].sum())
    return (positive - negative) / (positive + negative)


def stratified_indices(frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    positions = []
    for condition in sorted(frame["condition_id"].astype(str).unique()):
        local = np.flatnonzero(frame["condition_id"].astype(str).eq(condition))
        positions.extend(rng.choice(local, size=len(local), replace=True).tolist())
    return np.asarray(positions, dtype=int)


def ci(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return math.nan, math.nan
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high)


def condition_bootstrap_samples(
    frame: pd.DataFrame,
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised condition-stratified bootstrap.

    Returns the equal-condition mean and the concatenated sampled scenario
    values for every bootstrap draw.  This preserves the 54-scenario design
    while avoiding hundreds of thousands of pandas groupby calls.
    """
    condition_values = frame["condition_id"].astype(str).to_numpy()
    pieces = []
    condition_means = []
    for condition in sorted(np.unique(condition_values)):
        local = np.flatnonzero(condition_values == condition)
        sampled_positions = rng.integers(
            0, len(local), size=(N_BOOT, len(local))
        )
        sampled = values[local][sampled_positions]
        pieces.append(sampled)
        condition_means.append(sampled.mean(axis=1))
    return np.mean(condition_means, axis=0), np.concatenate(pieces, axis=1)


def paired_effects(scenarios: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "primary_macro_event_f1",
        "mean_assignment_macro_f1",
        "mean_nmi",
        "mean_vi",
        "mean_k_error",
        "mean_k_detected",
        "episode_inflation_ratio",
    ]
    families = [
        (
            "binary_primary",
            "binary",
            list(itertools.combinations(PRIMARY["binary"], 2)),
        ),
        (
            "binary_qcal_sensitivity",
            "binary",
            [
                ("binary_dsbm_qcal", "binary_louvain"),
                ("binary_dsbm_qcal", "binary_mucha"),
                ("binary_dsbm_qcal", "binary_dsbm_native"),
            ],
        ),
        (
            "weighted_sensitivity",
            "weighted",
            list(itertools.combinations(PRIMARY["weighted"], 2)),
        ),
    ]
    rng = np.random.default_rng(SEED)
    rows = []
    for family, track, pairs in families:
        for metric in metrics:
            selected = scenarios[
                scenarios["track"].eq(track)
                & scenarios["metric"].eq(metric)
            ][
                ["condition_id", "scenario_id", "profile", "repeat_median"]
            ]
            wide = selected.pivot(
                index=["condition_id", "scenario_id"],
                columns="profile",
                values="repeat_median",
            ).reset_index()
            for left, right in pairs:
                if left not in wide or right not in wide:
                    raise RuntimeError(f"Missing paired profiles: {left}, {right}")
                local = wide[["condition_id", "scenario_id", left, right]].dropna()
                if len(local) != 54:
                    raise RuntimeError(f"Expected 54 pairs: {family}/{metric}")
                difference = local[left].to_numpy(float) - local[right].to_numpy(float)
                boot_mean, boot_samples = condition_bootstrap_samples(
                    local, difference, rng
                )
                boot_r = np.asarray(
                    [rank_biserial(sampled) for sampled in boot_samples],
                    dtype=float,
                )
                mean_low, mean_high = ci(boot_mean)
                r_low, r_high = ci(boot_r)
                try:
                    test = stats.wilcoxon(
                        local[left], local[right], zero_method="wilcox", method="auto"
                    )
                    statistic, p_value = float(test.statistic), float(test.pvalue)
                except ValueError:
                    statistic, p_value = 0.0, 1.0
                rows.append(
                    {
                        "family": family,
                        "track": track,
                        "metric": metric,
                        "left_profile": left,
                        "right_profile": right,
                        "contrast": f"{left}_minus_{right}",
                        "n_scenarios": 54,
                        "equal_condition_mean_difference": float(
                            pd.DataFrame(
                                {
                                    "condition": local["condition_id"],
                                    "difference": difference,
                                }
                            )
                            .groupby("condition")["difference"]
                            .mean()
                            .mean()
                        ),
                        "mean_difference_ci_low": mean_low,
                        "mean_difference_ci_high": mean_high,
                        "median_difference": float(np.median(difference)),
                        "kerby_rank_biserial": rank_biserial(difference),
                        "rank_biserial_ci_low": r_low,
                        "rank_biserial_ci_high": r_high,
                        "wilcoxon_W": statistic,
                        "p_raw": p_value,
                    }
                )
    result = pd.DataFrame(rows)
    adjusted_rows = []
    for (_, _), group in result.groupby(["family", "metric"], sort=False):
        local = group.copy()
        local["p_holm"] = holm_adjust(local["p_raw"].tolist())
        local["holm_significant_0p05"] = local["p_holm"].lt(0.05)
        adjusted_rows.append(local)
    return pd.concat(adjusted_rows, ignore_index=True)


def event_prf_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario = scenario_table("per_type")
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for keys, group in scenario.groupby(
        ["track", "profile", "event_type", "metric"], sort=True
    ):
        track, profile, event_type, metric = keys
        if metric not in {"precision", "recall", "f1"}:
            continue
        if len(group) != 54:
            raise RuntimeError(f"Incomplete event-type scenario group: {keys}")
        values = group["repeat_median"].to_numpy(float)
        draws, _ = condition_bootstrap_samples(
            group.reset_index(drop=True), values, rng
        )
        low, high = ci(draws)
        rows.append(
            {
                "track": track,
                "profile": profile,
                "event_type": event_type,
                "metric": metric,
                "equal_condition_mean": float(
                    group.groupby("condition_id")["repeat_median"].mean().mean()
                ),
                "ci_low": low,
                "ci_high": high,
                "n_scenarios": 54,
            }
        )
    long = pd.DataFrame(rows)
    wide = long.pivot(
        index=["track", "profile", "event_type"],
        columns="metric",
        values=["equal_condition_mean", "ci_low", "ci_high"],
    ).reset_index()
    wide.columns = [
        "_".join(str(item) for item in column if str(item))
        if isinstance(column, tuple)
        else str(column)
        for column in wide.columns
    ]
    headline = (
        long.groupby(["track", "profile", "metric"], as_index=False)
        .agg(
            macro_across_event_types=("equal_condition_mean", "mean"),
            min_event_type=("equal_condition_mean", "min"),
            max_event_type=("equal_condition_mean", "max"),
        )
    )
    return wide, headline


def binary_vi_k_table() -> pd.DataFrame:
    macro = macro_table("task")
    return macro[
        macro["track"].eq("binary")
        & macro["metric"].isin(
            ["mean_vi", "mean_k_error", "mean_k_detected"]
        )
    ][
        ["track", "profile", "metric", "c9_equal_condition_mean"]
    ].sort_values(["metric", "profile"])


def condition_heatmap() -> pd.DataFrame:
    condition = condition_table()
    selected = condition[
        condition["metric"].eq("primary_macro_event_f1")
    ].copy()
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    rows = []
    for axis, track in zip(axes, ("binary", "weighted")):
        profiles = PRIMARY[track]
        local = selected[
            selected["track"].eq(track) & selected["profile"].isin(profiles)
        ]
        matrix = local.pivot(
            index="condition_id", columns="profile", values="condition_mean"
        ).sort_index()
        matrix = matrix[profiles]
        image = axis.imshow(matrix.to_numpy(), cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(profiles)), [p.replace(f"{track}_", "") for p in profiles])
        axis.set_yticks(range(len(matrix)), matrix.index.tolist())
        axis.set_title(f"{track.capitalize()} held-out")
        for y in range(len(matrix)):
            for x in range(len(profiles)):
                value = float(matrix.iloc[y, x])
                axis.text(x, y, f"{value:.3f}", ha="center", va="center", color="white" if value < matrix.to_numpy().mean() else "black", fontsize=8)
        for condition_id, row in matrix.iterrows():
            for profile, value in row.items():
                rows.append(
                    {
                        "track": track,
                        "condition_id": condition_id,
                        "profile": profile,
                        "event_f1": value,
                    }
                )
    figure.colorbar(image, ax=axes, shrink=0.75, label="Corrected macro Event-F1")
    figure.suptitle("Condition-specific held-out lifecycle recovery")
    for suffix in ("png", "pdf"):
        figure.savefig(
            FIGURES / f"figure_condition_method_event_f1_heatmap.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)
    return pd.DataFrame(rows)


def representation_interaction(scenarios: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_names = ["louvain", "mucha", "dsbm"]
    metrics = ["primary_macro_event_f1", "mean_assignment_macro_f1"]
    delta_rows = []
    omnibus_rows = []
    pair_rows = []
    for metric in metrics:
        values = {}
        for track in ("binary", "weighted"):
            mapping = METHOD_PROFILE[track]
            local = scenarios[
                scenarios["track"].eq(track)
                & scenarios["metric"].eq(metric)
                & scenarios["profile"].isin(mapping.values())
            ][["condition_id", "scenario_id", "profile", "repeat_median"]]
            wide = local.pivot(
                index=["condition_id", "scenario_id"],
                columns="profile",
                values="repeat_median",
            )
            values[track] = pd.DataFrame(
                {
                    method: wide[mapping[method]] for method in method_names
                },
                index=wide.index,
            )
        if not values["binary"].index.equals(values["weighted"].index):
            raise RuntimeError("Binary/weighted scenario pairing mismatch")
        delta = values["weighted"] - values["binary"]
        if len(delta) != 54:
            raise RuntimeError("Expected 54 representation-paired scenarios")
        for index, row in delta.iterrows():
            for method in method_names:
                delta_rows.append(
                    {
                        "metric": metric,
                        "condition_id": index[0],
                        "scenario_id": index[1],
                        "method": method,
                        "weighted_minus_binary": float(row[method]),
                    }
                )
        friedman = stats.friedmanchisquare(
            *(delta[method].to_numpy(float) for method in method_names)
        )
        omnibus_rows.append(
            {
                "metric": metric,
                "n_scenarios": 54,
                "friedman_chi2": float(friedman.statistic),
                "df": 2,
                "p_value": float(friedman.pvalue),
                "kendall_W": float(friedman.statistic / (54 * 2)),
                "interpretation": "test whether weighted-minus-binary change differs by method",
            }
        )
        current = []
        for left, right in itertools.combinations(method_names, 2):
            differences = delta[left].to_numpy(float) - delta[right].to_numpy(float)
            try:
                test = stats.wilcoxon(
                    differences, zero_method="wilcox", method="auto"
                )
                p_value = float(test.pvalue)
            except ValueError:
                p_value = 1.0
            rng = np.random.default_rng(
                SEED + 100 + metrics.index(metric) * 10
                + method_names.index(left) * 3 + method_names.index(right)
            )
            delta_frame = delta.reset_index()
            bootstrap_mean, bootstrap_samples = condition_bootstrap_samples(
                delta_frame, differences, rng
            )
            bootstrap_r = np.asarray(
                [rank_biserial(sampled) for sampled in bootstrap_samples],
                dtype=float,
            )
            mean_low, mean_high = ci(bootstrap_mean)
            r_low, r_high = ci(bootstrap_r)
            current.append(
                {
                    "metric": metric,
                    "contrast": f"delta_{left}_minus_delta_{right}",
                    "mean_delta_difference": float(differences.mean()),
                    "mean_delta_difference_ci_low": mean_low,
                    "mean_delta_difference_ci_high": mean_high,
                    "median_delta_difference": float(np.median(differences)),
                    "kerby_rank_biserial": rank_biserial(differences),
                    "rank_biserial_ci_low": r_low,
                    "rank_biserial_ci_high": r_high,
                    "p_raw": p_value,
                }
            )
        adjusted = holm_adjust([row["p_raw"] for row in current])
        for row, p_holm in zip(current, adjusted):
            row["p_holm"] = p_holm
            pair_rows.append(row)
    return pd.DataFrame(delta_rows), pd.DataFrame(omnibus_rows + pair_rows)


def real_event_normalisation() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ROOT / "04_reports/dunnhumby_real_comparator/tables"
    weekly = read_csv(base / "weekly_structure.csv")
    events = read_csv(base / "event_episodes.csv")
    lineages = read_csv(base / "lineage_summary.csv")
    run_rows = []
    for (method, run), structure in weekly.groupby(
        ["method", "external_run_id"], sort=True
    ):
        structure = structure.sort_values("week")
        local_events = events[
            events["method"].eq(method)
            & events["external_run_id"].astype(int).eq(int(run))
        ]
        local_lineages = lineages[
            lineages["method"].eq(method)
            & lineages["external_run_id"].astype(int).eq(int(run))
        ]
        source_opportunities = float(structure.iloc[:-1]["K"].sum())
        target_opportunities = float(structure.iloc[1:]["K"].sum())
        lineage_weeks = float(local_lineages["lifespan_weeks"].sum())
        n_events = len(local_events)
        births = int(local_events["event_type"].eq("birth").sum())
        deaths = int(local_events["event_type"].eq("death").sum())
        run_rows.append(
            {
                "method": method,
                "external_run_id": int(run),
                "n_event_episodes": n_events,
                "source_community_transition_opportunities": source_opportunities,
                "target_community_boundary_opportunities": target_opportunities,
                "lineage_weeks": lineage_weeks,
                "events_per_100_community_transitions": 100 * n_events / source_opportunities,
                "events_per_100_lineage_weeks": 100 * n_events / lineage_weeks,
                "births": births,
                "births_per_100_target_boundaries": 100 * births / target_opportunities,
                "deaths": deaths,
                "deaths_per_100_source_boundaries": 100 * deaths / source_opportunities,
            }
        )
    run = pd.DataFrame(run_rows)
    method_rows = []
    for method, local in run.groupby("method", sort=True):
        method_rows.append(
            {
                "method": method,
                "n_runs": len(local),
                "total_events": int(local["n_event_episodes"].sum()),
                "pooled_events_per_100_community_transitions": 100 * local["n_event_episodes"].sum() / local["source_community_transition_opportunities"].sum(),
                "median_run_events_per_100_community_transitions": float(local["events_per_100_community_transitions"].median()),
                "pooled_events_per_100_lineage_weeks": 100 * local["n_event_episodes"].sum() / local["lineage_weeks"].sum(),
                "median_run_events_per_100_lineage_weeks": float(local["events_per_100_lineage_weeks"].median()),
                "pooled_births_per_100_target_boundaries": 100 * local["births"].sum() / local["target_community_boundary_opportunities"].sum(),
                "pooled_deaths_per_100_source_boundaries": 100 * local["deaths"].sum() / local["source_community_transition_opportunities"].sum(),
                "interpretation": "resolution-normalised descriptive rate; not accuracy",
            }
        )
    return run, pd.DataFrame(method_rows)


def episode_inflation_precision(scenarios: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_type = scenario_table("per_type")
    precision = (
        per_type[per_type["metric"].eq("precision")]
        .groupby(
            ["track", "profile", "condition_id", "scenario_id"],
            as_index=False,
        )["repeat_median"]
        .mean()
        .rename(columns={"repeat_median": "macro_event_precision"})
    )
    inflation = scenarios[
        scenarios["metric"].eq("episode_inflation_ratio")
    ][
        ["track", "profile", "condition_id", "scenario_id", "repeat_median"]
    ].rename(columns={"repeat_median": "episode_inflation_ratio"})
    merged = inflation.merge(
        precision,
        on=["track", "profile", "condition_id", "scenario_id"],
        validate="one_to_one",
    )
    rows = []
    for (track, profile), local in merged.groupby(["track", "profile"]):
        correlation = stats.spearmanr(
            local["episode_inflation_ratio"], local["macro_event_precision"]
        )
        rows.append(
            {
                "track": track,
                "profile": profile,
                "n_scenarios": len(local),
                "spearman_rho": float(correlation.statistic),
                "p_value": float(correlation.pvalue),
                "interpretation": "association only; no causal resolution claim",
            }
        )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, track in zip(axes, ("binary", "weighted")):
        for profile, local in merged[merged["track"].eq(track)].groupby("profile"):
            axis.scatter(
                local["episode_inflation_ratio"],
                local["macro_event_precision"],
                s=22,
                alpha=0.55,
                label=profile.replace(f"{track}_", ""),
            )
        axis.set_title(track.capitalize())
        axis.set_xlabel("Episode inflation ratio")
        axis.set_ylabel("Macro event precision")
        axis.legend(frameon=False)
    figure.suptitle("Episode inflation and held-out precision")
    for suffix in ("png", "pdf"):
        figure.savefig(
            FIGURES / f"figure_episode_inflation_vs_precision.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)
    return merged, pd.DataFrame(rows)


def runtime_compute_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    roots = [
        ("binary", "louvain", ROOT / "03_experiments/phase2_binary_heldout_blind_fit/louvain/task_results", 54, 540, 10, "Python", "10 seeds per scenario"),
        ("binary", "mucha", ROOT / "03_experiments/phase2_binary_heldout_blind_fit/mucha/task_results", 270, 270, 5, "MATLAB", "five stochastic repeats"),
        ("binary", "dsbm", ROOT / "03_experiments/phase2_binary_heldout_blind_fit/dsbm/q_task_results", 1782, 1782, 33, "R", "Q2-12 x 3 runs; nstart=5"),
        ("weighted", "louvain", ROOT / "03_experiments/phase2_weighted_heldout_locked/louvain/task_results", 54, 540, 10, "Python", "10 seeds per scenario; batch runtime"),
        ("weighted", "mucha", ROOT / "03_experiments/phase2_weighted_heldout_locked/mucha/task_results", 270, 270, 5, "MATLAB", "five stochastic repeats"),
        ("weighted", "dsbm", ROOT / "03_experiments/phase2_weighted_heldout_locked/dsbm/q_task_results", 2106, 2106, 39, "R", "Q2-14 x 3 runs; nstart=5"),
    ]
    rows = []
    summary_rows = []
    candidates = ["runtime_seed_seconds", "runtime_seconds", "elapsed_sec", "runtime_task_seconds"]
    for (
        track, method, root, expected, expected_fit_units,
        fits_per_scenario, implementation, budget,
    ) in roots:
        paths = sorted(root.glob("*.csv")) if root.is_dir() else []
        status_values = []
        for path in paths:
            frame = pd.read_csv(path, low_memory=False)
            status_column = "overall_status" if "overall_status" in frame else None
            if status_column:
                status_values.extend(frame[status_column].astype(str).tolist())
            runtime_column = next((column for column in candidates if column in frame), None)
            if runtime_column is None:
                continue
            if runtime_column == "runtime_task_seconds":
                values = [float(pd.to_numeric(frame[runtime_column], errors="coerce").dropna().iloc[0])]
                scope = "task_batch"
            else:
                values = pd.to_numeric(frame[runtime_column], errors="coerce").dropna().astype(float).tolist()
                scope = "fit_or_seed"
            for value in values:
                rows.append(
                    {
                        "track": track,
                        "method": method,
                        "source_file": str(path),
                        "runtime_seconds": value,
                        "runtime_scope": scope,
                        "implementation": implementation,
                        "optimiser_budget": budget,
                    }
                )
        local = pd.DataFrame([row for row in rows if row["track"] == track and row["method"] == method])
        summary_rows.append(
            {
                "track": track,
                "method": method,
                "implementation": implementation,
                "optimiser_budget": budget,
                "expected_task_files": expected,
                "expected_fit_units": expected_fit_units,
                "nominal_fit_units_per_scenario": fits_per_scenario,
                "observed_task_files": len(paths),
                "missing_task_files": max(expected - len(paths), 0),
                "observed_nonpass_status_rows": sum(value != "PASS" for value in status_values),
                "observed_timeout_status_rows": sum("TIMEOUT" in value.upper() for value in status_values),
                "n_runtime_units": len(local),
                "runtime_scope": "mixed_or_unavailable" if local.empty else "|".join(sorted(local["runtime_scope"].unique())),
                "median_runtime_seconds": math.nan if local.empty else float(local["runtime_seconds"].median()),
                "iqr_runtime_seconds": math.nan if local.empty else float(local["runtime_seconds"].quantile(0.75) - local["runtime_seconds"].quantile(0.25)),
                "p95_runtime_seconds": math.nan if local.empty else float(local["runtime_seconds"].quantile(0.95)),
                "comparison_limit": "implementation, task scope, and optimiser budgets differ; no absolute speed ranking",
                "same_csf_resource_profile": "not assumed; inspect SLURM accounting before any resource-normalised comparison",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


def completed_real_evidence_index() -> pd.DataFrame:
    base = ROOT / "04_reports/dunnhumby_real_case_study"
    patterns = [
        "**/*purity*.csv",
        "**/strength_density_matched_cohesion_null.csv",
        "**/representative_block_profile_equivalence.csv",
        "**/cross_taxonomy_lineage_all_runs.csv",
        "**/case_semantic_coherence_summary.csv",
    ]
    rows = []
    for pattern in patterns:
        matches = sorted(base.glob(pattern))
        rows.append(
            {
                "evidence_family": pattern,
                "n_files": len(matches),
                "paths": "|".join(str(path) for path in matches),
                "status": "PRESENT" if matches else "MISSING",
            }
        )
    return pd.DataFrame(rows)


def heldout_ladder_table() -> pd.DataFrame:
    frames = []
    for track, directory in SCORING_TABLES.items():
        frame = read_csv(directory / f"{PREFIX[track]}_c9_ladder.csv")
        frame.insert(0, "track", track)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def run_preflight(_: argparse.Namespace) -> None:
    ensure_dirs()
    expected_profiles = {
        "binary": {
            "binary_louvain": 540,
            "binary_mucha": 270,
            "binary_dsbm_native": 162,
            "binary_dsbm_qcal": 162,
        },
        "weighted": {
            "weighted_louvain": 540,
            "weighted_mucha": 270,
            "weighted_dsbm_native": 162,
        },
    }
    checks = []
    if C8_THRESHOLDS != [0.10, 0.20, 0.30, 0.40, 0.50]:
        raise RuntimeError(f"Unexpected frozen C8 thresholds: {C8_THRESHOLDS}")
    for track, path in MANIFESTS.items():
        manifest = read_csv(path)
        observed = {
            str(key): int(value)
            for key, value in manifest["profile"].value_counts().to_dict().items()
        }
        passed = observed == expected_profiles[track]
        checks.append(
            {
                "contract": f"{track}_frozen_membership_manifest",
                "path": str(path),
                "observed_profile_counts": observed,
                "expected_profile_counts": expected_profiles[track],
                "pass": passed,
            }
        )
        if not passed:
            raise RuntimeError(f"{track} membership manifest coverage mismatch")
        for kind in ("task_scenario", "per_type_scenario", "task_condition", "task_macro", "c9_ladder"):
            require(SCORING_TABLES[track] / f"{PREFIX[track]}_{kind}.csv")
    for name in ("weekly_structure.csv", "event_episodes.csv", "lineage_summary.csv"):
        require(ROOT / "04_reports/dunnhumby_real_comparator/tables" / name)
    report = {
        "status": "PASS",
        "stage": "heldout_paper_strengthening_preflight",
        "new_fitting": False,
        "c8_thresholds_from_frozen_protocol": C8_THRESHOLDS,
        "c8_task_count": len(C8_THRESHOLDS) * C8_N_SHARDS,
        "agreement_task_count": 108,
        "checks": checks,
    }
    write_json(report, REPORTS / "paper_strengthening_preflight.json")
    print(json.dumps(report, indent=2))
    print("PAPER STRENGTHENING PREFLIGHT: PASS")


def run_posthoc(_: argparse.Namespace) -> None:
    ensure_dirs()
    scenarios = scenario_table("task")
    effects = paired_effects(scenarios)
    event_prf, event_headline = event_prf_tables()
    binary_vi_k = binary_vi_k_table()
    heatmap = condition_heatmap()
    interaction_delta, interaction_tests = representation_interaction(scenarios)
    real_run, real_method = real_event_normalisation()
    inflation, inflation_stats = episode_inflation_precision(scenarios)
    runtime_rows, runtime_summary = runtime_compute_table()
    real_evidence = completed_real_evidence_index()
    ladder = heldout_ladder_table()
    outputs = {
        "all_relevant_pairwise_effects_ci.csv": effects,
        "heldout_event_type_prf_with_ci.csv": event_prf,
        "heldout_event_prf_headline.csv": event_headline,
        "binary_vi_k_error_headline.csv": binary_vi_k,
        "condition_method_event_f1.csv": heatmap,
        "method_representation_delta.csv": interaction_delta,
        "method_representation_interaction_tests.csv": interaction_tests,
        "real_event_normalisation_by_run.csv": real_run,
        "real_event_normalisation_by_method.csv": real_method,
        "episode_inflation_precision_scenarios.csv": inflation,
        "episode_inflation_precision_spearman.csv": inflation_stats,
        "runtime_compute_units.csv": runtime_rows,
        "runtime_compute_summary.csv": runtime_summary,
        "real_completed_evidence_index.csv": real_evidence,
        "heldout_ladder_replacement.csv": ladder,
    }
    for name, frame in outputs.items():
        frame.to_csv(TABLES / name, index=False)
    report = {
        "status": "PASS",
        "scope": "post-hoc paper strengthening using completed outputs",
        "new_fitting": False,
        "n_bootstrap": N_BOOT,
        "bootstrap": "condition-stratified paired scenario bootstrap",
        "inference_timing": "post-hoc/exploratory",
        "outputs": {name: str(TABLES / name) for name in outputs},
    }
    write_json(report, REPORTS / "posthoc_strengthening_report.json")
    print("================ POST-HOC OUTPUTS ================")
    print(json.dumps(report, indent=2))
    print("HELD-OUT POST-HOC STRENGTHENING: PASS")


def c8_task_mapping(array_task_id: int) -> tuple[float, int]:
    if array_task_id < 1 or array_task_id > len(C8_THRESHOLDS) * C8_N_SHARDS:
        raise ValueError("C8 array task must be 1..600")
    zero = array_task_id - 1
    return C8_THRESHOLDS[zero // C8_N_SHARDS], zero % C8_N_SHARDS + 1


def run_c8_task(args: argparse.Namespace) -> None:
    ensure_dirs()
    tau, shard = c8_task_mapping(int(args.array_task_id))
    engine.TAU_EVENT = float(tau)
    c7.TAU_EVENT = float(tau)
    task_rows = []
    type_rows = []
    truth_cache = {}
    for track, manifest_path in MANIFESTS.items():
        manifest = read_csv(manifest_path)
        local = manifest.iloc[shard - 1 :: C8_N_SHARDS]
        if local.empty:
            raise RuntimeError(f"Empty C8 shard: {track}/{shard}")
        for row in local.itertuples(index=False):
            key = (str(row.split), str(row.scenario_id))
            if key not in truth_cache:
                truth_cache[key] = diagnostics.load_truth_episodes(*key)
            labels = diagnostics.load_membership_labels(Path(str(row.membership_path)))
            communities = diagnostics.labels_to_communities(labels)
            result = engine.run_evaluator(communities)
            predicted = predicted_episodes_to_c7(communities, result)
            truth = truth_cache[key]
            score = c7.score_scenario(predicted, truth)
            precision = float(np.mean([score["per_type"][event]["precision"] for event in EVENT_TYPES]))
            recall = float(np.mean([score["per_type"][event]["recall"] for event in EVENT_TYPES]))
            task_rows.append(
                {
                    "track": track,
                    "tau_event": tau,
                    "profile": row.profile,
                    "condition_id": row.condition_id,
                    "scenario_id": row.scenario_id,
                    "repeat_key": row.repeat_key,
                    "macro_event_precision": precision,
                    "macro_event_recall": recall,
                    "macro_event_f1": score["macro_event_f1"],
                    "n_predicted_episodes": len(predicted),
                    "n_truth_episodes": len(truth),
                    "episode_inflation_ratio": len(predicted) / len(truth),
                }
            )
            for event_type in EVENT_TYPES:
                metric = score["per_type"][event_type]
                type_rows.append(
                    {
                        "track": track,
                        "tau_event": tau,
                        "profile": row.profile,
                        "condition_id": row.condition_id,
                        "scenario_id": row.scenario_id,
                        "repeat_key": row.repeat_key,
                        "event_type": event_type,
                        "precision": metric["precision"],
                        "recall": metric["recall"],
                        "f1": metric["f1"],
                        "tp": metric["tp"],
                        "fp": metric["fp"],
                        "fn": metric["fn"],
                    }
                )
    suffix = f"tau_{int(round(tau * 100)):02d}_shard_{shard:03d}"
    pd.DataFrame(task_rows).to_csv(C8_SHARDS / f"task_{suffix}.csv", index=False)
    pd.DataFrame(type_rows).to_csv(C8_SHARDS / f"type_{suffix}.csv", index=False)
    print(json.dumps({"status": "PASS", "tau": tau, "shard": shard, "n_rows": len(task_rows)}, indent=2))
    print("C8 THRESHOLD SHARD: PASS")


def hierarchical_c8(frame: pd.DataFrame, value_columns: list[str], groups: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario = frame.groupby(
        ["track", "tau_event", "profile", "condition_id", "scenario_id", *groups],
        as_index=False,
    )[value_columns].median()
    condition = scenario.groupby(
        ["track", "tau_event", "profile", "condition_id", *groups],
        as_index=False,
    )[value_columns].mean()
    macro = condition.groupby(
        ["track", "tau_event", "profile", *groups], as_index=False
    )[value_columns].mean()
    return scenario, macro


def run_c8_collect(_: argparse.Namespace) -> None:
    ensure_dirs()
    task_frames, type_frames = [], []
    for tau in C8_THRESHOLDS:
        for shard in range(1, C8_N_SHARDS + 1):
            suffix = f"tau_{int(round(tau * 100)):02d}_shard_{shard:03d}"
            task_frames.append(read_csv(C8_SHARDS / f"task_{suffix}.csv"))
            type_frames.append(read_csv(C8_SHARDS / f"type_{suffix}.csv"))
    task = pd.concat(task_frames, ignore_index=True)
    per_type = pd.concat(type_frames, ignore_index=True)
    task_scenario, task_macro = hierarchical_c8(
        task,
        ["macro_event_precision", "macro_event_recall", "macro_event_f1", "n_predicted_episodes", "n_truth_episodes", "episode_inflation_ratio"],
        [],
    )
    type_scenario, type_macro = hierarchical_c8(
        per_type, ["precision", "recall", "f1", "tp", "fp", "fn"], ["event_type"]
    )
    task_scenario.to_csv(C8_ROOT / "c8_threshold_scenario.csv", index=False)
    task_macro.to_csv(C8_ROOT / "c8_threshold_profile_summary.csv", index=False)
    type_scenario.to_csv(C8_ROOT / "c8_threshold_event_type_scenario.csv", index=False)
    type_macro.to_csv(C8_ROOT / "c8_threshold_event_type_summary.csv", index=False)

    # Condition-stratified scenario bootstrap for the paper-facing C8 table.
    rng = np.random.default_rng(SEED + 3)
    c8_ci_rows = []
    c8_values = [
        "macro_event_precision",
        "macro_event_recall",
        "macro_event_f1",
        "episode_inflation_ratio",
    ]
    for keys, local in task_scenario.groupby(
        ["track", "tau_event", "profile"], sort=True
    ):
        local = local.reset_index(drop=True)
        if len(local) != 54:
            raise RuntimeError(f"Expected 54 C8 scenarios for {keys}")
        for metric in c8_values:
            draws, _ = condition_bootstrap_samples(
                local, local[metric].to_numpy(float), rng
            )
            low, high = ci(draws)
            c8_ci_rows.append(
                {
                    "track": keys[0],
                    "tau_event": keys[1],
                    "profile": keys[2],
                    "metric": metric,
                    "equal_condition_mean": float(
                        local.groupby("condition_id")[metric].mean().mean()
                    ),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "n_scenarios": 54,
                }
            )
    c8_with_ci = pd.DataFrame(c8_ci_rows)
    c8_with_ci.to_csv(
        C8_ROOT / "c8_threshold_profile_summary_with_ci.csv", index=False
    )
    headline_pr = c8_with_ci[
        c8_with_ci["tau_event"].round(10).eq(0.30)
        & c8_with_ci["metric"].isin(
            ["macro_event_precision", "macro_event_recall", "macro_event_f1"]
        )
    ].copy()
    headline_pr.to_csv(
        TABLES / "heldout_headline_event_precision_recall.csv", index=False
    )

    locked = macro_table("task")
    checks = []
    for track in ("binary", "weighted"):
        for profile in locked[locked["track"].eq(track)]["profile"].unique():
            for locked_metric, c8_metric in (
                ("primary_macro_event_f1", "macro_event_f1"),
                ("episode_inflation_ratio", "episode_inflation_ratio"),
            ):
                expected = locked[
                    locked["track"].eq(track)
                    & locked["profile"].eq(profile)
                    & locked["metric"].eq(locked_metric)
                ]["c9_equal_condition_mean"]
                observed = task_macro[
                    task_macro["track"].eq(track)
                    & task_macro["profile"].eq(profile)
                    & task_macro["tau_event"].round(10).eq(0.30)
                ][c8_metric]
                if len(expected) != 1 or len(observed) != 1:
                    raise RuntimeError(f"C8 locked-reference coverage failed: {track}/{profile}/{locked_metric}")
                delta = float(observed.iloc[0] - expected.iloc[0])
                checks.append({"track": track, "profile": profile, "metric": locked_metric, "locked_value": float(expected.iloc[0]), "c8_tau_0p30": float(observed.iloc[0]), "difference": delta, "pass": abs(delta) <= 1e-10})
    validation = pd.DataFrame(checks)
    validation.to_csv(C8_ROOT / "c8_tau030_reproduction_audit.csv", index=False)
    if not validation["pass"].all():
        raise RuntimeError("C8 tau=0.30 does not reproduce locked held-out scoring")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, track in zip(axes, ("binary", "weighted")):
        for profile in PRIMARY[track]:
            local = task_macro[
                task_macro["track"].eq(track) & task_macro["profile"].eq(profile)
            ].sort_values("tau_event")
            axis.plot(local["tau_event"], local["macro_event_f1"], marker="o", label=profile.replace(f"{track}_", ""))
        axis.axvline(0.30, color="black", linestyle="--", linewidth=1)
        axis.set_title(track.capitalize())
        axis.set_xlabel("tau_event")
        axis.set_ylabel("Corrected macro Event-F1")
        axis.legend(frameon=False)
    figure.suptitle("C8 full-evaluator threshold sensitivity")
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"figure_c8_threshold_sweep.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    report = {
        "status": "PASS",
        "thresholds": C8_THRESHOLDS,
        "full_c3_c7_evaluator_rerun": True,
        "new_fitting": False,
        "tau_0p30_reproduces_locked_scoring": True,
        "interpretation": "post-hoc sensitivity; no parameter reselection",
    }
    write_json(report, REPORTS / "c8_threshold_sweep_report.json")
    print(json.dumps(report, indent=2))
    print("C8 THRESHOLD SWEEP COLLECTOR: PASS")


def agreement_task_map(task_id: int) -> tuple[str, str]:
    if task_id < 1 or task_id > 108:
        raise ValueError("Agreement task must be 1..108")
    track = "binary" if task_id <= 54 else "weighted"
    local_id = task_id if track == "binary" else task_id - 54
    manifest = read_csv(MANIFESTS[track])
    scenarios = sorted(manifest["scenario_id"].astype(str).unique())
    if len(scenarios) != 54:
        raise RuntimeError(f"Expected 54 {track} scenarios")
    return track, scenarios[local_id - 1]


def run_agreement_task(args: argparse.Namespace) -> None:
    ensure_dirs()
    task_id = int(args.array_task_id)
    track, scenario_id = agreement_task_map(task_id)
    manifest = read_csv(MANIFESTS[track])
    local = manifest[
        manifest["scenario_id"].astype(str).eq(scenario_id)
        & manifest["profile"].isin(PRIMARY[track])
    ]
    condition_values = local["condition_id"].astype(str).unique()
    if len(condition_values) != 1:
        raise RuntimeError("Agreement condition lookup failed")
    vectors = {
        profile: [
            diagnostics.load_membership_labels(Path(str(path)))
            for path in group.sort_values("repeat_key")["membership_path"]
        ]
        for profile, group in local.groupby("profile")
    }
    rows = []
    for left, right in itertools.combinations(PRIMARY[track], 2):
        pair_values = []
        for a in vectors[left]:
            for b in vectors[right]:
                weekly = [
                    snapshot_util.normalized_mutual_information(labels_a, labels_b)
                    for labels_a, labels_b in zip(a, b)
                ]
                pair_values.append(float(np.mean(weekly)))
        rows.append(
            {
                "track": track,
                "condition_id": condition_values[0],
                "scenario_id": scenario_id,
                "left_profile": left,
                "right_profile": right,
                "n_cross_repeat_pairs": len(pair_values),
                "partition_agreement_nmi_mean": float(np.mean(pair_values)),
                "partition_agreement_nmi_median": float(np.median(pair_values)),
                "repeat_handling": "all cross-method stochastic-repeat pairs, reduced within scenario",
            }
        )
    pd.DataFrame(rows).to_csv(AGREE_TASKS / f"agreement_task_{task_id:03d}.csv", index=False)
    print(json.dumps({"status": "PASS", "task_id": task_id, "track": track, "scenario_id": scenario_id}, indent=2))
    print("SYNTHETIC AGREEMENT TASK: PASS")


def run_agreement_collect(_: argparse.Namespace) -> None:
    ensure_dirs()
    agreement = pd.concat(
        [read_csv(AGREE_TASKS / f"agreement_task_{task_id:03d}.csv") for task_id in range(1, 109)],
        ignore_index=True,
    )
    scenarios = scenario_table("task")
    nmi = scenarios[scenarios["metric"].eq("mean_nmi")][
        ["track", "condition_id", "scenario_id", "profile", "repeat_median"]
    ]
    left = nmi.rename(columns={"profile": "left_profile", "repeat_median": "left_truth_nmi"})
    right = nmi.rename(columns={"profile": "right_profile", "repeat_median": "right_truth_nmi"})
    merged = agreement.merge(left, on=["track", "condition_id", "scenario_id", "left_profile"], validate="many_to_one").merge(right, on=["track", "condition_id", "scenario_id", "right_profile"], validate="many_to_one")
    merged["pair_accuracy_mean_truth_nmi"] = (merged["left_truth_nmi"] + merged["right_truth_nmi"]) / 2
    merged.to_csv(AGREE_ROOT / "synthetic_agreement_accuracy_scenarios.csv", index=False)
    # Keep the inferential unit at 54 scenarios.  The paper-facing result first
    # averages the three method-pair diagnostics within each scenario; pairwise
    # correlations are retained as an appendix diagnostic.
    overall = (
        merged.groupby(
            ["track", "condition_id", "scenario_id"], as_index=False
        )[[
            "partition_agreement_nmi_mean",
            "pair_accuracy_mean_truth_nmi",
        ]]
        .mean()
    )
    overall.to_csv(
        AGREE_ROOT / "synthetic_agreement_accuracy_scenario_pair_mean.csv",
        index=False,
    )
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for track, local in overall.groupby("track", sort=True):
        local = local.reset_index(drop=True)
        observed = stats.spearmanr(
            local["partition_agreement_nmi_mean"],
            local["pair_accuracy_mean_truth_nmi"],
        )
        draws = np.empty(N_BOOT)
        for iteration in range(N_BOOT):
            idx = stratified_indices(local, rng)
            sampled = local.iloc[idx]
            draws[iteration] = stats.spearmanr(
                sampled["partition_agreement_nmi_mean"],
                sampled["pair_accuracy_mean_truth_nmi"],
            ).statistic
        low, high = ci(draws)
        rows.append(
            {
                "scope": "representation_scenario_pair_mean",
                "track": track,
                "left_profile": "ALL_THREE_PAIRS",
                "right_profile": "ALL_THREE_PAIRS",
                "n_scenarios": len(local),
                "spearman_rho": float(observed.statistic),
                "p_value": float(observed.pvalue),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "interpretation": "agreement may associate with accuracy but never guarantees correctness",
            }
        )
    for keys, local in merged.groupby(["track", "left_profile", "right_profile"], sort=True):
        local = local.reset_index(drop=True)
        observed = stats.spearmanr(local["partition_agreement_nmi_mean"], local["pair_accuracy_mean_truth_nmi"])
        draws = np.empty(N_BOOT)
        for iteration in range(N_BOOT):
            idx = stratified_indices(local, rng)
            sampled = local.iloc[idx]
            draws[iteration] = stats.spearmanr(sampled["partition_agreement_nmi_mean"], sampled["pair_accuracy_mean_truth_nmi"]).statistic
        low, high = ci(draws)
        rows.append({"scope": "method_pair_appendix", "track": keys[0], "left_profile": keys[1], "right_profile": keys[2], "n_scenarios": len(local), "spearman_rho": float(observed.statistic), "p_value": float(observed.pvalue), "bootstrap_ci_low": low, "bootstrap_ci_high": high, "interpretation": "agreement may associate with accuracy but never guarantees correctness"})
    correlations = pd.DataFrame(rows)
    correlations.to_csv(AGREE_ROOT / "synthetic_agreement_accuracy_spearman.csv", index=False)
    report = {"status": "PASS", "n_scenarios_per_representation": 54, "analysis_unit": "scenario", "paper_facing_correlation": "within-scenario mean across the three method pairs, then one Spearman correlation per representation", "agreement": "mean weekly NMI over all cross-method repeat pairs", "accuracy": "mean of the two methods' held-out truth NMI", "bootstrap": "condition-stratified", "correctness_claim_permitted": False}
    write_json(report, REPORTS / "synthetic_agreement_report.json")
    print(correlations.to_string(index=False))
    print(json.dumps(report, indent=2))
    print("SYNTHETIC AGREEMENT COLLECTOR: PASS")


def run_audit(_: argparse.Namespace) -> None:
    required = [
        REPORTS / "paper_strengthening_preflight.json",
        REPORTS / "posthoc_strengthening_report.json",
        REPORTS / "c8_threshold_sweep_report.json",
        REPORTS / "synthetic_agreement_report.json",
        TABLES / "all_relevant_pairwise_effects_ci.csv",
        TABLES / "heldout_event_type_prf_with_ci.csv",
        TABLES / "method_representation_interaction_tests.csv",
        TABLES / "real_event_normalisation_by_method.csv",
        TABLES / "heldout_headline_event_precision_recall.csv",
        C8_ROOT / "c8_tau030_reproduction_audit.csv",
        AGREE_ROOT / "synthetic_agreement_accuracy_spearman.csv",
    ]
    checks = [{"path": str(path), "exists_nonempty": path.is_file() and path.stat().st_size > 0} for path in required]
    status = all(row["exists_nonempty"] for row in checks)
    report = {"status": "PASS" if status else "FAIL", "new_fitting": False, "posthoc_disclosure_required": True, "checks": checks}
    write_json(report, REPORTS / "paper_strengthening_final_audit.json")
    print(json.dumps(report, indent=2))
    if not status:
        raise RuntimeError("Paper strengthening audit failed")
    print("PAPER STRENGTHENING FINAL AUDIT: PASS")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser()
    sub = command.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("posthoc")
    c8_task = sub.add_parser("c8-task")
    c8_task.add_argument("--array-task-id", type=int, required=True)
    sub.add_parser("c8-collect")
    agreement_task = sub.add_parser("agreement-task")
    agreement_task.add_argument("--array-task-id", type=int, required=True)
    sub.add_parser("agreement-collect")
    sub.add_parser("audit")
    return command


def main() -> None:
    args = parser().parse_args()
    commands = {
        "preflight": run_preflight,
        "posthoc": run_posthoc,
        "c8-task": run_c8_task,
        "c8-collect": run_c8_collect,
        "agreement-task": run_agreement_task,
        "agreement-collect": run_agreement_collect,
        "audit": run_audit,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
