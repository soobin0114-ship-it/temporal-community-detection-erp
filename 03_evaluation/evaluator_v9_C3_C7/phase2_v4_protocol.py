"""
Shared constants for Phase 2 method comparison under FINAL WORK INSTRUCTION v4.

This module is intentionally small and dependency-light.  It locks the common
study constants that must not drift between scripts.
"""

from __future__ import annotations

from pathlib import Path


# This file lives two directories below the repository root after release
# curation: 03_evaluation/evaluator_v9_C3_C7/phase2_v4_protocol.py.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CASE = "case2"
N_ACTIVE = 1000
N_NODES = 1000
T_WEEKS = 30
MIN_EVENT_SIZE = max(3, int(0.005 * N_ACTIVE + 0.999999))
TAU_EVENT_PRIMARY = 0.30
TAU_EVENT_SENSITIVITY = [0.10, 0.20, 0.30, 0.40, 0.50]

MU_VALUES = [0.1, 0.3, 0.5]
SPARSITY_TO_AVG_DEGREE = {
    "sparse": 5.0,
    "moderate": 10.0,
    "dense": 20.0,
}
CALIBRATION_SEEDS = list(range(1, 15))
TEST_SEEDS = list(range(15, 21))

EVENT_F1_CATEGORIES = [
    "birth",
    "growth",
    "split",
    "contraction",
    "asymmetric_divergence",
    "death",
    "merge",
]

LOUVAIN_SEEDS = [1, 7, 13, 21, 42, 101, 202, 303, 404, 505]
LOUVAIN_GAMMA_COARSE = [0.2, 0.5, 1.0, 1.5, 2.0]

MUCHA_GAMMA_COARSE = [0.2, 0.5, 1.0, 1.5, 2.0]
MUCHA_ALPHA_COARSE = [0, 0.1, 0.25, 0.5, 1, 2, 4]

DSBM_QMIN = 2
DSBM_QMAX_INITIAL = 12
DSBM_EXTERNAL_RUNS = 5
DSBM_PERTURBATION_RATE = 0.2
DSBM_ITER_MAX = 50

SYNTHETIC_ROOT = PROJECT_ROOT / "01_data" / "synthetic"
SCENARIO_INDEX_PATH = SYNTHETIC_ROOT / "scenario_index.csv"
CASE_ROOT = SYNTHETIC_ROOT / CASE

PHASE2_ROOT = PROJECT_ROOT / "03_experiments" / "phase2_method_comparison_v4"
CONFIG_DIR = PHASE2_ROOT / "configs"
DATA_DIR = PHASE2_ROOT / "data"
REPORT_DIR = PHASE2_ROOT / "reports"
FIGURE_DIR = PHASE2_ROOT / "figures"


def condition_id(mu: float, sparsity: str) -> str:
    """Return the nine-condition label used for macro aggregation."""
    mu_label = {0.1: "easy", 0.3: "mid", 0.5: "hard"}.get(float(mu), f"mu{mu:g}")
    sparsity_label = {"sparse": "sparse", "moderate": "mod", "dense": "dense"}[str(sparsity)]
    return f"{mu_label}-{sparsity_label}"
