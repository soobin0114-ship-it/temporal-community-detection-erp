#!/usr/bin/env python3
"""Shared D3.13 symmetric community-membership F1 implementation.

For each snapshot:
  1. build the true-by-predicted pairwise community F1 matrix;
  2. zero-pad it to K=max(K_true, K_pred);
  3. solve the maximum-weight one-to-one Hungarian assignment;
  4. average over all K positions, including unmatched zero-score groups.

This module is the single implementation used by calibration diagnostics and
held-out scoring.  It intentionally contains no model-selection logic.
"""

from __future__ import annotations

import functools
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - CSF Anaconda provides scipy.
    linear_sum_assignment = None


DEFINITION_VERSION = "D3.13_symmetric_Kmax_zero_pad_v1"


def pairwise_community_f1(
    true_labels: Iterable[int],
    predicted_labels: Iterable[int],
) -> np.ndarray:
    truth = np.asarray(list(true_labels))
    predicted = np.asarray(list(predicted_labels))
    if truth.shape != predicted.shape:
        raise ValueError(
            f"Truth/prediction length mismatch: {len(truth)} != {len(predicted)}"
        )
    true_values = np.array(sorted(pd.unique(truth)))
    predicted_values = np.array(sorted(pd.unique(predicted)))
    matrix = np.zeros((len(true_values), len(predicted_values)), dtype=float)
    for row, true_value in enumerate(true_values):
        true_mask = truth == true_value
        for column, predicted_value in enumerate(predicted_values):
            predicted_mask = predicted == predicted_value
            tp = int(np.sum(true_mask & predicted_mask))
            fp = int(np.sum(~true_mask & predicted_mask))
            fn = int(np.sum(true_mask & ~predicted_mask))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            matrix[row, column] = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
    return matrix


def _fallback_assignment(padded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = int(padded.shape[0])
    if size > 16:
        raise RuntimeError(
            "scipy is required for exact symmetric node F1 when K>16"
        )

    @functools.lru_cache(maxsize=None)
    def solve(row: int, used_mask: int) -> tuple[float, tuple[int, ...]]:
        if row == size:
            return 0.0, ()
        best_score = -1.0
        best_columns: tuple[int, ...] | None = None
        for column in range(size):
            if used_mask & (1 << column):
                continue
            rest_score, rest_columns = solve(
                row + 1, used_mask | (1 << column)
            )
            candidate_score = float(padded[row, column]) + rest_score
            candidate_columns = (column,) + rest_columns
            if candidate_score > best_score + 1e-12 or (
                abs(candidate_score - best_score) <= 1e-12
                and (
                    best_columns is None
                    or candidate_columns < best_columns
                )
            ):
                best_score = candidate_score
                best_columns = candidate_columns
        assert best_columns is not None
        return best_score, best_columns

    _, columns = solve(0, 0)
    return np.arange(size, dtype=int), np.asarray(columns, dtype=int)


def symmetric_node_classification_f1(
    true_labels: Iterable[int],
    predicted_labels: Iterable[int],
) -> float:
    matrix = pairwise_community_f1(true_labels, predicted_labels)
    n_true, n_predicted = matrix.shape
    if n_true == 0 and n_predicted == 0:
        return float("nan")
    size = max(n_true, n_predicted)
    padded = np.zeros((size, size), dtype=float)
    padded[:n_true, :n_predicted] = matrix
    if linear_sum_assignment is None:
        rows, columns = _fallback_assignment(padded)
    else:
        rows, columns = linear_sum_assignment(-padded)
    return float(np.mean(padded[rows, columns]))


def snapshot_assignment_summary(
    predicted_labels_by_week: list[list[int]],
    true_labels_by_week: list[list[int]],
) -> dict[str, float | str]:
    if len(predicted_labels_by_week) != len(true_labels_by_week):
        raise ValueError(
            "Predicted and true label sequences have different week counts"
        )
    values = [
        symmetric_node_classification_f1(truth, predicted)
        for predicted, truth in zip(
            predicted_labels_by_week, true_labels_by_week
        )
    ]
    if not values or not np.isfinite(values).all():
        raise RuntimeError("Non-finite or empty symmetric node-F1 sequence")
    return {
        "mean_assignment_macro_f1": float(np.mean(values)),
        "median_assignment_macro_f1": float(np.median(values)),
        "min_assignment_macro_f1": float(np.min(values)),
        "max_assignment_macro_f1": float(np.max(values)),
        "assignment_f1_definition_version": DEFINITION_VERSION,
    }


def self_test() -> None:
    perfect = symmetric_node_classification_f1(
        [0, 0, 1, 1], [8, 8, 4, 4]
    )
    if not np.isclose(perfect, 1.0):
        raise AssertionError(f"Label-invariant perfect match failed: {perfect}")

    over = symmetric_node_classification_f1(
        [0, 0, 1, 1], [9, 8, 7, 7]
    )
    under = symmetric_node_classification_f1(
        [9, 8, 7, 7], [0, 0, 1, 1]
    )
    if not np.isclose(over, under):
        raise AssertionError(
            f"Symmetry failed: forward={over}, reverse={under}"
        )
    if not over < 1.0:
        raise AssertionError("Unmatched-community penalty was not applied")

    toy = symmetric_node_classification_f1(
        [0, 0, 1, 1], [0, 2, 1, 1]
    )
    if not np.isclose(toy, 5 / 9):
        raise AssertionError(f"Known Kmax toy result failed: {toy}")

