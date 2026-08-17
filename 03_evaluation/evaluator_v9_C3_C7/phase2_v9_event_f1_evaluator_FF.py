"""
C7 -- episode matching against ground truth and macro Event-F1 (Work Instruction
v9, Part C, C7 / C9).

This module scores predicted lifecycle episodes against ground-truth episodes. It
is deliberately separate from the C3-C6 engine (phase2_step06_pilot5_v9_gate) but
imports its constants so the two cannot drift.

WI C7 eligibility (a predicted and a true episode of the SAME type are eligible):
  1. event type matches;
  2. detected onset lies within the true [start_week, end_week] window, with a
     +/- 1 week timing tolerance;
  3. participant-set Jaccard >= TAU_EVENT.
Direction is NOT an eligibility gate; it is scored independently.

match_score = 0.50 * participant_jaccard
            + 0.25 * temporal_overlap (window intersection / union)
            + 0.25 * direction_agreement (role-wise, binary)

Assignment: maximum-weight one-to-one within each event type. Each predicted and
each true episode is used at most once. There is NO secondary score threshold:
TP = an assigned eligible pair; FP = an unassigned prediction; FN = an unassigned
true episode. Introducing a score cutoff would add an undeclared evaluator
parameter (A4) and is prohibited.

Reported per event type: precision, recall, F1, mean onset error. Macro Event-F1
is the unweighted mean of the seven per-type F1 values (persistence excluded).
affected-set Jaccard is stored as a diagnostic and never affects eligibility or
score.

DESIGN DECISIONS NOT SPECIFIED BY THE WORK INSTRUCTION (chosen for defensibility
and consistency with community-detection benchmarking practice):

  D1. Undefined F1 convention. A type with no predicted AND no true episodes is
      UNDEFINED (f1=None) and is EXCLUDED from the macro mean, rather than scored
      1.0. Scoring empty-empty as 1.0 would let a method that emits nothing inflate
      its macro. This matches sklearn's zero_division handling and standard IR
      practice. In this study every synthetic scenario's ground truth carries all
      seven categories (WI B3), so on real scoring every type is defined; the guard
      exists for partial-type use and reviewer-proofing.

  D2. Divergence role matching by node set, not lineage id. WI C7 states direction
      is "not a comparison of arbitrary lineage-ID labels." Predicted and true
      lineage ids are in different namespaces, so the growing/contracting roles are
      matched by participant NODE-SET overlap (growing-to-growing beats the swapped
      pairing). Label equality is used only as a fallback when no node sets are
      supplied (unit tests).

  D3. Exact maximum-weight assignment. WI says "maximum-weight one-to-one" without
      naming an algorithm. Because per-type per-scenario episode counts are small
      (single digits), an exact branch-and-bound search is used; it is verified
      equal to a brute-force optimum. For large instances swap in
      scipy.optimize.linear_sum_assignment. A greedy heuristic is NOT used because
      it can be sub-optimal and would understate a method's true best matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

try:
    # share constants with the C3-C6 engine so the two cannot drift
    from phase2_step06_pilot5_v9_gate_FF import TAU_EVENT, MIN_EVENT_SIZE, N_ACTIVE
except Exception:                                   # standalone fallback
    TAU_EVENT, MIN_EVENT_SIZE, N_ACTIVE = 0.30, 5, 1000

ONSET_TOLERANCE = 1                                 # +/- 1 week (C7 rule 2)
SEVEN_CATEGORIES = ["birth", "growth", "split", "contraction",
                    "asymmetric_divergence", "death", "merge"]


# --------------------------------------------------------------------------- #
# episode container                                                            #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Episode:
    episode_id: str
    event_type: str
    onset_week: int
    start_week: int
    end_week: int
    participant_set: frozenset          # main overlap term
    affected_set: frozenset = frozenset()   # diagnostic only
    # role sets for direction_agreement (event-type specific)
    parent_roles: frozenset = frozenset()   # split parent / merge parents
    child_roles: frozenset = frozenset()    # split children / merge child
    growing_lineage: str = ""               # divergence (diagnostic label only)
    contracting_lineage: str = ""           # divergence (diagnostic label only)
    growing_set: frozenset = frozenset()    # divergence: growing branch node set
    contracting_set: frozenset = frozenset()  # divergence: contracting branch nodes
    sign: str = ""                          # growth: '+', contraction: '-'


# --------------------------------------------------------------------------- #
# scoring helpers                                                              #
# --------------------------------------------------------------------------- #
def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def temporal_overlap(ps, pe, ts, te) -> float:
    inter = max(0, min(pe, te) - max(ps, ts) + 1)
    union = max(pe, te) - min(ps, ts) + 1
    return inter / union if union > 0 else 0.0


def onset_in_window(pred_onset: int, true_start: int, true_end: int) -> bool:
    return (true_start - ONSET_TOLERANCE) <= pred_onset <= (true_end + ONSET_TOLERANCE)


def direction_agreement(pred: Episode, true: Episode) -> float:
    """Role-wise binary orientation test (C7). Not a Jaccard threshold and not a
    comparison of arbitrary lineage-id labels."""
    et = pred.event_type
    if et in ("birth", "death"):
        return 1.0                       # orientation inherent in the event type
    if et == "split":
        # predicted parent role corresponds to true parent role AND predicted
        # child roles to true child roles; a pure parent<->child reversal -> 0.
        forward = (jaccard(pred.parent_roles, true.parent_roles) > 0 and
                   jaccard(pred.child_roles, true.child_roles) > 0)
        if _is_pure_reversal(pred, true):
            return 0.0
        return 1.0 if forward else 0.0
    if et == "merge":
        forward = (jaccard(pred.parent_roles, true.parent_roles) > 0 and
                   jaccard(pred.child_roles, true.child_roles) > 0)
        if _is_pure_reversal(pred, true):
            return 0.0
        return 1.0 if forward else 0.0
    if et in ("growth", "contraction"):
        # start-to-end sign and lineage direction match
        return 1.0 if pred.sign == true.sign and pred.sign != "" else 0.0
    if et == "asymmetric_divergence":
        # WI C7: "not a comparison of arbitrary lineage-ID labels." Predicted and
        # true lineage ids are in different namespaces, so roles are matched by
        # NODE-SET overlap: the predicted growing branch must overlap the true
        # growing branch (and contracting with contracting) more than the swapped
        # pairing. A role swap scores 0.
        forward = (jaccard(pred.growing_set, true.growing_set) +
                   jaccard(pred.contracting_set, true.contracting_set))
        swapped = (jaccard(pred.growing_set, true.contracting_set) +
                   jaccard(pred.contracting_set, true.growing_set))
        # fall back to label equality only if no node sets were supplied
        if not (pred.growing_set or pred.contracting_set or
                true.growing_set or true.contracting_set):
            g_ok = pred.growing_lineage == true.growing_lineage
            c_ok = pred.contracting_lineage == true.contracting_lineage
            swap = (pred.growing_lineage == true.contracting_lineage and
                    pred.contracting_lineage == true.growing_lineage)
            return 1.0 if (g_ok and c_ok and not swap) else 0.0
        return 1.0 if forward > swapped else 0.0
    return 0.0


def _is_pure_reversal(pred: Episode, true: Episode) -> bool:
    """True when predicted parent/child roles are the true child/parent roles
    swapped (used so split/merge reversal scores 0)."""
    return (jaccard(pred.parent_roles, true.child_roles) > 0 and
            jaccard(pred.child_roles, true.parent_roles) > 0 and
            jaccard(pred.parent_roles, true.parent_roles) == 0 and
            jaccard(pred.child_roles, true.child_roles) == 0)


def match_score(pred: Episode, true: Episode) -> dict:
    pj = jaccard(pred.participant_set, true.participant_set)
    to = temporal_overlap(pred.start_week, pred.end_week,
                          true.start_week, true.end_week)
    da = direction_agreement(pred, true)
    score = 0.50 * pj + 0.25 * to + 0.25 * da
    return {"participant_jaccard": pj, "temporal_overlap": to,
            "direction_agreement": da, "match_score": score,
            "affected_jaccard": jaccard(pred.affected_set, true.affected_set)}


def eligible(pred: Episode, true: Episode) -> bool:
    """C7 eligibility: same type, onset in true window (+/-1), participant
    Jaccard >= TAU_EVENT. Direction is NOT part of eligibility."""
    if pred.event_type != true.event_type:
        return False
    if not onset_in_window(pred.onset_week, true.start_week, true.end_week):
        return False
    if jaccard(pred.participant_set, true.participant_set) + 1e-9 < TAU_EVENT:
        return False
    return True


# --------------------------------------------------------------------------- #
# maximum-weight one-to-one assignment within an event type                    #
# --------------------------------------------------------------------------- #
def _assign(pairs, n_pred, n_true):
    """Maximum-weight one-to-one assignment within one event type.

    Episode counts per type per scenario are small in this study, so an exact
    branch-and-bound search avoids adding a SciPy dependency while still honoring
    the WI wording. Ties are deterministic: higher total score, then more pairs,
    then lexicographically smaller (pred_idx, true_idx) pairs.
    """
    rows_by_pred = {}
    for pair in pairs:
        rows_by_pred.setdefault(pair["pred_idx"], []).append(pair)
    for pred_idx in rows_by_pred:
        rows_by_pred[pred_idx] = sorted(
            rows_by_pred[pred_idx],
            key=lambda x: (-x["match_score"], x["true_idx"]),
        )

    pred_ids = sorted(rows_by_pred)
    best_score = -1.0
    best_pairs = []
    best_key = ()

    def candidate_key(chosen):
        return tuple((p["pred_idx"], p["true_idx"]) for p in sorted(chosen, key=lambda x: (x["pred_idx"], x["true_idx"])))

    def better(chosen, score):
        nonlocal best_score, best_pairs, best_key
        key = candidate_key(chosen)
        if score > best_score + 1e-12:
            best_score, best_pairs, best_key = score, list(chosen), key
            return
        if abs(score - best_score) <= 1e-12:
            if len(chosen) > len(best_pairs) or (len(chosen) == len(best_pairs) and key < best_key):
                best_score, best_pairs, best_key = score, list(chosen), key

    def search(pos, used_true, chosen, score):
        if pos == len(pred_ids):
            better(chosen, score)
            return

        # Option 1: leave this prediction unmatched.
        search(pos + 1, used_true, chosen, score)

        # Option 2: match it to any still-free eligible true episode.
        pred_idx = pred_ids[pos]
        for pair in rows_by_pred.get(pred_idx, []):
            true_idx = pair["true_idx"]
            if true_idx in used_true:
                continue
            used_true.add(true_idx)
            chosen.append(pair)
            search(pos + 1, used_true, chosen, score + pair["match_score"])
            chosen.pop()
            used_true.remove(true_idx)

    search(0, set(), [], 0.0)
    return sorted(best_pairs, key=lambda x: (x["pred_idx"], x["true_idx"]))


# --------------------------------------------------------------------------- #
# per-scenario scoring                                                         #
# --------------------------------------------------------------------------- #
def score_scenario(predicted: list[Episode], truth: list[Episode]) -> dict:
    """Return per-type metrics, macro Event-F1, matched-pair and pair-score
    tables for one scenario."""
    pair_rows, matched_rows = [], []
    per_type = {}

    for et in SEVEN_CATEGORIES:
        preds = [(i, e) for i, e in enumerate(predicted) if e.event_type == et]
        trues = [(j, e) for j, e in enumerate(truth) if e.event_type == et]

        # eligible pairs only
        elig = []
        for pi, pe in preds:
            for ti, te in trues:
                if eligible(pe, te):
                    sc = match_score(pe, te)
                    row = {"event_type": et, "pred_idx": pi, "true_idx": ti,
                           "pred_episode_id": pe.episode_id,
                           "true_episode_id": te.episode_id, **sc}
                    elig.append(row)
                    pair_rows.append(row)

        chosen = _assign(elig, len(preds), len(trues))
        tp = len(chosen)
        fp = len(preds) - tp
        fn = len(trues) - tp

        matched_pred = {c["pred_idx"] for c in chosen}
        matched_true = {c["true_idx"] for c in chosen}
        onset_errors = []
        for c in chosen:
            pe = predicted[c["pred_idx"]]; te = truth[c["true_idx"]]
            onset_errors.append(abs(pe.onset_week - te.start_week))
            matched_rows.append({
                "event_type": et,
                "pred_episode_id": pe.episode_id,
                "matched_true_episode_id": te.episode_id,
                "match_score": c["match_score"],
                "participant_jaccard": c["participant_jaccard"],
                "temporal_overlap": c["temporal_overlap"],
                "direction_agreement": c["direction_agreement"],
                "affected_jaccard_diagnostic": c["affected_jaccard"],
                "onset_error": abs(pe.onset_week - te.start_week),
            })
        # unmatched reasons
        for pi, pe in preds:
            if pi not in matched_pred:
                matched_rows.append({
                    "event_type": et, "pred_episode_id": pe.episode_id,
                    "matched_true_episode_id": "", "match_score": 0.0,
                    "unmatched_reason": "false_positive_no_eligible_true"})
        for ti, te in trues:
            if ti not in matched_true:
                matched_rows.append({
                    "event_type": et, "pred_episode_id": "",
                    "matched_true_episode_id": te.episode_id, "match_score": 0.0,
                    "unmatched_reason": "false_negative_missed_true"})

        # Precision/recall/F1 with an explicit undefined-case convention.
        # DECISION (not in WI; see module note): a type with no predicted AND no
        # true episodes is UNDEFINED, not a perfect score. Returning f1=1.0 for the
        # empty-empty case would inflate macro Event-F1 for any method that simply
        # emits nothing. We therefore mark such a type f1=None and EXCLUDE it from
        # the macro mean. In this study every synthetic scenario's ground truth
        # contains all seven categories (WI B3), so this case does not arise on
        # real scoring; the guard exists for defensibility and partial-type use.
        if (tp + fp + fn) == 0:
            precision = recall = f1 = None            # undefined, excluded from macro
        else:
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if (precision + recall) else 0.0)
        per_type[et] = {"tp": tp, "fp": fp, "fn": fn,
                        "precision": precision, "recall": recall, "f1": f1,
                        "mean_onset_error": (sum(onset_errors) / len(onset_errors)
                                             if onset_errors else float("nan"))}

    # Macro Event-F1: unweighted mean over the seven categories, EXCLUDING any
    # type whose F1 is undefined (no predicted and no true episodes). If every
    # type is undefined (empty scenario) the macro is undefined (None).
    defined_f1 = [per_type[et]["f1"] for et in SEVEN_CATEGORIES
                  if per_type[et]["f1"] is not None]
    macro_f1 = (sum(defined_f1) / len(defined_f1)) if defined_f1 else None
    n_defined_types = len(defined_f1)
    return {
        "per_type": per_type,
        "macro_event_f1": macro_f1,
        "n_defined_types": n_defined_types,
        "event_pair_scores": pd.DataFrame(pair_rows),
        "matched_event_pairs": pd.DataFrame(matched_rows),
        "event_type_metrics": pd.DataFrame(
            [{"event_type": et, **m} for et, m in per_type.items()]),
    }
