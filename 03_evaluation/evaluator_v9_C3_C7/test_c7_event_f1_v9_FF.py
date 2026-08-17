"""C7 gate tests (Work Instruction C7). Each test asserts a single scoring
property. Run: python3 test_c7_event_f1.py"""

from phase2_v9_event_f1_evaluator_FF import (
    Episode, score_scenario, jaccard, temporal_overlap, direction_agreement,
    eligible, TAU_EVENT,
)


def S(a, b):
    return frozenset(range(a, b))


def ep(eid, et, onset, s, e, part, aff=None, pr=None, ch=None,
       grow="", contr="", sign="", grow_set=None, contr_set=None):
    return Episode(eid, et, onset, s, e, part,
                   aff if aff is not None else frozenset(),
                   pr if pr is not None else frozenset(),
                   ch if ch is not None else frozenset(),
                   grow, contr,
                   grow_set if grow_set is not None else frozenset(),
                   contr_set if contr_set is not None else frozenset(),
                   sign)


results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


# 1. perfect match -> F1 = 1 for that type, macro reflects only that type present
t = [ep("T1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
p = [ep("P1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
r = score_scenario(p, t)
check("perfect_match_f1_1", abs(r["per_type"]["split"]["f1"] - 1.0) < 1e-9,
      f"f1={r['per_type']['split']['f1']}")

# 2. wrong event type cannot match (split prediction vs merge truth)
t = [ep("T1", "merge", 5, 5, 7, S(0, 100))]
p = [ep("P1", "split", 5, 5, 7, S(0, 100))]
r = score_scenario(p, t)
check("wrong_type_no_tp",
      r["per_type"]["split"]["tp"] == 0 and r["per_type"]["merge"]["tp"] == 0,
      f"split_tp={r['per_type']['split']['tp']} merge_tp={r['per_type']['merge']['tp']}")

# 3. same type but onset outside window -> no TP (onset far from true window)
t = [ep("T1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
p = [ep("P1", "split", 20, 20, 22, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
r = score_scenario(p, t)
check("onset_outside_window_no_tp", r["per_type"]["split"]["tp"] == 0,
      f"tp={r['per_type']['split']['tp']}")

# 3b. participant Jaccard below tau -> ineligible even with onset in window
t = [ep("T1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
p = [ep("P1", "split", 5, 5, 7, S(0, 20), pr=S(0, 20), ch=S(0, 20))]  # J=0.20<tau
r = score_scenario(p, t)
check("participant_below_tau_no_tp", r["per_type"]["split"]["tp"] == 0,
      f"J={jaccard(S(0,20),S(0,100)):.2f} tp={r['per_type']['split']['tp']}")

# 4. one prediction matching two truths chooses only one
t = [ep("T1", "split", 5, 5, 6, S(0, 100), pr=S(0, 100), ch=S(0, 100)),
     ep("T2", "split", 6, 6, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
p = [ep("P1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
r = score_scenario(p, t)
check("one_pred_two_truths_one_tp",
      r["per_type"]["split"]["tp"] == 1 and r["per_type"]["split"]["fn"] == 1,
      f"tp={r['per_type']['split']['tp']} fn={r['per_type']['split']['fn']}")

# 5. two predictions matching one truth chooses only one
t = [ep("T1", "split", 5, 5, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
p = [ep("P1", "split", 5, 5, 6, S(0, 100), pr=S(0, 100), ch=S(0, 100)),
     ep("P2", "split", 6, 6, 7, S(0, 100), pr=S(0, 100), ch=S(0, 100))]
r = score_scenario(p, t)
check("two_preds_one_truth_one_tp",
      r["per_type"]["split"]["tp"] == 1 and r["per_type"]["split"]["fp"] == 1,
      f"tp={r['per_type']['split']['tp']} fp={r['per_type']['split']['fp']}")

# 6. divergence role swap fails direction agreement (still eligible, da=0).
# Roles are matched by NODE SETS, not lineage-id labels (WI: not arbitrary ids).
t = [ep("T1", "asymmetric_divergence", 5, 5, 7, S(0, 100),
        grow_set=S(0, 50), contr_set=S(50, 100))]
p = [ep("P1", "asymmetric_divergence", 5, 5, 7, S(0, 100),
        grow_set=S(50, 100), contr_set=S(0, 50))]   # node-set swapped
da = direction_agreement(p[0], t[0])
check("divergence_role_swap_da_0", da == 0.0, f"da={da}")

# 6b. divergence with matching node-set roles across different lineage-id
# namespaces scores da=1 (the id-label bug would force 0 here).
t = [ep("T1", "asymmetric_divergence", 5, 5, 7, S(0, 100),
        grow="G_grow", contr="G_contr", grow_set=S(0, 50), contr_set=S(50, 100))]
p = [ep("P1", "asymmetric_divergence", 5, 5, 7, S(0, 100),
        grow="L_grow", contr="L_contr", grow_set=S(0, 50), contr_set=S(50, 100))]
da = direction_agreement(p[0], t[0])
check("divergence_nodeset_roles_da_1", da == 1.0, f"da={da}")

# 7. participant_set drives main score; affected_set is diagnostic only.
# Identical participant sets but disjoint affected sets: score must be unchanged
# by affected, and affected_jaccard reported separately.
t = [ep("T1", "growth", 5, 5, 7, S(0, 100), aff=S(0, 50), sign="+")]
p = [ep("P1", "growth", 5, 5, 7, S(0, 100), aff=S(500, 550), sign="+")]
r = score_scenario(p, t)
mp = r["matched_event_pairs"]
row = mp[mp["pred_episode_id"] == "P1"].iloc[0]
check("participant_main_affected_diagnostic",
      abs(row["participant_jaccard"] - 1.0) < 1e-9 and
      row["affected_jaccard_diagnostic"] == 0.0 and
      row["direction_agreement"] == 1.0,
      f"pj={row['participant_jaccard']} aff={row['affected_jaccard_diagnostic']}")

# 8. split parent/child reversal scores direction_agreement 0
t = [ep("T1", "split", 5, 5, 7, S(0, 100), pr=S(0, 60), ch=S(60, 100))]
p = [ep("P1", "split", 5, 5, 7, S(0, 100), pr=S(60, 100), ch=S(0, 60))]  # swapped
da = direction_agreement(p[0], t[0])
check("split_reversal_da_0", da == 0.0, f"da={da}")

# 9. maximum-weight assignment is not greedy. P1 best single match is T1, but
# choosing P1-T2 plus P2-T1 gives the larger total weight.
t = [
    ep("T1", "growth", 5, 5, 8, S(0, 100), sign="+"),
    ep("T2", "growth", 5, 5, 8, S(100, 200), sign="+"),
]
p = [
    # P1-T1 score: pj .80, temporal 1, direction 1 => .90
    # P1-T2 score: pj .70, temporal 1, direction 1 => .85
    ep("P1", "growth", 5, 5, 8, frozenset(list(range(0, 80)) + list(range(100, 170))), sign="+"),
    # P2-T1 score: pj .70, temporal 1, direction 1 => .85
    # P2-T2 ineligible: participant Jaccard 0
    ep("P2", "growth", 5, 5, 8, S(0, 70), sign="+"),
]
r = score_scenario(p, t)
matched = set(zip(r["matched_event_pairs"]["pred_episode_id"], r["matched_event_pairs"]["matched_true_episode_id"]))
check("maximum_weight_assignment_not_greedy",
      ("P1", "T2") in matched and ("P2", "T1") in matched,
      f"matched={matched}")


def main():
    # 10. empty-empty type is UNDEFINED (f1=None), excluded from macro, not 1.0.
    r = score_scenario([], [])
    check("empty_type_f1_none",
          all(r["per_type"][et]["f1"] is None for et in
              ["birth", "growth", "split", "contraction",
               "asymmetric_divergence", "death", "merge"]),
          f"macro={r['macro_event_f1']}")
    check("empty_scenario_macro_none", r["macro_event_f1"] is None,
          f"macro={r['macro_event_f1']}")

    # 11. a true episode with no prediction of that type scores f1=0 (not None):
    # fn>0 so the type is DEFINED and correctly penalised.
    t = [ep("T1", "merge", 5, 5, 7, S(0, 100))]
    r = score_scenario([], t)
    check("missed_true_f1_zero",
          r["per_type"]["merge"]["f1"] == 0.0 and
          r["per_type"]["merge"]["fn"] == 1,
          f"merge={r['per_type']['merge']}")

    npass = sum(1 for _, ok, _ in results if ok)
    n = len(results)
    print(f"C7 gate tests: {npass}/{n} PASS")
    for name, ok, detail in results:
        mark = "OK " if ok else "XX "
        print(f"  {mark}{name}" + (f"   [{detail}]" if not ok else ""))
    return npass, n


if __name__ == "__main__":
    import sys
    npass, n = main()
    sys.exit(0 if npass == n else 1)
