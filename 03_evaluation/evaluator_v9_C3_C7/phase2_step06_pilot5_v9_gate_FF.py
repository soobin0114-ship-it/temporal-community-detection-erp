"""
Step 06 / Pilot 5 -- v9 16/16 evaluator gate.

Rewritten against Master Work Instruction v9, Part C (C1-C7). This supersedes the
v4 residual suite (10/10), which used a v8-era one-directional primary rule and a
2-field tie-break. The v9 gate requires:

    C4  matching table  : bidirectional primary flags, mutual_primary, bipartite
                          components, 5-field lexicographic tie-break, computed
                          once per transition and then consumed read-only.
    C3  lineage         : per-component mutual-primary inheritance; lineage START
                          is not a birth and lineage TERMINATION is not a death.
    C5  candidates      : birth / death / split / merge by valid-link + size gate;
                          monotonic growth / contraction; asymmetric divergence.
    C6  consolidation   : lineage-based canonical direction.

    SCOPE: this module implements and gates C3-C6 (lineage assignment, event
    candidates, monotonic episodes, consolidation) with exact per-type episode
    counts and permutation invariance for the complex cases. C7 (ground-truth
    matching and Event-F1) is NOT implemented here; it must be built and pass
    separately before any calibration metric is interpreted. The workbook labels
    this explicitly as v9_C3_C6_episode_gate with c7_status = NOT IMPLEMENTED.

Design rules honoured here:
  * The matching table is the single source of truth. C3 and C5 read it; they
    never recompute Jaccard or re-derive primary/mutual flags.
  * Every ordering that could otherwise depend on iteration order goes through the
    locked 5-field link-order key, so outputs are permutation-invariant after
    canonical sorting.
  * Constants follow C1. N_ACTIVE is a fixed code constant, never recomputed from
    weekly non-isolated counts.

This module is import-safe (no side effects at import). Run as a script to build
the workbook and print PASS/FAIL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import pandas as pd

import phase2_v4_protocol as protocol


# --------------------------------------------------------------------------- #
# C1 constants (Work Instruction Part C, C1)                                   #
# --------------------------------------------------------------------------- #
# Constants are imported from the shared protocol module so the C3-C6 gate and
# C7 evaluator cannot silently drift. The realised values are recorded in the
# workbook summary sheet.
TAU_EVENT = protocol.TAU_EVENT_PRIMARY
N_ACTIVE = protocol.N_ACTIVE
MIN_EVENT_SIZE = protocol.MIN_EVENT_SIZE
assert TAU_EVENT == 0.30
assert N_ACTIVE == 1000
assert MIN_EVENT_SIZE == 5
GROWTH_MIN_FRAC = 0.10                             # strict > 10 %
EPS = 1e-9                                         # tau comparison tolerance


def jaccard(a: set[int], b: set[int]) -> float:
    u = len(a | b)
    return 0.0 if u == 0 else len(a & b) / u


# --------------------------------------------------------------------------- #
# C4  matching table -- computed once, consumed read-only                      #
# --------------------------------------------------------------------------- #
# Locked 5-field link-order key (C3), applied identically for choosing a primary
# successor (per parent) and a primary predecessor (per child). Larger is better
# for the first three fields, smaller for the last two, so we build a sort key
# that is ascending on a tuple of negated / plain fields.
#
#   1. larger jaccard
#   2. larger intersection size
#   3. larger role-specific community size
#        - choosing a child (successor): child size
#        - choosing a parent (predecessor): parent size
#   4. smaller existing predicted_lineage_id   (resolved in C3, not here)
#   5. smaller canonical community id           (final deterministic fallback)
#
# Field 4 is a lineage id that only exists during C3; in the matching table we
# expose fields 1,2,3,5 and record the full trace so C3 can inject field 4.

def _linkkey_child(row) -> tuple:
    # for primary_successor: role-specific size is the CHILD size
    return (-row["jaccard"], -row["intersection_size"], -row["child_size"],
            str(row["child_community"]))


def _linkkey_parent(row) -> tuple:
    # for primary_predecessor: role-specific size is the PARENT size
    return (-row["jaccard"], -row["intersection_size"], -row["parent_size"],
            str(row["parent_community"]))


def compute_matches(communities_by_week: list[dict[str, set[int]]]) -> pd.DataFrame:
    """Build the full transition matching matrix for every t -> t+1 (C4).

    One row per (parent_community, child_community) pair per transition. Adds
    valid_match, primary flags in both directions, mutual_primary, bipartite
    component id/type, and a tie_break_trace. Persisted once; never recomputed.
    """
    rows: list[dict] = []
    for week in range(len(communities_by_week) - 1):
        pcomm = communities_by_week[week]
        ccomm = communities_by_week[week + 1]
        # all pairs
        pair_rows: list[dict] = []
        for parent, pnodes in pcomm.items():
            for child, cnodes in ccomm.items():
                inter = len(pnodes & cnodes)
                jac = jaccard(pnodes, cnodes)
                pair_rows.append({
                    "week_from": week, "week_to": week + 1,
                    "parent_community": str(parent), "child_community": str(child),
                    "parent_size": len(pnodes), "child_size": len(cnodes),
                    "intersection_size": inter, "union_size": len(pnodes | cnodes),
                    "jaccard": jac,
                    "valid_match": bool(jac + EPS >= TAU_EVENT),
                })
        df = pd.DataFrame(pair_rows)
        if df.empty:
            continue
        valid = df[df["valid_match"]].copy()

        # primary_successor per parent (choose best child by child-key)
        prim_succ: dict[str, str] = {}
        for parent, g in valid.groupby("parent_community"):
            best = min(g.to_dict("records"), key=_linkkey_child)
            prim_succ[str(parent)] = str(best["child_community"])
        # primary_predecessor per child (choose best parent by parent-key)
        prim_pred: dict[str, str] = {}
        for child, g in valid.groupby("child_community"):
            best = min(g.to_dict("records"), key=_linkkey_parent)
            prim_pred[str(child)] = str(best["parent_community"])

        # annotate
        def is_ps(r):
            return r["valid_match"] and prim_succ.get(r["parent_community"]) == r["child_community"]

        def is_pp(r):
            return r["valid_match"] and prim_pred.get(r["child_community"]) == r["parent_community"]

        df["is_primary_successor_for_parent"] = df.apply(is_ps, axis=1)
        df["is_primary_predecessor_for_child"] = df.apply(is_pp, axis=1)
        df["mutually_primary"] = (
            df["is_primary_successor_for_parent"] & df["is_primary_predecessor_for_child"]
        )

        # bipartite components over VALID links
        comp_id, comp_type = _components(valid, pcomm, ccomm)
        df["component_id"] = [
            comp_id.get((r["parent_community"], r["child_community"]), -1)
            if r["valid_match"] else -1
            for r in df.to_dict("records")
        ]
        df["component_type"] = [
            comp_type.get(cid, "none") for cid in df["component_id"]
        ]
        df["tie_break_trace"] = df.apply(
            lambda r: f"J={r['jaccard']:.4f};I={r['intersection_size']};"
                      f"pc={r['parent_size']};cc={r['child_size']};"
                      f"ps={r['is_primary_successor_for_parent']};"
                      f"pp={r['is_primary_predecessor_for_child']}",
            axis=1,
        )
        rows.extend(df.to_dict("records"))
    return pd.DataFrame(rows)


def _components(valid: pd.DataFrame, pcomm, ccomm):
    """Connected components of the bipartite valid-link graph for one transition."""
    # union-find over labelled nodes "P:<parent>" / "C:<child>"
    parent_map: dict[str, str] = {}

    def find(x):
        parent_map.setdefault(x, x)
        while parent_map[x] != x:
            parent_map[x] = parent_map[parent_map[x]]
            x = parent_map[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent_map[rb] = ra

    for r in valid.to_dict("records"):
        union(f"P:{r['parent_community']}", f"C:{r['child_community']}")

    # group edges by root
    edge_comp: dict[tuple, int] = {}
    root_to_id: dict[str, int] = {}
    next_id = 0
    members: dict[int, dict[str, set]] = {}
    for r in valid.to_dict("records"):
        root = find(f"P:{r['parent_community']}")
        if root not in root_to_id:
            root_to_id[root] = next_id
            members[next_id] = {"parents": set(), "children": set()}
            next_id += 1
        cid = root_to_id[root]
        edge_comp[(r["parent_community"], r["child_community"])] = cid
        members[cid]["parents"].add(r["parent_community"])
        members[cid]["children"].add(r["child_community"])

    comp_type: dict[int, str] = {}
    for cid, m in members.items():
        np_, nc_ = len(m["parents"]), len(m["children"])
        if np_ >= 2 and nc_ >= 2:
            comp_type[cid] = "complex_many_to_many"
        elif np_ == 1 and nc_ >= 2:
            comp_type[cid] = "split_only"
        elif np_ >= 2 and nc_ == 1:
            comp_type[cid] = "merge_only"
        else:
            comp_type[cid] = "one_to_one"
    return edge_comp, comp_type


# --------------------------------------------------------------------------- #
# C3  predicted lineage assignment -- consumes the matching table read-only    #
# --------------------------------------------------------------------------- #
def assign_lineages(communities_by_week, matches: pd.DataFrame) -> pd.DataFrame:
    """Assign predicted lineage ids by chaining mutually-primary links (C3).

    Rules (C3 assignment rules 1-6):
      1. no valid predecessor            -> NEW (assignment_rule='new')
      2. one-to-one mutually primary     -> inherit ('inherited_continuation')
      3. split component, mutual link    -> inherit ('inherited_split_primary');
         other valid children            -> NEW ('new_split_secondary')
      4. merge component, mutual link     -> inherit ('inherited_merge_primary');
         other parents terminate         -> ('merge_terminated_secondary') [C5]
      5. complex many-to-many            -> mutual-primary link inherits; each
         child at most one predecessor, each lineage continues through at most
         one child; unmatched children NEW ('new_complex_unmatched').
      6. exact tie with no mutual link   -> canonical-id fallback selects one.

    A lineage START here is not a birth and a lineage TERMINATION is not a death;
    those are decided in C5.
    """
    rows: list[dict] = []
    lineage_by_key: dict[tuple[int, str], str] = {}
    counter = {"n": 0}

    def new_lineage() -> str:
        counter["n"] += 1
        return f"L{counter['n']:03d}"

    # week 0: every community starts a lineage
    for comm in sorted(communities_by_week[0], key=str):
        lin = new_lineage()
        lineage_by_key[(0, str(comm))] = lin
        rows.append(_lin_row(0, str(comm), lin, "new", "", "", -1, False))

    for week in range(1, len(communities_by_week)):
        pw = week - 1
        trans = matches[(matches["week_from"] == pw) & (matches["valid_match"])]
        # process per component so many-to-many is resolved simultaneously
        comp_ids = sorted(set(trans["component_id"])) if not trans.empty else []
        assigned_children: set[str] = set()

        for cid in comp_ids:
            comp = trans[trans["component_id"] == cid]
            ctype = comp["component_type"].iloc[0]
            complex_flag = ctype == "complex_many_to_many"
            # mutual-primary links inherit; field-4 (smaller existing lineage id)
            # is injected here via the predecessor lineage already assigned.
            mp = comp[comp["mutually_primary"]].copy()
            if not mp.empty:
                # order mutual links by full 5-field key incl. existing lineage id
                mp["_pred_lin"] = [lineage_by_key[(pw, r)] for r in mp["parent_community"]]
                mp["_key"] = mp.apply(
                    lambda r: (-r["jaccard"], -r["intersection_size"],
                               -r["child_size"], r["_pred_lin"],
                               str(r["child_community"])), axis=1)
                mp = mp.sort_values("_key")
                lineage_continued: set[str] = set()
                for r in mp.to_dict("records"):
                    child = str(r["child_community"])
                    pred_lin = r["_pred_lin"]
                    if child in assigned_children or pred_lin in lineage_continued:
                        continue
                    if ctype == "split_only":
                        rule = "inherited_split_primary"
                    elif ctype == "merge_only":
                        rule = "inherited_merge_primary"
                    elif ctype == "complex_many_to_many":
                        rule = "inherited_complex_primary"
                    else:
                        rule = "inherited_continuation"
                    lineage_by_key[(week, child)] = pred_lin
                    assigned_children.add(child)
                    lineage_continued.add(pred_lin)
                    rows.append(_lin_row(week, child, pred_lin, rule,
                                         str(r["parent_community"]), pred_lin,
                                         cid, complex_flag))
            # remaining valid children in this component get NEW ids
            for child in sorted(set(comp["child_community"]), key=str):
                child = str(child)
                if child in assigned_children:
                    continue
                lin = new_lineage()
                lineage_by_key[(week, child)] = lin
                assigned_children.add(child)
                if ctype == "split_only":
                    rule = "new_split_secondary"
                elif ctype == "complex_many_to_many":
                    rule = "new_complex_unmatched"
                else:
                    rule = "new_split_secondary"
                # predecessor exists (valid link) so this is NOT a birth
                rows.append(_lin_row(week, child, lin, rule, "", "", cid, complex_flag))

        # children with no valid predecessor at all -> NEW, rule 'new'
        for child in sorted(communities_by_week[week], key=str):
            child = str(child)
            if child in assigned_children:
                continue
            lin = new_lineage()
            lineage_by_key[(week, child)] = lin
            rows.append(_lin_row(week, child, lin, "new", "", "", -1, False))

    return pd.DataFrame(rows)


def _lin_row(week, community, lineage, rule, pred_comm, pred_lin, cid, cflag) -> dict:
    return {
        "week": week, "community_id": community,
        "predicted_lineage_id": lineage, "assignment_rule": rule,
        "predecessor_community_id": pred_comm,
        "predecessor_lineage_id": pred_lin,
        "component_id": cid, "complex_many_to_many": cflag,
        "tau_event_used": TAU_EVENT,
    }


# --------------------------------------------------------------------------- #
# C5  event candidates: birth / death / split / merge                          #
# --------------------------------------------------------------------------- #
def detect_structural_candidates(communities_by_week, matches, lineages) -> pd.DataFrame:
    """Birth, death, split, merge from valid links + size gate (C5).

    A lineage START is a birth only if the child has NO valid predecessor and
    child size >= MIN_EVENT_SIZE. A lineage TERMINATION is a death only if the
    parent has NO valid successor; a parent terminating through a valid merge
    link is not a death (rule handled by excluding merged parents).
    """
    lin = {(int(r.week), str(r.community_id)): str(r.predicted_lineage_id)
           for r in lineages.itertuples(index=False)}
    out: list[dict] = []
    T = len(communities_by_week)

    for week in range(T - 1):
        trans = matches[(matches["week_from"] == week) & (matches["valid_match"])]
        pcomm, ccomm = communities_by_week[week], communities_by_week[week + 1]

        # SPLIT: one parent, >=2 substantial valid children
        for parent, g in trans.groupby("parent_community"):
            parent = str(parent)
            kids = [str(c) for c in g["child_community"]
                    if len(ccomm[str(c)]) >= MIN_EVENT_SIZE]
            if len(kids) >= 2 and len(pcomm[parent]) >= MIN_EVENT_SIZE:
                involved = set(pcomm[parent])
                for c in kids:
                    involved |= ccomm[c]
                out.append(_cand("split", week, parent, "|".join(sorted(kids)),
                                 lin[(week, parent)], "", lin[(week, parent)], involved))

        # MERGE: one child, >=2 substantial valid parents
        for child, g in trans.groupby("child_community"):
            child = str(child)
            pars = [str(p) for p in g["parent_community"]
                    if len(pcomm[str(p)]) >= MIN_EVENT_SIZE]
            if len(pars) >= 2 and len(ccomm[child]) >= MIN_EVENT_SIZE:
                involved = set(ccomm[child])
                for p in pars:
                    involved |= pcomm[p]
                out.append(_cand("merge", week, "|".join(sorted(pars)), child,
                                 "", lin[(week + 1, child)], lin[(week + 1, child)], involved))

    # BIRTH: child with no valid predecessor and size gate (weeks 1..T-1)
    for week in range(1, T):
        trans = matches[(matches["week_to"] == week) & (matches["valid_match"])]
        have_pred = set(str(c) for c in trans["child_community"]) if not trans.empty else set()
        for child, cnodes in communities_by_week[week].items():
            child = str(child)
            if child not in have_pred and len(cnodes) >= MIN_EVENT_SIZE:
                out.append(_cand("birth", week - 1, "", child, "",
                                 lin[(week, child)], lin[(week, child)], set(cnodes)))

    # DEATH: parent with no valid successor and size gate (weeks 0..T-2)
    for week in range(T - 1):
        trans = matches[(matches["week_from"] == week) & (matches["valid_match"])]
        have_succ = set(str(p) for p in trans["parent_community"]) if not trans.empty else set()
        # a parent that participates in a merge terminates through a valid link:
        # by construction it HAS a valid successor, so it is excluded here already.
        for parent, pnodes in communities_by_week[week].items():
            parent = str(parent)
            if parent not in have_succ and len(pnodes) >= MIN_EVENT_SIZE:
                out.append(_cand("death", week, parent, "", lin[(week, parent)],
                                 "", lin[(week, parent)], set(pnodes)))

    return pd.DataFrame(out)


def _cand(etype, week, parents, children, plin, clin, focal, involved) -> dict:
    return {
        "event_type": etype, "transition_week": int(week),
        "parent_communities": parents, "child_communities": children,
        "parent_lineage_id": plin, "child_lineage_id": clin,
        "focal_lineage_id": focal, "involved_nodes": frozenset(involved),
        "tau_event_used": TAU_EVENT,
    }


# --------------------------------------------------------------------------- #
# C5  monotonic growth / contraction episodes                                  #
# --------------------------------------------------------------------------- #
def _lineage_size_series(communities_by_week, lineages):
    """size of each predicted lineage per week, and the set of weeks in which a
    split/merge touches that lineage (used to forbid episodes across them)."""
    size: dict[tuple[str, int], int] = {}
    comm_of: dict[tuple[str, int], str] = {}
    for r in lineages.itertuples(index=False):
        wk, comm, linid = int(r.week), str(r.community_id), str(r.predicted_lineage_id)
        size[(linid, wk)] = len(communities_by_week[wk][comm])
        comm_of[(linid, wk)] = comm
    lineage_ids = sorted(set(l for (l, _) in size))
    return size, comm_of, lineage_ids


def detect_growth_contraction(communities_by_week, matches, lineages) -> pd.DataFrame:
    """Monotonic growth and contraction episodes on single lineages (C5).

    growth: start at first strictly positive delta; continue while delta >= 0
    (zero allowed); end before first negative delta or a split/merge on the
    lineage or end of observation; require >= 2 transitions; qualify only when
    (end-start)/start > 10 % strictly. contraction is the mirror.
    """
    size, comm_of, lineage_ids = _lineage_size_series(communities_by_week, lineages)
    T = len(communities_by_week)

    # weeks at which a lineage is involved in a split or merge (breaks episodes)
    struct = detect_structural_candidates(communities_by_week, matches, lineages)
    break_at: dict[str, set[int]] = {}
    if not struct.empty and "event_type" in struct.columns:
      for r in struct.itertuples(index=False):
        if r.event_type in ("split", "merge"):
            break_at.setdefault(str(r.focal_lineage_id), set()).add(int(r.transition_week))

    out: list[dict] = []
    for linid in lineage_ids:
        weeks = sorted(w for (l, w) in size if l == linid)
        # contiguous presence runs
        runs = []
        run = [weeks[0]]
        for w in weeks[1:]:
            if w == run[-1] + 1:
                run.append(w)
            else:
                runs.append(run); run = [w]
        runs.append(run)

        for run in runs:
            deltas = []  # (transition_week, delta)
            for i in range(len(run) - 1):
                w = run[i]
                if w in break_at.get(linid, set()):
                    deltas.append((w, None))  # break marker
                else:
                    deltas.append((w, size[(linid, run[i + 1])] - size[(linid, run[i])]))
            out.extend(_scan_monotone(linid, run, deltas, size, "growth"))
            out.extend(_scan_monotone(linid, run, deltas, size, "contraction"))
    return pd.DataFrame(out)


def _scan_monotone(linid, run, deltas, size, kind) -> list[dict]:
    pos = kind == "growth"
    episodes = []
    i = 0
    n = len(deltas)
    while i < n:
        w, d = deltas[i]
        start_ok = (d is not None) and ((d > 0) if pos else (d < 0))
        if not start_ok:
            i += 1
            continue
        # begin episode
        start_idx = i
        j = i
        while j < n:
            wj, dj = deltas[j]
            if dj is None:
                break                      # split/merge break
            if pos and dj < 0:
                break
            if (not pos) and dj > 0:
                break
            j += 1
        # episode spans transitions start_idx .. j-1
        end_idx = j
        n_trans = end_idx - start_idx
        if n_trans >= 2:
            w_start = run[start_idx]
            w_end = run[end_idx]           # community week index
            s0 = size[(linid, w_start)]
            s1 = size[(linid, w_end)]
            if pos:
                frac = (s1 - s0) / s0 if s0 else 0.0
                ok = frac > GROWTH_MIN_FRAC + 0.0
            else:
                frac = (s0 - s1) / s0 if s0 else 0.0
                ok = frac > GROWTH_MIN_FRAC + 0.0
            if ok:
                episodes.append({
                    "event_type": kind,
                    "transition_week": int(run[start_idx]),
                    "end_transition_week": int(run[end_idx - 1]),
                    "parent_communities": "", "child_communities": "",
                    "parent_lineage_id": linid, "child_lineage_id": linid,
                    "focal_lineage_id": linid,
                    "size_start": s0, "size_end": s1, "frac": frac,
                    "involved_nodes": frozenset(),
                    "tau_event_used": TAU_EVENT,
                })
        i = max(end_idx, i + 1)
    return episodes


# --------------------------------------------------------------------------- #
# C5  asymmetric divergence pairing                                            #
# --------------------------------------------------------------------------- #
def detect_divergence(communities_by_week, matches, lineages, growth_contr) -> pd.DataFrame:
    """Asymmetric divergence: sibling child lineages of the SAME detected split,
    one qualifying growth and one qualifying contraction, overlapping >=1
    transition, with no intervening split/merge between them (C5)."""
    struct = detect_structural_candidates(communities_by_week, matches, lineages)
    if struct.empty or "event_type" not in struct.columns or growth_contr.empty:
        return pd.DataFrame([])
    splits = struct[struct["event_type"] == "split"]
    if splits.empty:
        return pd.DataFrame([])

    lin = {(int(r.week), str(r.community_id)): str(r.predicted_lineage_id)
           for r in lineages.itertuples(index=False)}

    growth = growth_contr[growth_contr["event_type"] == "growth"]
    contr = growth_contr[growth_contr["event_type"] == "contraction"]

    out: list[dict] = []
    for s in splits.itertuples(index=False):
        wk = int(s.transition_week)
        parent_lin = str(s.focal_lineage_id)
        child_comms = str(s.child_communities).split("|")
        sib_lineages = set()
        for c in child_comms:
            sib_lineages.add(lin[(wk + 1, c)])
        # sibling lineages also include the inherited primary (parent lineage
        # continues into one child)
        sib_lineages.add(parent_lin)

        g_branches = growth[growth["focal_lineage_id"].isin(sib_lineages)]
        c_branches = contr[contr["focal_lineage_id"].isin(sib_lineages)]
        for g in g_branches.itertuples(index=False):
            for c in c_branches.itertuples(index=False):
                if g.focal_lineage_id == c.focal_lineage_id:
                    continue
                # overlap of >=1 transition
                g_iv = set(range(int(g.transition_week), int(g.end_transition_week) + 1))
                c_iv = set(range(int(c.transition_week), int(c.end_transition_week) + 1))
                if not (g_iv & c_iv):
                    continue
                out.append({
                    "event_type": "asymmetric_divergence",
                    "transition_week": min(int(g.transition_week), int(c.transition_week)),
                    "parent_communities": parent_lin,
                    "child_communities": f"{g.focal_lineage_id}|{c.focal_lineage_id}",
                    "parent_lineage_id": parent_lin,
                    "child_lineage_id": "",
                    "focal_lineage_id": parent_lin,
                    "growing_lineage": str(g.focal_lineage_id),
                    "contracting_lineage": str(c.focal_lineage_id),
                    "involved_nodes": frozenset(),
                    "tau_event_used": TAU_EVENT,
                })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# C6  episode consolidation (lineage-based canonical direction)                #
# --------------------------------------------------------------------------- #
def canonical_direction(row) -> str:
    et = row["event_type"]
    # Split/merge canonical direction is the FOCAL LINEAGE only (C6): a lineage
    # that keeps splitting over consecutive weeks produces one episode even though
    # the raw child community ids differ each week. Different focal lineages never
    # consolidate (case7). This is also permutation-invariant because lineage ids
    # are assigned by the deterministic C3 rule, not by raw community labels.
    if et == "split":
        return f"split:{row['focal_lineage_id']}"
    if et == "merge":
        return f"merge:{row['focal_lineage_id']}"
    if et in ("growth", "contraction"):
        return f"{row['focal_lineage_id']}->{row['focal_lineage_id']}"
    if et in ("birth", "death"):
        return f"{row['focal_lineage_id']}"
    if et == "asymmetric_divergence":
        return f"{row['parent_lineage_id']}->{row.get('child_communities','')}"
    return str(row["focal_lineage_id"])


def consolidate_episodes(candidates: pd.DataFrame) -> pd.DataFrame:
    """Consolidate adjacent-week candidates into episodes (C6).

    Preserve the locked grouping rule: candidate START weeks consolidate only
    when consecutive and the event type/canonical lineage direction agree.
    Growth/contraction candidates already represent a multi-transition interval
    and therefore carry ``end_transition_week``; the maximum endpoint among rows
    already assigned to an episode must survive C6 because C7 uses
    ``end_week + 1`` to construct participant and affected node sets.  Candidate
    interval overlap does not create a new consolidation rule.
    """
    if candidates.empty:
        return pd.DataFrame(columns=["event_type", "start_week", "end_week",
                                     "canonical_direction", "focal_lineage_id"])
    df = candidates.copy()
    df["canonical_direction"] = df.apply(canonical_direction, axis=1)
    df = df.sort_values(["event_type", "canonical_direction", "transition_week"]).reset_index(drop=True)

    episodes: list[dict] = []
    for (etype, direction), g in df.groupby(["event_type", "canonical_direction"], sort=False):
        intervals: list[tuple[int, int]] = []
        for row in g.itertuples(index=False):
            start = int(row.transition_week)
            raw_end = getattr(row, "end_transition_week", None)
            end = start if raw_end is None or pd.isna(raw_end) else int(raw_end)
            if end < start:
                raise RuntimeError(
                    f"Invalid candidate interval for {etype}/{direction}: start={start}, end={end}"
                )
            intervals.append((start, end))
        intervals.sort()
        start = previous_start = intervals[0][0]
        end = intervals[0][1]
        for next_start, next_end in intervals[1:]:
            if next_start == previous_start + 1:
                end = max(end, next_end)
                previous_start = next_start
            else:
                episodes.append(_ep(etype, direction, start, end, g))
                start = previous_start = next_start
                end = next_end
        episodes.append(_ep(etype, direction, start, end, g))
    return pd.DataFrame(episodes)


def _ep(etype, direction, start, end, g) -> dict:
    focal = str(g["focal_lineage_id"].iloc[0])
    return {"event_type": etype, "start_week": int(start), "end_week": int(end),
            "canonical_direction": direction, "focal_lineage_id": focal,
            "episode_span_rule_version": "C6_preserve_candidate_end_v1"}


# --------------------------------------------------------------------------- #
# full evaluator front-to-back (structural + growth + divergence)              #
# --------------------------------------------------------------------------- #
def run_evaluator(communities_by_week):
    matches = compute_matches(communities_by_week)
    lineages = assign_lineages(communities_by_week, matches)
    struct = detect_structural_candidates(communities_by_week, matches, lineages)
    gc = detect_growth_contraction(communities_by_week, matches, lineages)
    div = detect_divergence(communities_by_week, matches, lineages, gc)
    frames = [f for f in (struct, gc, div) if not f.empty]
    candidates = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    episodes = consolidate_episodes(candidates)
    return {"matches": matches, "lineages": lineages,
            "candidates": candidates, "episodes": episodes}


# --------------------------------------------------------------------------- #
# Toy cases 1-16 (Work Instruction B7). Expected values are DERIVED from the    #
# C3-C7 rules; each nonobvious expectation carries a derivation comment.        #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ToyCase:
    case_id: str
    description: str
    weeks: list           # list[dict[str, set[int]]]
    expected_episode_counts: dict     # event_type -> count
    expected_lineage_rules: tuple = ()      # rules that must appear in lineages
    forbidden_lineage_rules: tuple = ()     # rules that must NOT appear
    permutation_checked: bool = False


def N(a, b):
    return set(range(a, b))


def build_cases() -> list[ToyCase]:
    cases: list[ToyCase] = []

    # ---- case1: 2-week split on same parent lineage -> ONE split episode ----
    p = N(0, 100); c1 = N(0, 70); c2 = N(70, 100); c1a = N(0, 40); c1b = N(40, 70)
    cases.append(ToyCase(
        "case1_consolidate_2week_split",
        "Two-week split on same parent lineage consolidates into one split episode.",
        [{"P": p}, {"C1": c1, "C2": c2}, {"C1a": c1a, "C1b": c1b, "C2": c2}],
        {"split": 1}))

    # ---- case2: two splits, different parent lineage -> TWO split episodes ----
    q = N(200, 300); q1 = N(200, 250); q2 = N(250, 300)
    cases.append(ToyCase(
        "case2_do_not_consolidate_different_lineage",
        "Splits from different parent lineages stay separate.",
        [{"P": p, "Q": q}, {"C1": c1, "C2": c2, "Q": q}, {"C1": c1, "C2": c2, "Q1": q1, "Q2": q2}],
        {"split": 2}))

    # ---- case3: 3-week chained split, same lineage -> ONE split episode ----
    r = N(400, 500); r1 = N(400, 470); r2 = N(470, 500)
    r1a = N(400, 440); r1b = N(440, 470); r1aa = N(400, 425); r1ab = N(425, 440)
    cases.append(ToyCase(
        "case3_consolidate_3week_split",
        "Three-week chained split consolidates into one episode.",
        [{"R": r}, {"R1": r1, "R2": r2}, {"R1a": r1a, "R1b": r1b, "R2": r2},
         {"R1aa": r1aa, "R1ab": r1ab, "R1b": r1b, "R2": r2}],
        {"split": 1}))

    # ---- case4: split then unrelated birth -> ONE split + ONE birth ----
    # derivation: birth B at week2 has no valid predecessor, size 60>=5 -> birth.
    birth = N(700, 760)
    cases.append(ToyCase(
        "case4_split_then_unrelated_birth",
        "A split followed by an unrelated birth stays one split; birth is separate.",
        [{"P": p}, {"C1": c1, "C2": c2}, {"C1": c1, "C2": c2, "B": birth}],
        {"split": 1, "birth": 1}))

    # ---- case5: exact tau passes. J=30/100=0.30 -> split valid ----
    ep_ = N(800, 900); ec = N(800, 830); eo = N(830, 900)
    cases.append(ToyCase(
        "case5_exact_tau_passes",
        "Child at J exactly 0.30 is a valid split branch.",
        [{"P": ep_}, {"A": ec, "B": eo}],
        {"split": 1}))

    # ---- case6: below tau fails. J=29/100=0.29 -> no split ----
    bp = N(1000, 1100); bc = N(1000, 1029); bo = N(1029, 1100)
    cases.append(ToyCase(
        "case6_below_tau_fails",
        "A child at J=0.29 blocks split; the orphaned below-tau child is a birth.",
        [{"P": bp}, {"A": bc, "B": bo}],
        # derivation: A (size 29) has no valid predecessor because its only link
        # P->A has J=0.29 < tau, so C5 birth applies (size 29 >= MIN_EVENT_SIZE).
        # B (size 71) continues from P. No split (only one substantial child link).
        {"split": 0, "birth": 1}))

    # ---- case7: high overlap, different lineage -> must NOT consolidate ----
    # Two independent single-parent splits in different lineages, adjacent weeks.
    s0 = N(1200, 1300); s1 = N(1200, 1240); s2 = N(1240, 1300)
    t0 = N(1400, 1500); t1 = N(1400, 1440); t2 = N(1440, 1500)
    cases.append(ToyCase(
        "case7_high_overlap_different_lineage_blocks",
        "Adjacent splits on different focal lineages do not consolidate.",
        [{"S": s0, "T": t0},
         {"S1": s1, "S2": s2, "T": t0},
         {"S1": s1, "S2": s2, "T1": t1, "T2": t2}],
        {"split": 2}))

    # ---- case8: two-parent merge inherits primary; ONE merge episode ----
    # derivation: M1 size 70 > M2 size 30, so by parent-size (field 3) M1 is the
    # primary predecessor of M; M inherits M1's lineage; rule inherited_merge_primary.
    m1 = N(1600, 1670); m2 = N(1670, 1700); mm = N(1600, 1700)
    cases.append(ToyCase(
        "case8_merge_inherited_primary",
        "Two-parent merge inherits the mutually-primary parent lineage.",
        [{"M1": m1, "M2": m2}, {"M": mm}],
        {"merge": 1},
        expected_lineage_rules=("inherited_merge_primary",),
        permutation_checked=True))

    # ---- case9: merge parent below MIN_EVENT_SIZE gate -> no merge ----
    sp = N(2100, 2104); lp = N(2104, 2113); spc = N(2100, 2113)
    cases.append(ToyCase(
        "case9_merge_small_parent_size_gate",
        "A merge parent below MIN_EVENT_SIZE yields no merge evidence.",
        [{"SMALL": sp, "LARGE": lp}, {"M": spc}],
        {"merge": 0}))

    # ---- case10: split child below MIN_EVENT_SIZE gate -> no split ----
    spar = N(2200, 2213); ssc = N(2200, 2204); slc = N(2204, 2213)
    cases.append(ToyCase(
        "case10_split_small_child_size_gate",
        "A split child below MIN_EVENT_SIZE yields no split evidence.",
        [{"P": spar}, {"SMALL": ssc, "LARGE": slc}],
        {"split": 0}))

    # ---- case11: split secondary child gets NEW lineage, is NOT a birth ----
    # derivation: parent X -> X1 (primary, larger) + X2 (secondary). X2 has a
    # valid predecessor (X) so rule=new_split_secondary, and NO birth is emitted
    # for X2 because birth requires NO valid predecessor.
    x = N(3000, 3100); x1 = N(3000, 3060); x2 = N(3060, 3100)
    cases.append(ToyCase(
        "case11_split_secondary_child_not_birth",
        "Secondary split child gets a new lineage id but is not a birth.",
        [{"X": x}, {"X1": x1, "X2": x2}],
        {"split": 1, "birth": 0},
        expected_lineage_rules=("inherited_split_primary", "new_split_secondary")))

    # ---- case12: merged parent terminates, is NOT a death ----
    # derivation: Y1,Y2 -> Y merge. Y2 (secondary parent) terminates via a VALID
    # merge link, so it is NOT a death. Expected: merge 1, death 0.
    y1 = N(3200, 3270); y2 = N(3270, 3300); ym = N(3200, 3300)
    cases.append(ToyCase(
        "case12_merge_terminated_parent_not_death",
        "A merge-terminated parent is not separately a death.",
        [{"Y1": y1, "Y2": y2}, {"Y": ym}],
        {"merge": 1, "death": 0}))

    # ---- case13: mutual-primary conflict forcing the canonical fallback ----
    # Fully symmetric 2x2: A,B -> X,Y with ALL four links valid and fields 1-3
    # (jaccard=0.333, intersection=25, parent size=50, child size=50) tied. With
    # every substantive field tied, primary-successor and primary-predecessor
    # selection must fall through to field 5 (smaller canonical community id).
    # The gate's real assertion is permutation invariance: relabelling communities
    # or reordering rows must not change the canonical output. Event counts follow
    # the complex-component rule (both split and merge evidence), so this case is
    # checked by the complex presence gate AND permutation invariance.
    b1, b2, b3, b4 = N(4000, 4025), N(4025, 4050), N(4050, 4075), N(4075, 4100)
    A = b1 | b2; B = b3 | b4; X = b1 | b3; Y = b2 | b4
    cases.append(ToyCase(
        "case13_mutual_primary_conflict",
        "Fully symmetric A/B->X/Y forces the canonical-id fallback; output is "
        "permutation-invariant.",
        [{"A": A, "B": B}, {"X": X, "Y": Y}],
        {},  # complex component -> counts checked by presence gate below
        permutation_checked=True))

    # ---- case14: complex many-to-many keeps split AND merge evidence ----
    # Two parents P1,P2 and two children D1,D2 all mutually connected above tau,
    # forming one complex component. Expected: complex_many_to_many flag TRUE and
    # both split and merge evidence retained. Nodes chosen so every cross J>=tau.
    # four disjoint blocks of 30 nodes; each parent and child takes two blocks so
    # every cross Jaccard = 30/90 = 0.333 >= tau -> one complex 2x2 component.
    w14, x14, y14, z14 = N(5000, 5030), N(5030, 5060), N(5060, 5090), N(5090, 5120)
    P1 = w14 | x14; P2 = x14 | y14; D1 = x14 | z14; D2 = w14 | y14
    # C6/C5: in a symmetric 2x2 complex component each parent has two valid
    # children (split evidence) and each child two valid parents (merge evidence);
    # the rule requires BOTH event types be preserved and complex_many_to_many set.
    # The exact per-type count is component-shape dependent, so the gate checks
    # presence (>=1 of each) via the dedicated complex-component check below rather
    # than a fixed 1+1 count.
    cases.append(ToyCase(
        "case14_complex_many_to_many_component",
        "A 2x2 connected component retains both split and merge evidence and flags complex.",
        [{"P1": P1, "P2": P2}, {"D1": D1, "D2": D2}],
        {},  # counts checked by the case14-specific presence rule
        permutation_checked=True))

    # ---- case15: growth with internal zero-change transition -> ONE growth ----
    # sizes 100 -> 108 -> 108 -> 120 on one lineage.
    # t0->t1 +8 (start), t1->t2 0 (zero allowed, continue), t2->t3 +12 (continue).
    # 3 transitions >=2, total (120-100)/100 = 0.20 > 0.10 -> one growth episode.
    g0 = N(6000, 6100); g1 = N(6000, 6108); g2 = N(6000, 6108); g3 = N(6000, 6120)
    cases.append(ToyCase(
        "case15_growth_zero_week",
        "Monotonic non-decreasing series with an internal zero-change forms one growth episode.",
        [{"G": g0}, {"G": g1}, {"G": g2}, {"G": g3}],
        {"growth": 1}))

    # ---- case16: asymmetric divergence pair ----
    # week0 parent S; week1 split into disjoint S1,S2; then S1 grows and S2
    # contracts over two further transitions, overlapping, no intervening s/m.
    # S1 sizes 50->70->100 (growth +100% over 2 transitions).
    # S2 sizes 50->35->20 (contraction -60% over 2 transitions). Branches disjoint
    # so no spurious split/merge is created between them.
    S1_0 = N(7000, 7050); S2_0 = N(7100, 7150)
    S1_1 = N(7000, 7070); S2_1 = N(7100, 7135)
    S1_2 = N(7000, 7100); S2_2 = N(7100, 7120)
    S = S1_0 | S2_0
    cases.append(ToyCase(
        "case16_asymmetric_divergence_pair",
        "Sibling split branches, one growth one contraction, overlapping, form a divergence.",
        [{"S": S},
         {"S1": S1_0, "S2": S2_0},
         {"S1": S1_1, "S2": S2_1},
         {"S1": S1_2, "S2": S2_2}],
        # derivation (WI C7, 7 independent categories): the originating split, the
        # S1 growth, the S2 contraction and the paired divergence are all scored
        # events. Maximum-weight one-to-one matching within each type prevents
        # double-counting; growth/contraction are NOT suppressed by the pairing.
        {"split": 1, "growth": 1, "contraction": 1, "asymmetric_divergence": 1}))

    return cases


# --------------------------------------------------------------------------- #
# permutation harness for cases 8/13/14                                        #
# --------------------------------------------------------------------------- #
def canonical_signature(res) -> str:
    """A canonical, order-independent signature of evaluator output for
    permutation-invariance testing: episodes sorted by (type, direction, weeks)
    plus lineage rule multiset."""
    ep = res["episodes"]
    if ep.empty:
        ep_sig = "EP:none"
    else:
        rows = sorted(
            f"{r.event_type}|{r.canonical_direction}|{r.start_week}-{r.end_week}"
            for r in ep.itertuples(index=False))
        ep_sig = "EP:" + ";".join(rows)
    rules = sorted(res["lineages"]["assignment_rule"].tolist())
    return ep_sig + " || RULES:" + ";".join(rules)


def relabel_weeks(weeks, perm_offset):
    """Return a copy with community keys renamed (label permutation) and dict
    insertion order reversed (row-order permutation)."""
    out = []
    for wk in weeks:
        items = list(wk.items())
        items = items[::-1]  # reverse insertion order
        renamed = {f"{k}__p{perm_offset}": v for k, v in items}
        out.append(dict(renamed))
    return out


# --------------------------------------------------------------------------- #
# runner / checker                                                             #
# --------------------------------------------------------------------------- #
def check_case(case: ToyCase) -> dict:
    res = run_evaluator(case.weeks)
    ep = res["episodes"]
    got = {} if ep.empty else {k: int(v) for k, v in ep["event_type"].value_counts().items()}
    reasons = []
    ok = True

    is_complex_case = case.case_id.startswith("case13") or case.case_id.startswith("case14")
    if is_complex_case:
        # presence gate (supervisor-approved): both event types + complex flag.
        # exact per-type counts are component-shape dependent and recorded, not gated.
        if not bool(res["lineages"]["complex_many_to_many"].any()):
            ok = False; reasons.append("complex_many_to_many flag not set")
        if got.get("split", 0) < 1:
            ok = False; reasons.append("no split evidence in complex component")
        if got.get("merge", 0) < 1:
            ok = False; reasons.append("no merge evidence in complex component")
    else:
        # EXACT event-count gate: every event type present in either expected or
        # observed must match exactly. Unexpected extra events cause FAIL. This is
        # the core discipline of a gate: the evaluator must emit exactly the
        # episodes the C-rules predict, no more and no fewer.
        all_types = set(case.expected_episode_counts) | set(got)
        for et in sorted(all_types):
            want = int(case.expected_episode_counts.get(et, 0))
            have = int(got.get(et, 0))
            if have != want:
                ok = False
                reasons.append(f"{et}: expected {want}, got {have}")

    # required / forbidden lineage rules
    rules = set(res["lineages"]["assignment_rule"])
    for req in case.expected_lineage_rules:
        if req not in rules:
            ok = False; reasons.append(f"missing lineage rule '{req}' (have {sorted(rules)})")
    for forb in case.forbidden_lineage_rules:
        if forb in rules:
            ok = False; reasons.append(f"forbidden lineage rule '{forb}' present")

    # permutation invariance for flagged cases
    perm_ok = True
    if case.permutation_checked:
        base_sig = canonical_signature(res)
        for off in (1, 2):
            pres = run_evaluator(relabel_weeks(case.weeks, off))
            if canonical_signature(pres) != base_sig:
                perm_ok = False; ok = False
                reasons.append(f"permutation p{off} changed output")

    return {"case_id": case.case_id, "status": "PASS" if ok else "FAIL",
            "permutation_checked": case.permutation_checked,
            "permutation_ok": perm_ok if case.permutation_checked else None,
            "expected": case.expected_episode_counts, "got": got,
            "complex_flag": bool(res["lineages"]["complex_many_to_many"].any()),
            "reasons": "; ".join(reasons)}


def write_workbook(results, path):
    df = pd.DataFrame(results)
    n = len(df)
    npass = int((df["status"] == "PASS").sum())
    perm_cases = df[df["permutation_checked"]]["case_id"].tolist()
    summary = pd.DataFrame([
        ("check", "pilot5_lineage_episode_unit_v9_gate"),
        ("status", "PASS" if npass == n else "FAIL"),
        ("n_toy_cases", n),
        ("n_pass", npass),
        ("n_failures", n - npass),
        ("tau_event", TAU_EVENT),
        ("min_event_size", MIN_EVENT_SIZE),
        ("n_active", N_ACTIVE),
        ("permutation_invariance_cases", ", ".join(perm_cases)),
        ("evaluator_rule_version", "v9_C3_C6_episode_gate_durationfix1"),
        ("scope", "C3 lineage, C4 matching, C5 candidates, C6 consolidation"),
        ("c7_status", "NOT IMPLEMENTED — GT matching / Event-F1 pending"),
        ("event_count_gate", "exact per-type counts (extra events fail); "
                             "complex cases 13/14 use presence + permutation gate"),
        ("note", "C3-C6 lineage/candidate/episode gate. C7 ground-truth matching "
                 "and Event-F1 are not implemented here and must pass separately "
                 "before any calibration metric is interpreted."),
    ], columns=["key", "value"])

    res_tbl = df[["case_id", "status", "permutation_checked", "permutation_ok",
                  "complex_flag", "reasons"]].copy()
    res_tbl["expected_episode_counts"] = df["expected"].astype(str)
    res_tbl["observed_episode_counts"] = df["got"].astype(str)
    # explicit complex-case expectations (case13/case14): presence, not fixed count
    res_tbl["complex_expectation"] = [
        "expected_complex_flag=TRUE; expected_split_presence=TRUE; "
        "expected_merge_presence=TRUE; permutation_invariant=TRUE"
        if cid.startswith(("case13", "case14")) else ""
        for cid in df["case_id"]
    ]
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            summary.to_excel(xl, sheet_name="summary", index=False)
            res_tbl.to_excel(xl, sheet_name="toy_case_results", index=False)
        print(f"workbook written: {path}")
    except Exception as e:
        print(f"(workbook not written: {e})")
    return npass, n


def main(out_path="step06_pilot5_lineage_episode_unit_v9_gate.xlsx"):
    cases = build_cases()
    results = [check_case(c) for c in cases]
    df = pd.DataFrame(results)
    n = len(df)
    npass = int((df["status"] == "PASS").sum())
    print(f"Pilot 5 v9 gate: {npass}/{n} PASS")
    for r in results:
        mark = "OK " if r["status"] == "PASS" else "XX "
        extra = ""
        if r["permutation_checked"]:
            extra = f" [perm {'ok' if r['permutation_ok'] else 'FAIL'}]"
        print(f"  {mark}{r['case_id']}{extra}")
        if r["status"] != "PASS":
            print(f"      -> {r['reasons']}  got={r['got']}")
    write_workbook(results, out_path)
    return df, npass, n


if __name__ == "__main__":
    main()
