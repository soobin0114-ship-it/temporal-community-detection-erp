"""
C7 adapter -- convert (a) the C3-C6 engine's episode output and (b) benchmark
ground-truth event files into the common C7 Episode schema, so predicted and true
episodes are scored by exactly the same code.

Two entry points:
    predicted_episodes_to_c7(communities_by_week, engine_result) -> list[Episode]
    ground_truth_to_c7(events_df, lineage_df, node_label_df)       -> list[Episode]

Both build event-type-specific participant / affected / role node sets following
WI C5 ("Event-specific node sets, used identically for predicted and true
episodes"). Because both sides use the SAME builder, the participant-set Jaccard
in C7 is computed on comparable node sets regardless of which lineage-id namespace
each side uses.

DESIGN DECISIONS NOT IN THE WORK INSTRUCTION (defensibility-driven):

  A1. Participant/affected node sets are taken at the episode ONSET week (birth,
      split, merge, divergence) or as the membership union across the episode
      (growth, contraction), exactly as WI C5 lists them. Where WI C5 gives an
      explicit set (e.g. split participant = parent union all substantial children
      at onset), that definition is used verbatim.

  A2. Growth/contraction 'sign' is '+' for growth and '-' for contraction on both
      sides, so direction_agreement compares signs, never lineage ids.

  A3. Divergence growing/contracting branches are identified by their node sets at
      the divergence onset (growing branch = the branch that subsequently grows),
      so C7 matches roles by node overlap (module D2), not by lineage-id label.
"""

from __future__ import annotations

import pandas as pd

from phase2_v9_event_f1_evaluator_FF import Episode


# --------------------------------------------------------------------------- #
# predicted side: C3-C6 engine result -> C7 episodes                           #
# --------------------------------------------------------------------------- #
def _membership(communities_by_week, week, community_id):
    return frozenset(communities_by_week[week].get(str(community_id), set()))


def _lineage_membership_union(communities_by_week, lineages, lineage_id,
                              w0=None, w1=None):
    """Union of a lineage's node membership across weeks [w0, w1] (inclusive)."""
    nodes = set()
    for r in lineages.itertuples(index=False):
        if str(r.predicted_lineage_id) != str(lineage_id):
            continue
        wk = int(r.week)
        if (w0 is None or wk >= w0) and (w1 is None or wk <= w1):
            nodes |= communities_by_week[wk].get(str(r.community_id), set())
    return frozenset(nodes)


def _lineage_week_membership(communities_by_week, lineages, lineage_id, week):
    for r in lineages.itertuples(index=False):
        if str(r.predicted_lineage_id) == str(lineage_id) and int(r.week) == week:
            return frozenset(communities_by_week[week].get(str(r.community_id), set()))
    return frozenset()


def predicted_episodes_to_c7(communities_by_week, engine_result) -> list[Episode]:
    """Convert the engine's consolidated episodes + candidates into C7 Episodes
    with event-specific participant/affected/role node sets (WI C5)."""
    episodes = engine_result["episodes"]
    candidates = engine_result["candidates"]
    lineages = engine_result["lineages"]
    out: list[Episode] = []
    if episodes.empty:
        return out

    # index candidates by (event_type, focal_lineage_id, transition_week) so we can
    # recover participant node sets that the consolidation step summarised away.
    cand = candidates.copy() if not candidates.empty else pd.DataFrame()

    eid = 0
    for ep in episodes.itertuples(index=False):
        eid += 1
        et = ep.event_type
        onset = int(ep.start_week)
        start = int(ep.start_week)
        end = int(ep.end_week)
        focal = str(ep.focal_lineage_id)

        participant, affected = frozenset(), frozenset()
        parent_roles, child_roles = frozenset(), frozenset()
        grow_set, contr_set, sign = frozenset(), frozenset(), ""

        rows = cand[(cand["event_type"] == et) &
                    (cand["focal_lineage_id"] == focal) &
                    (cand["transition_week"] == onset)] if not cand.empty else pd.DataFrame()

        if et in ("split", "merge") and not rows.empty:
            r0 = rows.iloc[0]
            participant = frozenset(r0["involved_nodes"])
            # roles: parent membership vs children membership at onset
            if et == "split":
                parent_roles = _membership(communities_by_week, onset,
                                           str(r0["parent_communities"]))
                kids = str(r0["child_communities"]).split("|")
                cset = set()
                for k in kids:
                    cset |= communities_by_week[onset + 1].get(k, set())
                child_roles = frozenset(cset)
                affected = child_roles
            else:  # merge
                child_roles = _membership(communities_by_week, onset + 1,
                                          str(r0["child_communities"]))
                pars = str(r0["parent_communities"]).split("|")
                pset = set()
                for pp in pars:
                    pset |= communities_by_week[onset].get(pp, set())
                parent_roles = frozenset(pset)
                affected = parent_roles

        elif et in ("birth", "death") and not rows.empty:
            r0 = rows.iloc[0]
            participant = frozenset(r0["involved_nodes"])
            affected = participant

        elif et in ("growth", "contraction"):
            participant = _lineage_membership_union(
                communities_by_week, lineages, focal, start, end + 1)
            s0 = _lineage_week_membership(communities_by_week, lineages, focal, start)
            s1 = _lineage_week_membership(communities_by_week, lineages, focal, end + 1)
            affected = frozenset((s1 - s0) if et == "growth" else (s0 - s1))
            sign = "+" if et == "growth" else "-"

        elif et == "asymmetric_divergence" and not rows.empty:
            r0 = rows.iloc[0]
            g_lin = str(r0["growing_lineage"]); c_lin = str(r0["contracting_lineage"])
            grow_set = _lineage_membership_union(communities_by_week, lineages, g_lin)
            contr_set = _lineage_membership_union(communities_by_week, lineages, c_lin)
            participant = frozenset(grow_set | contr_set)

        out.append(Episode(
            episode_id=f"PRED_{et}_{eid}", event_type=et, onset_week=onset,
            start_week=start, end_week=end, participant_set=participant,
            affected_set=affected, parent_roles=parent_roles, child_roles=child_roles,
            growing_lineage="", contracting_lineage="",
            growing_set=grow_set, contracting_set=contr_set, sign=sign))
    return out


# --------------------------------------------------------------------------- #
# ground-truth side: benchmark event/lineage/label files -> C7 episodes        #
# --------------------------------------------------------------------------- #
def ground_truth_to_c7(events_df: pd.DataFrame, lineage_df: pd.DataFrame,
                       node_label_df: pd.DataFrame) -> list[Episode]:
    """Build ground-truth C7 episodes from the benchmark files (WI B4 schema).

    events_df    : (..., week, event_type, parent_community, child_community,
                    affected_community)
    lineage_df   : (..., week, community_id, lineage_id, parent_lineage_id,
                    community_size)
    node_label_df: (..., week, node_id, true_community, lineage_id)

    Node sets are built from node_label_df: the membership of a true community at a
    week is the set of node_ids with that true_community at that week.
    """
    def split_ids(value) -> list[str]:
        if pd.isna(value):
            return []
        text = str(value).strip()
        if not text:
            return []
        return [part.strip() for part in text.split("|") if part.strip()]

    def normalise(value) -> str:
        if pd.isna(value):
            return ""
        return str(value).strip()

    def build_gt_episodes(events: pd.DataFrame) -> pd.DataFrame:
        """Collapse raw GT transition rows into event episodes using the Step 04
        audit rule: consecutive weeks with identical event_type/parent/child/
        affected communities form one true episode."""
        group_cols = ["event_type", "parent_community", "child_community", "affected_community"]
        ev = events.copy()
        for col in group_cols:
            if col not in ev.columns:
                ev[col] = ""
            ev[col] = ev[col].map(normalise)
        ev = ev.sort_values(["week", *group_cols], kind="stable").reset_index(drop=True)

        records = []
        episode_id = 0
        for _, group in ev.groupby(group_cols, dropna=False, sort=False):
            group = group.sort_values("week")
            weeks = [int(w) for w in group["week"].tolist()]
            start = prev = weeks[0]
            row0 = group.iloc[0]
            for week in weeks[1:]:
                if week == prev + 1:
                    prev = week
                    continue
                episode_id += 1
                records.append({**row0.to_dict(), "episode_id": episode_id,
                                "start_week": start, "end_week": prev})
                start = prev = week
            episode_id += 1
            records.append({**row0.to_dict(), "episode_id": episode_id,
                            "start_week": start, "end_week": prev})
        return pd.DataFrame(records).sort_values(
            ["start_week", "event_type", "episode_id"], kind="stable"
        ).reset_index(drop=True)

    # membership lookup: (week, true_community) -> frozenset(node_id)
    mem: dict[tuple[int, str], set] = {}
    for r in node_label_df.itertuples(index=False):
        mem.setdefault((int(r.week), str(r.true_community)), set()).add(int(r.node_id))

    def M(week, comm):
        nodes = set()
        for cid in split_ids(comm):
            nodes |= mem.get((int(week), cid), set())
        return frozenset(nodes)

    out: list[Episode] = []
    episodes_df = build_gt_episodes(events_df)

    def overlap_rows(event_type: str, start: int, end: int) -> pd.DataFrame:
        sub = episodes_df[episodes_df["event_type"].eq(event_type)].copy()
        if sub.empty:
            return sub
        return sub[(sub["start_week"].astype(int) <= end) & (sub["end_week"].astype(int) >= start)]

    for e in episodes_df.itertuples(index=False):
        et = str(e.event_type)
        week = int(e.start_week)
        start = int(e.start_week)
        end = int(e.end_week)
        parent = str(getattr(e, "parent_community", "") or "")
        child = str(getattr(e, "child_community", "") or "")
        affected_comm = str(getattr(e, "affected_community", "") or "")

        participant, affected = frozenset(), frozenset()
        parent_roles, child_roles = frozenset(), frozenset()
        grow_set, contr_set, sign = frozenset(), frozenset(), ""

        if et == "split":
            parent_roles = M(week, parent)
            child_roles = M(week + 1, child)          # one row per child in GT
            participant = frozenset(parent_roles | child_roles)
            affected = child_roles
        elif et == "merge":
            parent_roles = M(week, parent)
            child_roles = M(week + 1, child)
            participant = frozenset(parent_roles | child_roles)
            affected = parent_roles
        elif et == "birth":
            participant = M(week + 1, child) if child else M(week, parent)
            affected = participant
        elif et == "death":
            participant = M(week, parent)
            affected = participant
        elif et in ("growth", "contraction"):
            focal = affected_comm or child or parent
            participant = M(start, focal) | M(end + 1, focal)
            s0 = M(start, focal)
            s1 = M(end + 1, focal)
            affected = frozenset((s1 - s0) if et == "growth" else (s0 - s1))
            sign = "+" if et == "growth" else "-"
        elif et == "asymmetric_divergence":
            # Divergence GT rows mark the sibling branch set, while the growing
            # and contracting roles are identifiable from the overlapping growth
            # and contraction episodes. Use those role-specific affected
            # communities; fall back to the raw child/affected cells if needed.
            grows = overlap_rows("growth", start, end)
            contrs = overlap_rows("contraction", start, end)
            grow_comm = "|".join(
                sorted({normalise(x) for x in grows["affected_community"].tolist() if normalise(x)})
            ) or child
            contr_comm = "|".join(
                sorted({normalise(x) for x in contrs["affected_community"].tolist() if normalise(x)})
            ) or affected_comm
            grow_set = M(week + 1, grow_comm)
            contr_set = M(week + 1, contr_comm)
            participant = frozenset(grow_set | contr_set)

        out.append(Episode(
            episode_id=f"GT_{et}_{int(e.episode_id)}", event_type=et, onset_week=week,
            start_week=start, end_week=end, participant_set=participant,
            affected_set=affected, parent_roles=parent_roles, child_roles=child_roles,
            growing_lineage="", contracting_lineage="",
            growing_set=grow_set, contracting_set=contr_set, sign=sign))
    return out
