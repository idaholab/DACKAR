"""Methods that need the plant's structure (equipment list, topology, monitored variables, anomalies):
A13 corroboration and A14 network. Both read the ingested structural records and the equipment links
that A5 found (``ctx.data``), so they run analysis-only; findings hold counts and ids, no text.

- **A13 corroboration:** for each sensor anomaly, the chain anomaly to monitored variable to the
  equipment it monitors, and then the records about that equipment, or its direct topology
  neighbours, dated within a window around the anomaly (log entries, work orders, condition reports).
  A plant-level outage of the same system in the window is counted too. An anomaly with such records
  is "corroborated": the records say something happened to that equipment at that time.
- **A14 network:** the topology as a graph. Hubs (most connections), and for each hub how many records
  name it or its neighbours. Records anchor the structure in what was actually logged.
"""
from __future__ import annotations

import collections
from typing import Any, Dict, List

import pandas as pd

from ..runner import Context, Method


def _tag_of(element_ids: pd.Series) -> pd.Series:
    """
    Tag part of element ids: the text after the last colon.

    Args:
        element_ids: pd.Series, element ids such as ``<source_type>:element:<tag>``

    Returns:
        tags: pd.Series, the tags, as strings
    """
    return element_ids.astype(str).str.split(":").str[-1]


def _topology(ctx: Context) -> Dict[str, set]:
    """
    Undirected neighbours per tag, from every topology_edge record.

    Self-loops (an edge from a tag to itself) are left out.

    Args:
        ctx: Context, the run context

    Returns:
        neighbours: dict, tag to the set of tags it shares an edge with; empty when there are no
            topology_edge records
    """
    nb: Dict[str, set] = collections.defaultdict(set)
    if "topology_edge" in ctx.records:
        for a, b in zip(ctx.records["topology_edge"]["from_id"].astype(str), ctx.records["topology_edge"]["to_id"].astype(str)):
            if a != b:
                nb[a].add(b)
                nb[b].add(a)
    return nb


def _record_dates(ctx: Context) -> Dict[str, pd.Series]:
    """
    Record dates by record id, for each text record type that was ingested.

    Args:
        ctx: Context, the run context

    Returns:
        dates: dict, record type (``operator_log``, ``work_order``, ``condition_report``) to a
            pd.Series of datetimes indexed by canonical record id
    """
    out = {}
    for t in ("operator_log", "work_order", "condition_report"):
        if t in ctx.records:
            d = ctx.records[t]
            out[t] = pd.Series(pd.to_datetime(d["date"]).values, index=d["canonical_id"])
    return out


def _links_by_tag(ctx: Context) -> Dict[str, Dict[str, set]]:
    """
    Records that name each equipment tag, from the links A5 found.

    Reads ``ctx.data["equipment_links"]`` (log entries) and ``ctx.data["document_equipment_links"]``
    (work orders and condition reports); either may be missing.

    Args:
        ctx: Context, the run context

    Returns:
        by_tag: dict, tag to a dict of record type to the set of record ids that name the tag
    """
    by: Dict[str, Dict[str, set]] = collections.defaultdict(lambda: collections.defaultdict(set))
    L = ctx.data.get("equipment_links")
    if L is not None:
        for r, t in zip(L["record"], L["tag"]):
            by[t]["operator_log"].add(r)
    for t_, dl in (ctx.data.get("document_equipment_links") or {}).items():
        for r, t in zip(dl["record"], dl["tag"]):
            by[t][t_].add(r)
    return by


# ======================================================================== A13 corroboration
def _a13(ctx: Context) -> Dict[str, Any]:
    """
    A13: for each sensor anomaly, count the records about its equipment dated near it.

    Follows each anomaly to its monitored variable, then to the equipment that variable monitors
    (``equipment_ref`` of the monitored_variable records), then to that equipment's direct topology
    neighbours. In a window from ``days_before`` before the anomaly start to ``days_after`` after its
    end, it collects the log entries, work orders and condition reports that A5 linked to the
    equipment itself and, separately, those linked only to its neighbours. When
    ``corroboration.outage_system_code`` is set and outage reports were ingested, outages of that
    system overlapping the window are counted too. An anomaly is corroborated when records about the
    equipment itself fall in the window; it is neighbour-only when only the neighbours have such
    records. Writes nothing to the graph.

    Profile keys read: ``corroboration.days_before`` and ``corroboration.days_after`` (default 7
    each) and ``corroboration.outage_system_code`` (optional).

    Puts in ``ctx.data["corroboration"]`` a list with one dict per anomaly: ``anomaly``,
    ``variable``, ``start``, ``equipment``, ``neighbours``, ``records``, ``record_ids``,
    ``neighbour_records``, ``outages``, ``corroborated`` and ``neighbour_only``.

    Args:
        ctx: Context, the run context; needs sensor_anomaly, monitored_variable and topology_edge
            records and A5's links

    Returns:
        findings: dict, ``anomalies``, ``with_equipment``, ``corroborated``, ``neighbour_only`` and
            ``with_outage`` (counts), ``window_days`` ([days before, days after]), ``by_variable``
            (per variable: anomalies, corroborated, neighbour-only and its equipment, most anomalies
            first) and ``chains`` (up to 40 corroborated anomalies with their record counts and up to
            two sample record ids per type)
    """
    cfg = ctx.profile.get("corroboration") or {}
    before, after = pd.Timedelta(days=int(cfg.get("days_before", 7))), pd.Timedelta(days=int(cfg.get("days_after", 7)))
    an = ctx.records["sensor_anomaly"].copy()
    an["start"] = pd.to_datetime(an["date"])
    an["stop"] = pd.to_datetime(an["end"]) if "end" in an else an["start"]
    mv = ctx.records["monitored_variable"]
    var_eq = mv.groupby(mv["source_id"].astype(str))["equipment_ref"].agg(lambda x: sorted(set(x.dropna().astype(str))))
    nb = _topology(ctx)
    by_tag = _links_by_tag(ctx)
    dates = _record_dates(ctx)
    outages = None
    if "outage_report" in ctx.records and cfg.get("outage_system_code"):
        o = ctx.records["outage_report"]
        o = o[o["attr.SYSTEM CODE"].astype(str).str.strip() == str(cfg["outage_system_code"])]
        outages = pd.DataFrame({"start": pd.to_datetime(o["date"]), "stop": pd.to_datetime(o["end_date"])})
    rows = []
    for a in an.itertuples():
        eqs = var_eq.get(str(a.variable), [])
        scope = set(eqs) | {n for e in eqs for n in nb.get(e, ())}
        lo, hi = a.start - before, a.stop + after

        def in_window(tags):
            """
            Records about the given tags dated inside this anomaly's window.

            Args:
                tags: set, equipment tags

            Returns:
                found: dict, record type to the sorted record ids in the window; types with no
                    such record are left out
            """
            out = {}
            for t, ser in dates.items():
                ids = {r for e in tags for r in by_tag.get(e, {}).get(t, ())}
                if ids:
                    ds = ser.reindex(list(ids))
                    hit = ds[(ds >= lo) & (ds <= hi)]
                    if len(hit):
                        out[t] = sorted(hit.index)
            return out
        found = in_window(set(eqs))                       # records about the monitored equipment itself
        near = in_window(scope - set(eqs))                # records about its direct topology neighbours only
        n_out = int(((outages["start"] <= hi) & (outages["stop"].fillna(outages["start"]) >= lo)).sum()) if outages is not None else 0
        rows.append({"anomaly": a.canonical_id, "variable": str(a.variable), "start": f"{a.start:%Y-%m-%d}",
                     "equipment": eqs, "neighbours": len(scope) - len(eqs),
                     "records": {t: len(v) for t, v in found.items()}, "record_ids": found,
                     "neighbour_records": {t: len(v) for t, v in near.items()}, "outages": n_out,
                     "corroborated": bool(found), "neighbour_only": bool(near) and not found})
    ctx.data["corroboration"] = rows
    n = len(rows)
    by_var = collections.Counter(r["variable"] for r in rows)
    corr_by_var = collections.Counter(r["variable"] for r in rows if r["corroborated"])
    return {"anomalies": n, "with_equipment": sum(1 for r in rows if r["equipment"]),
            "corroborated": sum(r["corroborated"] for r in rows),
            "neighbour_only": sum(r["neighbour_only"] for r in rows),
            "with_outage": sum(1 for r in rows if r["outages"]),
            "window_days": [int(cfg.get("days_before", 7)), int(cfg.get("days_after", 7))],
            "by_variable": [{"variable": v, "anomalies": by_var[v], "corroborated": corr_by_var[v],
                             "neighbour_only": sum(1 for r in rows if r["variable"] == v and r["neighbour_only"]),
                             "equipment": var_eq.get(v, [])} for v in sorted(by_var, key=lambda v: -by_var[v])],
            "chains": [{**{k: r[k] for k in ("anomaly", "variable", "start", "equipment", "neighbours", "records",
                                              "neighbour_records", "outages")},
                        "sample_records": {t: v[:2] for t, v in r["record_ids"].items()}}
                       for r in rows if r["corroborated"]][:40]}


A13_corroboration = Method("A13", "corroboration", "corroborate-v1",
                           ["type:sensor_anomaly", "type:monitored_variable", "type:topology_edge", "method:A5"],
                           ["corroboration"], _a13)


# =============================================================================== A14 network
def _a14(ctx: Context) -> Dict[str, Any]:
    """
    A14: the topology as a graph, with its hubs and the records that name them.

    Degrees count undirected topology neighbours; systems (records of type ``system``) are left out
    of the hubs because they are containers. Up to 20 hubs are ranked by the number of records about
    the equipment itself, then by degree, so equipment that appears only in the model ranks low. For
    each hub it counts the records (log entries, work orders, condition reports) that A5 linked to
    the hub alone and to the hub or any of its neighbours. Names come from the equipment_master
    records when present. Reads no profile keys, puts nothing in ``ctx.data`` and writes nothing to
    the graph.

    Args:
        ctx: Context, the run context; needs topology_edge records and A5's links

    Returns:
        findings: dict, ``nodes`` (tags with at least one neighbour), ``edges`` (undirected edges),
            ``equipment_with_records`` (tags linked to at least one record) and ``hubs`` (list of
            dicts: ``tag``, ``name``, ``degree``, ``records_own`` and ``records_with_neighbours``,
            each a count per record type)
    """
    nb = _topology(ctx)
    by_tag = _links_by_tag(ctx)
    names = {}
    if "equipment_master" in ctx.records:
        eq = ctx.records["equipment_master"]
        names = dict(zip(eq["source_id"].astype(str), eq["name"].astype(str)))
    systems = set(ctx.records["system"]["source_id"].astype(str)) if "system" in ctx.records else set()
    # hubs among equipment: systems are containers, so their degree says little about the network
    deg = {t: len(v) for t, v in nb.items() if t not in systems}
    own_n = {t: sum(len(by_tag.get(t, {}).get(k, ())) for k in ("operator_log", "work_order", "condition_report")) for t in deg}
    hubs = []
    # ranked by the records about the equipment itself: a model-only node with many connections but no
    # record of its own says little about what happened in the plant
    for t in sorted(deg, key=lambda t: (-own_n[t], -deg[t]))[:20]:
        near = {t} | nb[t]
        recs = {k: len({r for e in near for r in by_tag.get(e, {}).get(k, ())}) for k in ("operator_log", "work_order", "condition_report")}
        own = {k: len(by_tag.get(t, {}).get(k, ())) for k in ("operator_log", "work_order", "condition_report")}
        hubs.append({"tag": t, "name": names.get(t, ""), "degree": deg[t], "records_own": own, "records_with_neighbours": recs})
    linked = {t for t, d in by_tag.items() if any(d.values())}
    return {"nodes": len(nb), "edges": sum(len(v) for v in nb.values()) // 2,
            "equipment_with_records": len(linked), "hubs": hubs}


A14_network = Method("A14", "network", "network-v1", ["type:topology_edge", "method:A5"], ["network"], _a14)
