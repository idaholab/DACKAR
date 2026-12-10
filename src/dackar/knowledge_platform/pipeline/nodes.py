"""Canonical records to graph nodes and structural edges (the load step's projection rules).

One function per contract type turns ingested records into rows for one KG label, with the fields the
label requires (``knowledge_graph/schemas``) and plant codes mapped onto the schema's controlled lists
(the raw code is always kept, as ``raw_<field>``). Mappings come from the plant profile (``codes``).

Projection rules:

- **one node per canonical concept.** An equipment list or a monitored-variable list can repeat an id
  across rows (unit-collapsed tags; a variable tied to two pieces of equipment). The node takes the
  first row per id; every row stays an ingest record.
- **structural relations come from the records**, written after all nodes exist, so the gate's endpoint
  check passes: system and equipment composition, topology links, variable-to-equipment, anomaly-to-
  variable. Their envelope basis is ``source_record``.
- **no text on nodes.** Narrative goes to Chroma only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

TEXT_TYPES = {"operator_log": "log_entry", "work_order": "work_order", "condition_report": "condition_report",
              "outage_report": "outage_instance"}
STRUCT_TYPES = {"equipment_master": "element_usage", "system": "element_usage",
                "monitored_variable": "monitored_variable", "sensor_anomaly": "anomaly"}
LABEL_FOR_TYPE = {**TEXT_TYPES, **STRUCT_TYPES}
_DROP = {"text", "author"}


def _map(series: pd.Series, mapping: Dict[str, str], default: Optional[str] = None) -> pd.Series:
    """
    Map plant codes onto a schema's controlled list.

    Values and mapping keys are compared after trimming spaces.

    Args:
        series: pandas.Series, the raw codes
        mapping: dict, raw code to schema value
        default: str, optional, the value for a code that is missing or not in the mapping

    Returns:
        values: pandas.Series, the mapped value per row
    """
    s = series.astype("string").str.strip()
    m = {str(k).strip(): v for k, v in (mapping or {}).items()}
    out = s.map(lambda v: m.get(v, default) if isinstance(v, str) else default)
    return out


def _base(df: pd.DataFrame, extra: List[str]) -> pd.DataFrame:
    """
    The columns every node keeps, plus some extra ones, when present.

    Args:
        df: pandas.DataFrame, the canonical records
        extra: list of str, more columns to keep

    Returns:
        rows: pandas.DataFrame, a copy with ``canonical_id``, ``date``, ``site``, ``unit``,
            ``text_hash``, ``has_text``, ``source_file``, ``source_row`` and the extra columns, each
            only when ``df`` has it
    """
    keep = [c for c in ["canonical_id", "date", "site", "unit", "text_hash", "has_text", "source_file", "source_row"]
            + extra if c in df.columns]
    return df[keep].copy()


def node_rows(type_: str, df: pd.DataFrame, codes: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Node rows for one contract type, ready for ``persist_many``.

    Each type has its own rule: which fields go on the node, which plant codes are mapped through the
    profile (the raw value is kept as ``raw_<field>``), and which required fields get a stand-in
    value. Equipment, system and monitored-variable lists keep the first row per ``source_id`` and get
    a ``{source_type}:element:<tag>`` or ``{source_type}:variable:<id>`` canonical id. For text types,
    ``text`` and ``text_hash`` stay on the rows for the content store.

    Args:
        type_: str, the contract type
        df: pandas.DataFrame, the canonical records of that type
        codes: dict, the profile's ``codes`` block, mappings by type

    Returns:
        tuple: (rows, stats)

            - rows: pandas.DataFrame, one row per node
            - stats: dict, counts such as ``rows_collapsed`` or ``status unmapped``

    Raises:
        ValueError: if the type has no node rule
    """
    c = (codes or {}).get(type_, {})
    stats: Dict[str, int] = {}
    if type_ == "operator_log":
        out = _base(df, ["timestamp", "entry_type", "log_name", "shift", "position"])
        # plant attributes named in the profile go on the node (for example a system code); the rest
        # stay in the ingest records only
        for a in c.get("node_attributes", []):
            if f"attr.{a}" in df:
                out[a] = df[f"attr.{a}"]
    elif type_ == "work_order":
        out = _base(df, [])
        out["created_on"] = df["date"]
        out["raw_status"] = df.get("status")
        out["status"] = _map(df["status"], c.get("status", {}), default="open")
        out["description"] = "(text in the content store)"        # required by the schema; text stays in Chroma
        if "attr.Work Order Type" in df:
            out["work_type"] = df["attr.Work Order Type"]
        stats["status unmapped"] = int(df["status"].notna().sum() - df["status"].map(
            lambda v: str(v).strip() in {str(k) for k in c.get("status", {})}).sum())
    elif type_ == "condition_report":
        out = _base(df, [])
        for a in ("attr.Eq Fail", "attr.Location"):
            if a in df:
                out[a.replace("attr.", "").lower().replace(" ", "_")] = df[a]
    elif type_ == "outage_report":
        out = _base(df, ["end_date"])
        out["start_date"] = df["date"]
        raw = df.get("attr.STATE CODE", df.get("outage_type"))
        out["raw_state_code"] = raw
        out["raw_primary_state"] = df.get("outage_type")
        out["outage_type"] = _map(raw, c.get("outage_type", {}), default="unplanned")
        out["status"] = c.get("status_default", "completed")
        for a in ("attr.SYSTEM CODE", "attr.CAUSE CODE", "attr.EVENT TYPE CODE", "equipment_ref"):
            if a in df:
                out["outage_" + a.replace("attr.", "").lower().replace(" ", "_")] = df[a]
    elif type_ in ("equipment_master", "system"):
        first = ~df["source_id"].duplicated()                       # one node per tag
        stats["rows_collapsed"] = int((~first).sum())
        d = df[first]
        out = _base(d, [])
        out["tag"] = d["source_id"]
        out["name"] = d["name"] if "name" in d and d["name"].notna().any() else d["source_id"]
        out["name"] = out["name"].fillna(d["source_id"])
        if "type" in d:
            out["equipment_type"] = d["type"]
        out["kind"] = "system" if type_ == "system" else "equipment"
        out["canonical_id"] = (d["canonical_id"].str.split(":").str[0] + ":element:" + d["source_id"].astype(str))
    elif type_ == "monitored_variable":
        first = ~df["source_id"].duplicated()
        stats["rows_collapsed"] = int((~first).sum())
        d = df[first]
        out = _base(d, [])
        if "description" in d:
            out["description"] = d["description"]
        out["canonical_id"] = d["canonical_id"].str.split(":").str[0] + ":variable:" + d["source_id"].astype(str)
    elif type_ == "sensor_anomaly":
        out = _base(df, ["end"])
        out["t_detection"] = df["date"]
        out["variable"] = df["variable"]
        if "score" in df:
            out["score"] = df["score"]
    else:
        raise ValueError(f"no node rule for type {type_!r}")
    if "text" in df and type_ in TEXT_TYPES:
        out["text"] = df.loc[out.index, "text"]
    return out, stats


def element_id(source_type: str, tag: str) -> str:
    """
    The canonical id of an equipment or system node.

    Args:
        source_type: str, the source type, the first part of the record's canonical id
        tag: str, the equipment or system tag

    Returns:
        canonical_id: str, ``{source_type}:element:{tag}``
    """
    return f"{source_type}:element:{tag}"


def structural_edges(records: Dict[str, List[pd.DataFrame]], codes: Dict[str, Any]
                     ) -> List[Tuple[str, str, str, List[Tuple[str, str, Dict[str, Any]]]]]:
    """
    Relations stated by the structural records.

    Each (relation, from_label, to_label) appears **once**, with every edge pooled from all sources.
    ``assert_relations`` replaces a producer's earlier edges of a relation, so writing one relation in
    two calls (system composition from one file, topology composition from another) would make the
    second call delete the first call's edges. An edge stated twice keeps its first attributes.

    Args:
        records: dict, contract type to the list of tables of that type
        codes: dict, the profile's ``codes`` block, for the topology relation mapping

    Returns:
        relations: list of tuple, each ``(relation, from_label, to_label, pairs)`` where ``pairs`` is a
            list of ``(from_id, to_id, attrs)``
    """
    pooled: Dict[Tuple[str, str, str], Dict[Tuple[str, str], Dict[str, Any]]] = {}
    for rel, fl, tl, pairs in _structural_edges(records, codes):
        bucket = pooled.setdefault((rel, fl, tl), {})
        for a, b, attrs in pairs:
            bucket.setdefault((a, b), attrs)                     # an edge stated twice is one edge
    return [(rel, fl, tl, [(a, b, x) for (a, b), x in edges.items()]) for (rel, fl, tl), edges in pooled.items()]


def _structural_edges(records, codes):
    """
    Relations stated by the structural records, one group per source table, not yet pooled.

    Topology edges link elements, with the relation mapped from the raw type through the profile
    (``references_element_usage`` when unmapped) and the raw type and medium kept as attributes.
    Monitored variables give ``monitors`` edges to their equipment, and anomalies give
    ``detected_by`` edges to their variable.

    Args:
        records: dict, contract type to the list of tables of that type
        codes: dict, the profile's ``codes`` block

    Returns:
        relations: list of tuple, each ``(relation, from_label, to_label, pairs)`` where ``pairs`` is a
            list of ``(from_id, to_id, attrs)``; one relation can appear several times
    """
    out = []
    topo_map = (codes or {}).get("topology_edge", {}).get("relation", {})
    for df in records.get("topology_edge", []):
        st = df["canonical_id"].str.split(":").str[0].iloc[0]
        groups: Dict[str, List] = {}
        for r in df.itertuples():
            raw = str(r.relation).strip()
            rel = topo_map.get(raw, "references_element_usage")
            attrs = {"raw_type": raw}
            med = getattr(r, "medium", None)
            if isinstance(med, str) and med.strip() and med.strip().lower() != "nan":
                attrs["medium"] = med.strip()
            groups.setdefault(rel, []).append((element_id(st, r.from_id), element_id(st, r.to_id), attrs))
        for rel, pairs in groups.items():
            uniq = {(a, b): x for a, b, x in pairs}                 # an edge stated twice is one edge
            out.append((rel, "element_usage", "element_usage", [(a, b, x) for (a, b), x in uniq.items()]))
    for df in records.get("monitored_variable", []):
        st = df["canonical_id"].str.split(":").str[0].iloc[0]
        pairs = {(f"{st}:variable:{r.source_id}", element_id(st, r.equipment_ref))
                 for r in df.itertuples() if isinstance(r.equipment_ref, str)}
        out.append(("monitors", "monitored_variable", "element_usage", [(a, b, {}) for a, b in pairs]))
    for df in records.get("sensor_anomaly", []):
        st = df["canonical_id"].str.split(":").str[0].iloc[0]
        out.append(("detected_by", "anomaly", "monitored_variable",
                    [(r.canonical_id, f"{st}:variable:{r.variable}", {}) for r in df.itertuples()]))
    return out
