"""The access protocol: three write intents, two reads, one gate (cross_project_analysis.md §5).

Writes:
- ``persist_many(label, records, envelope)``: canonical concepts. Each record is a graph node (no
  text); records with text also get a content entry keyed by ``text_hash`` (shared by every record
  with the same text, so each distinct text is embedded once). Derived concepts (§2f-2) use it too.
- ``assert_relations(relation, from_label, to_label, pairs, envelope)``: relations between concepts
  that already exist. A rerun of the same producer replaces its earlier edges of that relation.
  Fans out to the content store: each source record's content entry gains the target id.
- ``save_artifact(name, payload)``: a run output, to the artifact folder only (no journal).

Reads: ``retrieve(vector, top_k, where)`` (content store) and ``graph_query(cypher, params)``.

The gate (every write): the label and relation are declared in the schemas (DACKAR's curated set
plus the platform proposal), the relation's endpoints match a declared pair, required node
properties are present, enum values are allowed, and relation endpoints exist.

Every ``persist_many`` and ``assert_relations`` is journaled (``journal.py``) and applied to both
stores; ``replay()`` finishes entries a crash or a store failure left incomplete.
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .envelope import Envelope
from .journal import Journal

PLATFORM_SCHEMA = Path(__file__).with_name("schemas") / "platformSchema.toml"
CURATED_DIR = Path(__file__).resolve().parents[2] / "knowledge_graph" / "schemas"
# The curated set DACKAR's loader manages (tests/knowledge_graph/test_schema_loading.py, CURATED).
CURATED = ["nuclearEntitySchema", "mbseSchema", "documentSchema", "conditionReportSchema", "fmeaSchema",
           "causalSchema", "safetyRiskSchema", "rootCauseAnalysisSchema", "hazopSchema", "stpaSchema",
           "workOrderSchema", "outageSchema", "equipmentOperationSchema", "monitoringSystemSchema",
           "numericPerformanceSchema", "supplyChainSchema", "systemSimulationSchema",
           "temporalRelationSchema", "regulatorySchema"]


def derived_id(producer: str, member_ids: Iterable[str], prefix: str = "derived", key: str = "") -> str:
    """Canonical id of a derived concept (rule §2f-2): the producer plus its sorted members, so a rerun
    with the same members gives the same id, and a different producer or membership a different one.

    ``key`` names what the concept is about when members alone do not identify it: the same log
    entries can cite two work orders and so form two threads, which differ only by work order."""
    import hashlib
    parts = [producer] + ([f"key={key}"] if key else []) + sorted(member_ids)
    h = hashlib.sha1(("\x1f".join(parts)).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{producer}:{h}"


class GateError(ValueError):
    """A write the gate refused. Nothing was written to any store."""


def load_schema(extra: Sequence[str | Path] = (PLATFORM_SCHEMA,)) -> Dict[str, Any]:
    from dackar.knowledge_graph.kg_schema_builder_workflow import load_and_merge_schemas
    return load_and_merge_schemas([CURATED_DIR / f"{n}.toml" for n in CURATED] + [Path(p) for p in extra])


def _clean(v: Any) -> Any:
    """A value Neo4j and Chroma both accept: str, int, float, bool (None is dropped by callers)."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(v).isoformat()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def _props(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: c for k, v in rec.items() if (c := _clean(v)) is not None}


class Platform:
    """One plant's stores, behind the protocol. ``graph`` and ``content`` are adapters (stores.py)."""

    def __init__(self, graph, content, run_dir: str, run_id: str, schema: Optional[Dict[str, Any]] = None,
                 embed: Optional[Callable[[List[str]], np.ndarray]] = None, batch_size: int = 5000):
        from dackar.knowledge_graph.kg_schema_builder_workflow import build_primary_key_map, relation_endpoint_map
        self.graph, self.content = graph, content
        self.run_id = run_id
        self.schema = schema or load_schema()
        self.pk = build_primary_key_map(self.schema)
        self.endpoints = relation_endpoint_map(self.schema)
        self.embed = embed
        self.batch_size = batch_size
        self.run_dir = run_dir
        self.journal = Journal(os.path.join(run_dir, "journal"))
        self.artifact_dir = os.path.join(run_dir, "artifacts")
        os.makedirs(self.artifact_dir, exist_ok=True)
        if hasattr(self.graph, "pk") and not self.graph.pk:
            self.graph.pk = self.pk

    # =============================================================================== the gate
    def _node_spec(self, label: str) -> Dict[str, Any]:
        spec = (self.schema.get("node") or {}).get(label)
        if spec is None:
            raise GateError(f"node type '{label}' is not declared in the schemas")
        return spec

    def required_fields(self, label: str) -> List[str]:
        """The properties a node of this type must carry (the gate refuses a node without them)."""
        spec = self._node_spec(label)
        props = spec.get("node_properties") or spec.get("properties") or []
        return [p["name"] for p in props if not p.get("optional", True)]

    def gate_nodes(self, label: str, rows: List[Dict[str, Any]]) -> None:
        spec = self._node_spec(label)
        props = spec.get("node_properties") or spec.get("properties") or []
        required = [p["name"] for p in props if not p.get("optional", True)]
        enums = {p["name"]: set(p["enum_values"]) for p in props if p.get("type") == "enum"}
        key = self.pk.get(label, "id")
        seen = set()
        for r in rows:
            miss = [f for f in required if f not in r]
            if miss:
                raise GateError(f"{label} {r.get(key)!r}: missing required {miss}")
            for f, allowed in enums.items():
                if f in r and r[f] not in allowed:
                    raise GateError(f"{label} {r.get(key)!r}: {f}={r[f]!r} not in {sorted(allowed)}")
            if r[key] in seen:
                raise GateError(f"{label}: duplicate {key} {r[key]!r} in one batch")
            seen.add(r[key])

    def gate_relation(self, relation: str, from_label: str, to_label: str,
                      pairs: List[Tuple[str, str]]) -> None:
        declared = self.endpoints.get(relation)
        if not declared:
            raise GateError(f"relation '{relation}' is not declared in the schemas")
        if (from_label, to_label) not in declared:
            raise GateError(f"relation '{relation}' is declared for {declared}, not ({from_label}, {to_label})")
        froms = {f for f, _ in pairs}
        tos = {t for _, t in pairs}
        missing_f = froms - self.graph.exists(from_label, list(froms))
        missing_t = tos - self.graph.exists(to_label, list(tos))
        if missing_f or missing_t:
            raise GateError(f"relation '{relation}': {len(missing_f)} source and {len(missing_t)} target "
                            "endpoint(s) do not exist")

    # ============================================================================ write intents
    def persist_many(self, label: str, records: pd.DataFrame | List[Dict[str, Any]], envelope: Envelope,
                     text_col: str = "text", hash_col: str = "text_hash", node_fields: Optional[List[str]] = None,
                     vectors: Optional[Dict[str, Sequence[float]]] = None, progress: bool = False) -> Dict[str, int]:
        """Write canonical concepts in batches. Returns counts (nodes, content entries, embedded now).

        ``node_fields``: the columns that go on the graph node (default: every column but the text).
        ``vectors``: precomputed embeddings by text hash; other texts are embedded with ``embed``.
        """
        df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        key = self.pk.get(label, "id")
        renamed = {}
        if key not in df and "canonical_id" in df:
            renamed = {"canonical_id": key}
            df = df.rename(columns=renamed)
        has_text = text_col in df
        fields = [renamed.get(c, c) for c in node_fields] if node_fields else [c for c in df.columns if c != text_col]
        totals = {"nodes": 0, "content": 0, "embedded_now": 0, "batches": 0}
        for start in range(0, len(df), self.batch_size):
            chunk = df.iloc[start:start + self.batch_size]
            rows = [dict(_props(r), **envelope.as_props()) for r in chunk[fields].to_dict("records")]
            self.gate_nodes(label, rows)
            content = None
            if has_text:
                t = chunk[chunk[text_col].notna() & (chunk[text_col].astype(str).str.strip() != "")]
                t = t.drop_duplicates(hash_col)
                meta_cols = [c for c in ("site", "unit") if c in t]
                content = {"ids": t[hash_col].tolist(), "texts": t[text_col].astype(str).tolist(),
                           "metas": [dict({"label": label, "first_record": str(r[key])},
                                          **{c: str(r[c]) for c in meta_cols if _clean(r[c]) is not None})
                                     for r in t[[key] + meta_cols].to_dict("records")]}
            payload = {"label": label, "rows": rows, "content": content, "vectors": vectors}
            stores = ["graph"] + (["content"] if content and content["ids"] else [])
            entry = self.journal.begin("persist", stores, {"label": label, "rows": rows, "content": content})
            n_now = self._apply_persist(entry, payload, stores)
            totals["nodes"] += len(rows)
            totals["content"] += len(content["ids"]) if content else 0
            totals["embedded_now"] += n_now
            totals["batches"] += 1
            if progress and totals["batches"] % 20 == 0:
                print(f"  persist {label}: {start + len(chunk):,}/{len(df):,}", flush=True)
        return totals

    def _apply_persist(self, entry: str, payload: Dict[str, Any], stores: List[str]) -> int:
        embedded = 0
        if "graph" in stores:
            self.graph.upsert_nodes(payload["label"], payload["rows"])
            self.journal.done(entry, "graph")
        if "content" in stores:
            c = payload["content"]
            have = self.content.get(c["ids"]) if hasattr(self.content, "get") else {}
            todo = [i for i, h in enumerate(c["ids"]) if h not in have]
            if todo:
                vecs = payload.get("vectors") or {}
                missing = [i for i in todo if c["ids"][i] not in vecs]
                fresh = {}
                if missing:
                    if self.embed is None:
                        raise RuntimeError(f"{len(missing)} text(s) have no vector and no embed function")
                    out = self.embed([c["texts"][i] for i in missing])
                    fresh = {c["ids"][i]: v for i, v in zip(missing, out)}
                    embedded = len(missing)
                self.content.upsert([c["ids"][i] for i in todo], [c["texts"][i] for i in todo],
                                    [c["metas"][i] for i in todo],
                                    [vecs.get(c["ids"][i], fresh.get(c["ids"][i])) for i in todo])
            self.journal.done(entry, "content")
        return embedded

    def assert_relations(self, relation: str, from_label: str, to_label: str,
                         pairs: Sequence[Tuple[str, str]] | Sequence[Tuple[str, str, Dict[str, Any]]],
                         envelope: Envelope, content_ref: Optional[Dict[str, str]] = None) -> Dict[str, int]:
        """Write relations between existing concepts; replace this producer's earlier edges.

        ``pairs``: ``(from_id, to_id)`` or ``(from_id, to_id, attrs)``.
        ``content_ref``: ``{from_id: text_hash}``, so each source's content entry gains the target id
        (the no-drift rule: the content store agrees with the graph). Omit for relations whose
        source has no text.
        """
        norm = [(p[0], p[1], dict(p[2]) if len(p) > 2 else {}) for p in pairs]
        self.gate_relation(relation, from_label, to_label, [(f, t) for f, t, _ in norm])
        rows = [{"from": f, "to": t, "attrs": dict(_props(a), **envelope.as_props())} for f, t, a in norm]
        ref = None
        if content_ref:
            hashes = [content_ref.get(f) for f, _, _ in norm]
            ref = {"ids": [h for h in hashes if h], "key": f"ref_{relation}",
                   "values": [t for (f, t, _), h in zip(norm, hashes) if h]}
        payload = {"relation": relation, "from_label": from_label, "to_label": to_label, "rows": rows,
                   "producer": envelope.producer, "ref": ref}
        stores = ["graph"] + (["content"] if ref and ref["ids"] else [])
        entry = self.journal.begin("assert_relation", stores, payload)
        replaced = self._apply_relations(entry, payload, stores)
        return {"edges": len(rows), "replaced": replaced}

    def _apply_relations(self, entry: str, payload: Dict[str, Any], stores: List[str]) -> int:
        replaced = 0
        if "graph" in stores:
            keep = [(r["from"], r["to"]) for r in payload["rows"]]
            replaced = self.graph.delete_edges_by_producer(payload["relation"], payload["producer"], keep)
            for s in range(0, len(payload["rows"]), self.batch_size):
                self.graph.upsert_edges(payload["relation"], payload["from_label"], payload["to_label"],
                                        payload["rows"][s:s + self.batch_size])
            self.journal.done(entry, "graph")
        if "content" in stores:
            r = payload["ref"]
            self.content.add_refs(r["ids"], r["key"], r["values"])
            self.journal.done(entry, "content")
        return replaced

    def save_artifact(self, name: str, payload: Any) -> str:
        """A run output (findings, review files, the dashboard). Run-keyed, one store, no journal."""
        path = os.path.join(self.artifact_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(payload, (bytes, str)):
            with open(path, "wb" if isinstance(payload, bytes) else "w") as fh:
                fh.write(payload)
        else:
            with open(path, "w") as fh:
                json.dump(payload, fh, indent=2, default=str)
        return path

    # ==================================================================================== replay
    def replay(self) -> Dict[str, int]:
        """Finish every journal entry a failure left incomplete. Idempotent."""
        done = {"persist": 0, "assert_relation": 0}
        for e in self.journal.pending():
            payload = self.journal.load_payload(e)
            if e["intent"] == "persist":
                self._apply_persist(e["id"], dict(payload, vectors=None), e["missing"])
            else:
                self._apply_relations(e["id"], payload, e["missing"])
            done[e["intent"]] += 1
        return done

    # ===================================================================================== reads
    def retrieve(self, vector: Sequence[float], top_k: int = 10, where: Optional[Dict[str, Any]] = None):
        return self.content.query(vector, top_k=top_k, where=where)

    def graph_query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        return self.graph.query(cypher, params)
