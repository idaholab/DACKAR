"""The access protocol: three write intents, two reads, one gate.

Writes:

- ``persist_many(label, records, envelope)``: canonical concepts. Each record is a graph node (no
  text); records with text also get a content entry keyed by ``text_hash`` (shared by every record
  with the same text, so each distinct text is embedded once). Derived concepts (concepts a method
  builds from other records, such as an issue that groups log entries, with an id from
  ``derived_id``) use it too.
- ``assert_relations(relation, from_label, to_label, pairs, envelope)``: relations between concepts
  that already exist. A rerun of the same producer replaces its earlier edges of that relation.
  Fans out to the content store: each source record's content entry gains the target id, and loses
  the ids the rerun dropped (so the content store keeps agreeing with the graph).
- ``save_artifact(name, payload)``: a run output, to the artifact folder only (no journal).

Reads: ``retrieve(vector, top_k, where)`` (content store) and ``graph_query(cypher, params)``
(read-only: a query that would write is refused, and Neo4j runs it in a read transaction).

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
import re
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
    """
    Canonical id of a derived concept, built from the producer and its sorted members.

    A derived concept is one a method builds from other records (for example an issue that groups
    log entries). Its id depends only on the producer, the optional key and the set of members, so a
    rerun with the same members gives the same id, and a different producer or membership gives a
    different one. The member order does not matter.

    Args:
        producer: str, the method and its version that builds the concept, e.g. ``recurrence-v1``
        member_ids: Iterable[str], ids of the records the concept is made of
        prefix: str, optional, the first part of the id (default ``derived``)
        key: str, optional, what the concept is about when members alone do not identify it: the
            same log entries can cite two work orders and so form two threads, which differ only by
            work order

    Returns:
        concept_id: str, ``<prefix>:<producer>:<hash>``, where the hash is the first 16 hex digits
            of a SHA-1 over the producer, the key and the sorted members
    """
    import hashlib
    parts = [producer] + ([f"key={key}"] if key else []) + sorted(member_ids)
    h = hashlib.sha1(("\x1f".join(parts)).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{producer}:{h}"


class GateError(ValueError):
    """
    A write the gate refused. Nothing was written to any store.
    """


# Cypher clauses that write. ``graph_query`` refuses a query that uses one (after removing string
# literals, quoted names and comments); Neo4j also runs every ``graph_query`` in a read transaction.
_WRITE_CLAUSE = re.compile(r"\b(?:CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|FOREACH|LOAD\s+CSV)\b", re.I)
_NOT_CODE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`[^`]*`|//[^\n]*|/\*.*?\*/", re.S)


def load_schema(extra: Sequence[str | Path] = (PLATFORM_SCHEMA,)) -> Dict[str, Any]:
    """
    Load DACKAR's curated schemas plus extra schema files and merge them into one schema.

    Args:
        extra: Sequence[str | Path], optional, more TOML schema files to merge after the curated set
            (default: the platform schema, ``schemas/platformSchema.toml``)

    Returns:
        schema: dict, the merged schema with top-level keys ``node`` and ``relation``
    """
    from dackar.knowledge_graph.kg_schema_builder_workflow import load_and_merge_schemas
    return load_and_merge_schemas([CURATED_DIR / f"{n}.toml" for n in CURATED] + [Path(p) for p in extra])


def _clean(v: Any) -> Any:
    """
    Turn a value into one Neo4j and Chroma both accept: str, int, float or bool.

    Missing values (None, NaN, ``pd.NA``, ``pd.NaT``) become None, which callers drop. Dates and
    timestamps become ISO strings, NumPy scalars become Python scalars, and any other type becomes
    its string form.

    Args:
        v: Any, the value to clean

    Returns:
        value: str | int | float | bool | None, the cleaned value, or None when it is missing
    """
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
    """
    Clean every value of a record and drop the missing ones.

    Args:
        rec: dict, one record, field name to value

    Returns:
        props: dict, the fields whose cleaned value (``_clean``) is not None
    """
    return {k: c for k, v in rec.items() if (c := _clean(v)) is not None}


class Platform:
    """
    One plant's stores, behind the protocol. ``graph`` and ``content`` are adapters (``stores.py``).

    Creating a platform loads the schema (when none is given), builds the primary key and relation
    endpoint maps from it, opens the write journal in ``<run_dir>/journal`` and creates the artifact
    folder ``<run_dir>/artifacts``. A graph adapter with an empty ``pk`` map is given the schema's.

    Args:
        graph: InMemoryGraph | Neo4jGraph, the graph store adapter
        content: InMemoryContent | ChromaContent, the content store adapter
        run_dir: str, the run folder that holds the journal and the artifacts
        run_id: str, the run this platform writes for
        schema: dict, optional, a merged schema (default: ``load_schema()``)
        embed: Callable[[List[str]], np.ndarray], optional, turns texts into one vector each; needed
            only when ``persist_many`` gets texts without a precomputed vector
        batch_size: int, optional, how many records or edges go into one write (default 5000)
    """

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
        """
        The schema entry of a node type.

        Args:
            label: str, the node type

        Returns:
            spec: dict, the node type's entry under ``node`` in the schema

        Raises:
            GateError: if the node type is not declared in the schemas
        """
        spec = (self.schema.get("node") or {}).get(label)
        if spec is None:
            raise GateError(f"node type '{label}' is not declared in the schemas")
        return spec

    def required_fields(self, label: str) -> List[str]:
        """
        The properties a node of this type must carry (the gate refuses a node without them).

        A property is required when the schema marks it ``optional = false``; properties that do not
        say are optional.

        Args:
            label: str, the node type

        Returns:
            fields: list, names of the required properties
        """
        spec = self._node_spec(label)
        props = spec.get("node_properties") or spec.get("properties") or []
        return [p["name"] for p in props if not p.get("optional", True)]

    def gate_nodes(self, label: str, rows: List[Dict[str, Any]]) -> None:
        """
        Check a batch of nodes against the schema before it is written.

        Each row must carry every required property, every enum property must hold an allowed
        value, and no primary key may appear twice in the batch.

        Args:
            label: str, the node type
            rows: list, the nodes to write, one property dict each

        Raises:
            GateError: if the node type is not declared, a row misses a required property, an enum
                value is not allowed, or a primary key is repeated in the batch
        """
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
        """
        Check a batch of relations against the schema and the graph before it is written.

        The relation must be declared, ``(from_label, to_label)`` must be one of its declared
        endpoint pairs, and every source and target id must already exist in the graph.

        Args:
            relation: str, the relation type
            from_label: str, the node type of the sources
            to_label: str, the node type of the targets
            pairs: list, ``(from_id, to_id)`` tuples

        Raises:
            GateError: if the relation is not declared, is not declared for these node types, or
                some endpoints do not exist
        """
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
        """
        Write canonical concepts in batches of ``batch_size``.

        A ``canonical_id`` column is renamed to the node type's primary key when that key is
        missing. Each batch is cleaned, given the envelope's properties and gated, then journaled
        and written to the graph. Records with a non-empty text also get a content entry keyed by
        their text hash (one per distinct hash in the batch), with metadata ``label``,
        ``first_record`` and, when present, ``site`` and ``unit``. Texts already in the content
        store are not embedded or written again.

        Args:
            label: str, the node type
            records: pd.DataFrame | List[Dict[str, Any]], the records, one per node
            envelope: Envelope, who wrote the nodes, in which run and how
            text_col: str, optional, the column with the text (default ``text``)
            hash_col: str, optional, the column with the text hash (default ``text_hash``)
            node_fields: List[str], optional, the columns that go on the graph node (default: every
                column but the text)
            vectors: Dict[str, Sequence[float]], optional, precomputed embeddings by text hash;
                other texts are embedded with ``embed``
            progress: bool, optional, print progress every 20 batches

        Returns:
            totals: dict, counts ``nodes``, ``content`` (content entries), ``embedded_now`` (texts
                embedded in this call) and ``batches``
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
        """
        Apply one journaled ``persist`` batch to the named stores, marking each store done.

        The graph gets the node rows. The content store gets only the entries it does not hold
        yet; their vectors come from ``payload["vectors"]`` or, failing that, from ``embed``.

        Args:
            entry: str, the journal entry id
            payload: dict, ``label``, ``rows``, ``content`` (``ids``, ``texts``, ``metas``) and
                ``vectors`` (precomputed embeddings by text hash, or None)
            stores: list, the stores to write: ``graph``, ``content`` or both

        Returns:
            embedded: int, how many texts were embedded in this call

        Raises:
            RuntimeError: if some new texts have no precomputed vector and the platform has no
                embed function
        """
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
                         envelope: Envelope, content_ref: Optional[Dict[str, str]] = None,
                         hash_field: str = "text_hash") -> Dict[str, int]:
        """
        Write relations between existing concepts; replace this producer's earlier edges.

        The batch is gated, given the envelope's properties and journaled. Edges of this relation
        written earlier by the same producer and not in this batch are deleted.

        Args:
            relation: str, the relation type
            from_label: str, the node type of the sources
            to_label: str, the node type of the targets
            pairs: Sequence[tuple], ``(from_id, to_id)`` or ``(from_id, to_id, attrs)``
            envelope: Envelope, who wrote the edges, in which run and how
            content_ref: Dict[str, str], optional, ``{from_id: text_hash}``, so each source's content
                entry gains the target id under ``ref_<relation>`` (the no-drift rule: the content
                store agrees with the graph). The entries of the sources whose edges this rerun
                drops lose the ids no longer backed by any edge. Omit for relations whose source
                has no text.
            hash_field: str, optional, the source node property holding the text hash, used to find
                the content entries of dropped edges (default ``text_hash``)

        Returns:
            counts: dict, ``edges`` (edges written) and ``replaced`` (earlier edges deleted)
        """
        norm = [(p[0], p[1], dict(p[2]) if len(p) > 2 else {}) for p in pairs]
        self.gate_relation(relation, from_label, to_label, [(f, t) for f, t, _ in norm])
        rows = [{"from": f, "to": t, "attrs": dict(_props(a), **envelope.as_props())} for f, t, a in norm]
        ref = None
        if content_ref:
            hashes = [content_ref.get(f) for f, _, _ in norm]
            ref = {"ids": [h for h in hashes if h], "key": f"ref_{relation}",
                   "values": [t for (f, t, _), h in zip(norm, hashes) if h]}
        # Content entries whose references may shrink: the sources of the edges this rerun drops.
        # Found before the write and kept in the journal entry, so a replay still knows them.
        prune = None
        if content_ref is not None:
            stale = self.graph.stale_sources(relation, envelope.producer, [(f, t) for f, t, _ in norm],
                                             from_label, hash_field)
            if stale:
                prune = {"key": f"ref_{relation}", "field": hash_field, "ids": stale}
        payload = {"relation": relation, "from_label": from_label, "to_label": to_label, "rows": rows,
                   "producer": envelope.producer, "ref": ref, "prune": prune}
        stores = ["graph"] + (["content"] if (ref and ref["ids"]) or prune else [])
        entry = self.journal.begin("assert_relation", stores, payload)
        replaced = self._apply_relations(entry, payload, stores)
        return {"edges": len(rows), "replaced": replaced}

    def _apply_relations(self, entry: str, payload: Dict[str, Any], stores: List[str]) -> int:
        """
        Apply one journaled ``assert_relation`` batch to the named stores, marking each store done.

        In the graph, the producer's earlier edges of this relation that are not in the batch are
        deleted, then the batch is upserted in chunks of ``batch_size``. In the content store, the
        target ids are added to the source entries' reference field, then the entries listed under
        ``prune`` keep only the ids the graph still backs (read from the graph after its write).

        Args:
            entry: str, the journal entry id
            payload: dict, ``relation``, ``from_label``, ``to_label``, ``rows``, ``producer``,
                ``ref`` (``ids``, ``key``, ``values``, or None) and ``prune`` (``key``, ``field``,
                ``ids``, or None; absent in entries written before it existed)
            stores: list, the stores to write: ``graph``, ``content`` or both

        Returns:
            replaced: int, how many earlier edges were deleted (0 when the graph is not written)
        """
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
            if r and r["ids"]:
                self.content.add_refs(r["ids"], r["key"], r["values"])
            p = payload.get("prune")
            if p:
                live = self.graph.targets_by_source(payload["relation"], payload["from_label"],
                                                    p["field"], p["ids"])
                self.content.retain_refs(p["ids"], p["key"], live)
            self.journal.done(entry, "content")
        return replaced

    def save_artifact(self, name: str, payload: Any) -> str:
        """
        Save a run output (findings, review files, the dashboard) to the artifact folder.

        Run-keyed, one store, no journal. Bytes and strings are written as they are; any other
        payload is written as indented JSON (values JSON cannot hold become strings).

        Args:
            name: str, the file path inside the artifact folder; sub-folders are created
            payload: Any, the content to save

        Returns:
            path: str, the path of the saved file
        """
        path = os.path.join(self.artifact_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(payload, bytes):
            with open(path, "wb") as fh:
                fh.write(payload)
        elif isinstance(payload, str):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(payload)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
        return path

    # ==================================================================================== replay
    def replay(self) -> Dict[str, int]:
        """
        Finish every journal entry a failure left incomplete. Idempotent.

        Each pending entry is applied again to the stores that never confirmed it. A ``persist``
        entry is replayed without precomputed vectors, so its new texts are embedded with ``embed``.

        Returns:
            done: dict, how many ``persist`` and ``assert_relation`` entries were replayed
        """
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
        """
        Nearest content entries to a query vector.

        Args:
            vector: Sequence[float], the query embedding
            top_k: int, optional, how many entries to return (default 10)
            where: dict, optional, metadata values an entry must match exactly

        Returns:
            hits: list, dicts with ``id``, ``score`` (cosine similarity), ``text`` and ``meta``,
                best first
        """
        return self.content.query(vector, top_k=top_k, where=where)

    def graph_query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """
        Run a read-only Cypher query on the graph store.

        Writes go through the write intents (gated and journaled), never here: a query that uses a
        writing clause (``CREATE``, ``MERGE``, ``SET``, ``DELETE``, ``REMOVE``, ...) is refused, and
        Neo4j runs the query in a read transaction, which rejects any write it still contains.

        Args:
            cypher: str, the Cypher query
            params: dict, optional, the query parameters

        Returns:
            records: list, the query's result records

        Raises:
            GateError: if the query uses a writing clause
        """
        m = _WRITE_CLAUSE.search(_NOT_CODE.sub(" ", cypher))
        if m:
            raise GateError(f"graph_query is read-only; '{m.group(0).upper()}' writes. Use the write intents.")
        return self.graph.read(cypher, params)
