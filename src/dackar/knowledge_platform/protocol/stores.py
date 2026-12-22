"""Store adapters behind the protocol: a graph store and a content store, each with a real and an
in-memory implementation.

The protocol (``intents.py``) is the only caller. It hands each adapter batches that are already
gated and enveloped; adapters only apply them, idempotently:

- graph: ``upsert_nodes(label, rows)``, ``upsert_edges(rel, from_label, to_label, rows)``,
  ``delete_edges_by_producer(rel, producer, keep)``, ``exists(label, ids)``, ``query(cypher, params)``;
- content: ``upsert(ids, texts, metadatas, embeddings)``, ``add_refs(ids, key, values)``,
  ``get(ids)``, ``query(vector, top_k, where)``, ``count()``.

Neo4j goes through DACKAR's ``Py2Neo`` (its batch upserts). Chroma is used directly through
``chromadb`` with **precomputed** embeddings: DACKAR's ``ChromaRecordStore`` embeds on every upsert
and keeps an in-memory BM25 copy of everything, which does not scale to 390,000 log texts.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def _group_refs(ids: Sequence[str], values: Sequence[str]) -> Dict[str, List[str]]:
    """
    Group reference values by id: each id once, with its distinct values in first-seen order.

    Many records share one text, and one text can name several targets, so one call may carry the
    same id many times.

    Args:
        ids: Sequence[str], the content entry ids, one per value
        values: Sequence[str], the reference values, paired with ``ids`` by position

    Returns:
        grouped: dict, id to the list of its distinct values
    """
    out: Dict[str, List[str]] = {}
    for i, v in zip(ids, values):
        vs = out.setdefault(i, [])
        if v not in vs:
            vs.append(v)
    return out


# ======================================================================================== graph
class InMemoryGraph:
    """
    Test stand-in for Neo4j with the same merge semantics as ``Py2Neo``'s batch upserts.

    Nodes are kept as ``{label: {primary_key_value: properties}}`` and edges as
    ``{(relation, from_id, to_id): properties}``. Set ``fail_next`` to N to make the next N writes
    raise.

    Args:
        primary_keys: Dict[str, str], optional, node type to its primary key property (default
            ``id`` for every type)
    """

    name = "graph"

    def __init__(self, primary_keys: Optional[Dict[str, str]] = None):
        self.pk = primary_keys or {}
        self.nodes: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.edges: Dict[tuple, Dict[str, Any]] = {}
        self.fail_next = 0                      # test hook: raise on the next N writes

    def _maybe_fail(self):
        """
        Simulate a store failure while ``fail_next`` is above zero, counting it down.

        Raises:
            ConnectionError: if ``fail_next`` is above zero
        """
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("simulated graph failure")

    def upsert_nodes(self, label: str, rows: List[Dict[str, Any]]) -> int:
        """
        Merge nodes by primary key: new properties overwrite, others are kept.

        Args:
            label: str, the node type
            rows: list, the nodes, one property dict each

        Returns:
            n: int, how many rows were given
        """
        self._maybe_fail()
        key = self.pk.get(label, "id")
        bucket = self.nodes.setdefault(label, {})
        for r in rows:
            bucket.setdefault(r[key], {}).update(r)
        return len(rows)

    def upsert_edges(self, rel: str, from_label: str, to_label: str, rows: List[Dict[str, Any]]) -> int:
        """
        Write edges, one per ``(rel, from, to)``; a repeated edge replaces its properties.

        Args:
            rel: str, the relation type
            from_label: str, the node type of the sources
            to_label: str, the node type of the targets
            rows: list, dicts with ``from``, ``to`` and optional ``attrs``

        Returns:
            n: int, how many rows were given
        """
        self._maybe_fail()
        for r in rows:
            self.edges[(rel, r["from"], r["to"])] = {"from_label": from_label, "to_label": to_label, **r.get("attrs", {})}
        return len(rows)

    def delete_edges_by_producer(self, rel: str, producer: str, keep: Iterable[tuple]) -> int:
        """
        Delete the edges of a relation written by a producer, except the ones to keep.

        Args:
            rel: str, the relation type
            producer: str, the producer whose edges are deleted (``prov_producer``)
            keep: Iterable[tuple], ``(from_id, to_id)`` pairs to keep

        Returns:
            n: int, how many edges were deleted
        """
        keep = set(keep)
        gone = [k for k, v in self.edges.items()
                if k[0] == rel and v.get("prov_producer") == producer and (k[1], k[2]) not in keep]
        for k in gone:
            del self.edges[k]
        return len(gone)

    def stale_sources(self, rel: str, producer: str, keep: Iterable[tuple], from_label: str,
                      field: str) -> List[Any]:
        """
        The ``field`` values on the sources of the edges ``delete_edges_by_producer`` would delete.

        Args:
            rel: str, the relation type
            producer: str, the producer whose edges would be deleted (``prov_producer``)
            keep: Iterable[tuple], ``(from_id, to_id)`` pairs that would be kept
            from_label: str, the node type of the sources
            field: str, the source property to return, e.g. ``text_hash``

        Returns:
            values: list, the distinct non-empty values, sorted
        """
        keep = set(keep)
        nodes = self.nodes.get(from_label, {})
        vals = {nodes.get(k[1], {}).get(field) for k, v in self.edges.items()
                if k[0] == rel and v.get("prov_producer") == producer and (k[1], k[2]) not in keep}
        return sorted(v for v in vals if v)

    def targets_by_source(self, rel: str, from_label: str, field: str,
                          values: Sequence[Any]) -> Dict[Any, List[str]]:
        """
        The targets of a relation, grouped by a property of the sources.

        Args:
            rel: str, the relation type
            from_label: str, the node type of the sources
            field: str, the source property to group by, e.g. ``text_hash``
            values: Sequence, the property values to look up

        Returns:
            targets: dict, value to the sorted target ids of the edges whose source has that value
                (values with no edge are absent)
        """
        want, nodes, out = set(values), self.nodes.get(from_label, {}), {}
        for (r, f, t) in self.edges:
            if r == rel:
                v = nodes.get(f, {}).get(field)
                if v in want:
                    out.setdefault(v, set()).add(t)
        return {v: sorted(ts) for v, ts in out.items()}

    def exists(self, label: str, ids: Sequence[str]) -> set:
        """
        The ids that already exist as nodes of a type.

        Args:
            label: str, the node type
            ids: Sequence[str], the primary key values to look up

        Returns:
            found: set, the ids that exist
        """
        have = self.nodes.get(label, {})
        return {i for i in ids if i in have}

    def count(self, label: Optional[str] = None) -> int:
        """
        Count nodes.

        Args:
            label: str, optional, count only this node type (default: all nodes)

        Returns:
            n: int, the number of nodes
        """
        if label:
            return len(self.nodes.get(label, {}))
        return sum(len(v) for v in self.nodes.values())

    def query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """
        Not available: the in-memory stand-in has no Cypher.

        Args:
            cypher: str, the Cypher query
            params: dict, optional, the query parameters

        Raises:
            NotImplementedError: always
        """
        raise NotImplementedError("graph_query needs Neo4j; the in-memory stand-in has no Cypher")

    def read(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """
        Not available: the in-memory stand-in has no Cypher.

        Args:
            cypher: str, the Cypher query
            params: dict, optional, the query parameters

        Raises:
            NotImplementedError: always
        """
        raise NotImplementedError("graph_query needs Neo4j; the in-memory stand-in has no Cypher")


class Neo4jGraph:
    """
    Neo4j through DACKAR's ``Py2Neo`` wrapper (``upsert_nodes_batch`` / ``upsert_edges_batch``).

    Args:
        uri: str, the Neo4j connection URI
        user: str, the user name
        password: str, the password
        database: str, optional, the database to use (default: the server's default database)
        primary_keys: Dict[str, str], optional, node type to its primary key property (default
            ``id`` for every type)
    """

    name = "graph"

    def __init__(self, uri: str, user: str, password: str, database: Optional[str] = None,
                 primary_keys: Optional[Dict[str, str]] = None):
        from dackar.knowledge_graph.py2neo import Py2Neo
        self.client = Py2Neo(uri, user, password)
        self.db = database
        self._auth = (uri, user, password)      # for the read-only driver, opened on first read
        self._reader = None
        self.pk = primary_keys or {}

    def close(self):
        """
        Close the connection to Neo4j.
        """
        self.client.close()
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def apply_constraints(self, schema: Dict[str, Any]) -> int:
        """
        Create the schema's constraints and indexes in Neo4j.

        Args:
            schema: dict, a merged schema

        Returns:
            n: int, how many DDL statements were run
        """
        from dackar.knowledge_graph.kg_schema_builder_workflow import generate_ddl_from_schema
        ddl = generate_ddl_from_schema(schema)
        for stmt in ddl:
            self.client.query(stmt, db=self.db)
        return len(ddl)

    def upsert_nodes(self, label: str, rows: List[Dict[str, Any]]) -> int:
        """
        Merge nodes by primary key with one batch upsert.

        Args:
            label: str, the node type
            rows: list, the nodes, one property dict each

        Returns:
            n: int, how many rows were given
        """
        self.client.upsert_nodes_batch([{"label": label, "attrs": r} for r in rows], db=self.db,
                                       primary_keys=self.pk)
        return len(rows)

    def upsert_edges(self, rel: str, from_label: str, to_label: str, rows: List[Dict[str, Any]]) -> int:
        """
        Merge edges with one batch upsert, matching endpoints by primary key.

        Args:
            rel: str, the relation type
            from_label: str, the node type of the sources
            to_label: str, the node type of the targets
            rows: list, dicts with ``from``, ``to`` and optional ``attrs``

        Returns:
            n: int, how many rows were given
        """
        self.client.upsert_edges_batch(
            [{"from_label": from_label, "to_label": to_label, "type": rel, "from": r["from"], "to": r["to"],
              "attrs": r.get("attrs", {})} for r in rows], db=self.db, primary_keys=self.pk)
        return len(rows)

    def delete_edges_by_producer(self, rel: str, producer: str, keep: Iterable[tuple]) -> int:
        """
        Delete the edges of a relation written by a producer, except the ones to keep.

        The pairs to keep are matched on the endpoints' ``id`` property.

        Args:
            rel: str, the relation type
            producer: str, the producer whose edges are deleted (``prov_producer``)
            keep: Iterable[tuple], ``(from_id, to_id)`` pairs to keep

        Returns:
            n: int, how many edges were deleted
        """
        from dackar.knowledge_graph.py2neo import _safe_token
        rel = _safe_token(rel, "relationship type")
        keep = [{"f": f, "t": t} for f, t in keep]
        res = self.client.query(
            f"MATCH (a)-[r:`{rel}`]->(b) WHERE r.prov_producer = $p "
            "AND NOT {f: a.id, t: b.id} IN $keep DELETE r RETURN count(r) AS n",
            {"p": producer, "keep": keep}, db=self.db)
        return int(res[0]["n"]) if res else 0

    def stale_sources(self, rel: str, producer: str, keep: Iterable[tuple], from_label: str,
                      field: str) -> List[Any]:
        """
        The ``field`` values on the sources of the edges ``delete_edges_by_producer`` would delete.

        Args:
            rel: str, the relation type
            producer: str, the producer whose edges would be deleted (``prov_producer``)
            keep: Iterable[tuple], ``(from_id, to_id)`` pairs that would be kept
            from_label: str, the node type of the sources
            field: str, the source property to return, e.g. ``text_hash``

        Returns:
            values: list, the distinct non-empty values, sorted
        """
        from dackar.knowledge_graph.py2neo import _safe_token
        rel = _safe_token(rel, "relationship type")
        lab = _safe_token(from_label, "label")
        fld = _safe_token(field, "property")
        keep = [{"f": f, "t": t} for f, t in keep]
        res = self.client.query(
            f"MATCH (a:`{lab}`)-[r:`{rel}`]->(b) WHERE r.prov_producer = $p "
            f"AND NOT {{f: a.id, t: b.id}} IN $keep AND a.`{fld}` IS NOT NULL "
            f"RETURN DISTINCT a.`{fld}` AS v",
            {"p": producer, "keep": keep}, db=self.db)
        return sorted(r["v"] for r in res)

    def targets_by_source(self, rel: str, from_label: str, field: str,
                          values: Sequence[Any]) -> Dict[Any, List[str]]:
        """
        The targets of a relation, grouped by a property of the sources.

        Args:
            rel: str, the relation type
            from_label: str, the node type of the sources
            field: str, the source property to group by, e.g. ``text_hash``
            values: Sequence, the property values to look up

        Returns:
            targets: dict, value to the sorted target ids of the edges whose source has that value
                (values with no edge are absent)
        """
        from dackar.knowledge_graph.py2neo import _safe_token
        rel = _safe_token(rel, "relationship type")
        lab = _safe_token(from_label, "label")
        fld = _safe_token(field, "property")
        res = self.client.query(
            f"MATCH (a:`{lab}`)-[:`{rel}`]->(b) WHERE a.`{fld}` IN $vals "
            f"RETURN a.`{fld}` AS v, collect(DISTINCT b.id) AS ts",
            {"vals": list(values)}, db=self.db)
        return {r["v"]: sorted(r["ts"]) for r in res}

    def exists(self, label: str, ids: Sequence[str]) -> set:
        """
        The ids that already exist as nodes of a type.

        Args:
            label: str, the node type
            ids: Sequence[str], the primary key values to look up

        Returns:
            found: set, the ids that exist
        """
        from dackar.knowledge_graph.py2neo import _safe_token
        label = _safe_token(label, "label")
        key = _safe_token(self.pk.get(label, "id"), "primary key")
        res = self.client.query(f"MATCH (n:`{label}`) WHERE n.`{key}` IN $ids RETURN n.`{key}` AS id",
                                {"ids": list(ids)}, db=self.db)
        return {r["id"] for r in res}

    def count(self, label: Optional[str] = None) -> int:
        """
        Count nodes.

        Args:
            label: str, optional, count only this node type (default: all nodes)

        Returns:
            n: int, the number of nodes
        """
        from dackar.knowledge_graph.py2neo import _safe_token
        q = f"MATCH (n:`{_safe_token(label, 'label')}`) RETURN count(n) AS n" if label else "MATCH (n) RETURN count(n) AS n"
        return int(self.client.query(q, db=self.db)[0]["n"])

    def query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """
        Run a Cypher query.

        Args:
            cypher: str, the Cypher query
            params: dict, optional, the query parameters

        Returns:
            records: list, the query's result records
        """
        return self.client.query(cypher, params or {}, db=self.db)

    def read(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """
        Run a read-only Cypher query.

        The query runs in a READ transaction on its own driver, so Neo4j itself rejects any write
        in it. Writes go through the platform's write intents (gated and journaled), never here.

        Args:
            cypher: str, the Cypher query
            params: dict, optional, the query parameters

        Returns:
            records: list, the query's result records
        """
        if self._reader is None:
            from neo4j import GraphDatabase
            uri, user, password = self._auth
            self._reader = GraphDatabase.driver(uri, auth=(user, password))
        from neo4j import READ_ACCESS
        with self._reader.session(database=self.db, default_access_mode=READ_ACCESS) as session:
            return session.execute_read(lambda tx: list(tx.run(cypher, params or {})))


# ====================================================================================== content
class InMemoryContent:
    """
    Test stand-in for Chroma: ids, texts, metadata and vectors in dicts.

    Entries are kept as ``{id: {"text", "meta", "vec"}}``. Set ``fail_next`` to N to make the next
    N upserts raise.
    """

    name = "content"

    def __init__(self):
        self.rows: Dict[str, Dict[str, Any]] = {}
        self.fail_next = 0

    def upsert(self, ids, texts, metadatas, embeddings) -> int:
        """
        Write entries; reference fields (``ref_*``) already on an entry survive a re-upsert.

        Args:
            ids: Sequence[str], the entry ids (text hashes)
            texts: Sequence[str], the texts
            metadatas: Sequence[dict], the metadata of each entry
            embeddings: Sequence[Sequence[float]], the vector of each entry

        Returns:
            n: int, how many entries were written

        Raises:
            ValueError: if an id appears twice in one call
            ConnectionError: if ``fail_next`` is above zero (simulated failure)
        """
        ids = list(ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in one upsert (Chroma rejects these too)")
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("simulated content failure")
        for i, t, m, e in zip(ids, texts, metadatas, embeddings):
            prev = self.rows.get(i, {}).get("meta", {})
            refs = {k: v for k, v in prev.items() if k.startswith("ref_")}   # refs survive a re-upsert
            self.rows[i] = {"text": t, "meta": {**m, **refs}, "vec": np.asarray(e, dtype=float)}
        return len(ids)

    def add_refs(self, ids: Sequence[str], key: str, values: Sequence[str]) -> int:
        """
        Add reference values to entries' metadata field ``key``, kept as a ``|``-joined string.

        Values already in the field are not added again. Ids with no entry are skipped.

        Args:
            ids: Sequence[str], the entry ids, one per value
            key: str, the metadata field, e.g. ``ref_<relation>``
            values: Sequence[str], the values to add, paired with ``ids`` by position

        Returns:
            n: int, how many distinct ids had an entry
        """
        n = 0
        for i, vs in _group_refs(ids, values).items():
            if i in self.rows:
                meta = self.rows[i]["meta"]
                cur = [x for x in str(meta.get(key, "")).split("|") if x]
                meta[key] = "|".join(cur + [v for v in vs if v not in cur])
                n += 1
        return n

    def retain_refs(self, ids: Sequence[str], key: str, keep: Dict[str, Sequence[str]]) -> int:
        """
        Keep only the reference values still backed by the graph in entries' field ``key``.

        Values are dropped, never added, and the remaining ones keep their order. An entry with
        nothing left gets an empty field. Ids with no entry are skipped.

        Args:
            ids: Sequence[str], the entry ids to check
            key: str, the metadata field, e.g. ``ref_<relation>``
            keep: Dict[str, Sequence[str]], entry id to the values that stay (missing: none stay)

        Returns:
            n: int, how many entries changed
        """
        n = 0
        for i in ids:
            if i in self.rows:
                meta = self.rows[i]["meta"]
                cur = [x for x in str(meta.get(key, "")).split("|") if x]
                stay = set(keep.get(i, ()))
                new = [x for x in cur if x in stay]
                if new != cur:
                    meta[key] = "|".join(new)
                    n += 1
        return n

    def get(self, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """
        Entries by id.

        Args:
            ids: Sequence[str], the entry ids

        Returns:
            entries: dict, id to its entry (``text``, ``meta``, ``vec``) for the ids that exist
        """
        return {i: self.rows[i] for i in ids if i in self.rows}

    def count(self) -> int:
        """
        Count entries.

        Returns:
            n: int, the number of entries
        """
        return len(self.rows)

    def query(self, vector, top_k: int = 10, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Nearest entries to a query vector by cosine similarity.

        Args:
            vector: Sequence[float], the query embedding
            top_k: int, optional, how many entries to return (default 10)
            where: dict, optional, metadata values an entry must match exactly

        Returns:
            hits: list, dicts with ``id``, ``score`` (cosine similarity), ``text`` and ``meta``,
                best first
        """
        q = np.asarray(vector, dtype=float)
        hits = []
        for i, r in self.rows.items():
            if where and any(r["meta"].get(k) != v for k, v in where.items()):
                continue
            denom = (np.linalg.norm(q) * np.linalg.norm(r["vec"])) or 1.0
            hits.append({"id": i, "score": float(q @ r["vec"] / denom), "text": r["text"], "meta": r["meta"]})
        return sorted(hits, key=lambda h: -h["score"])[:top_k]


class ChromaContent:
    """
    Local persistent Chroma collection with precomputed embeddings (cosine space).

    The collection is created when missing. When ``embed_model`` is given it is recorded in the
    collection's metadata, so a later run with another model is refused.

    Args:
        path: str, the folder of the persistent Chroma store
        collection: str, the collection name
        embed_model: str, optional, the name of the embedding model the vectors come from

    Raises:
        ValueError: if the collection already holds vectors from a different embedding model
    """

    name = "content"
    MAX_BATCH = 5000                     # under chromadb's own batch limit

    def __init__(self, path: str, collection: str, embed_model: Optional[str] = None):
        import chromadb
        self.client = chromadb.PersistentClient(path=path)
        # cosine is set in the collection's fixed configuration at creation; metadata only carries the
        # embedding model (chromadb's modify() replaces metadata, so never keep settings there)
        self.col = self.client.get_or_create_collection(
            collection, configuration={"hnsw": {"space": "cosine"}},
            metadata={"embed_model": embed_model} if embed_model else None)
        have = (self.col.metadata or {}).get("embed_model")
        if embed_model and have and have != embed_model:
            # vectors from two models in one collection would compare meaningless numbers
            raise ValueError(f"collection '{collection}' holds {have} vectors, not {embed_model}")
        if embed_model and not have:
            self.col.modify(metadata={**(self.col.metadata or {}), "embed_model": embed_model})

    def upsert(self, ids, texts, metadatas, embeddings) -> int:
        """
        Write entries in batches of ``MAX_BATCH``; reference fields (``ref_*``) already on an entry
        survive a re-upsert.

        Args:
            ids: Sequence[str], the entry ids (text hashes)
            texts: Sequence[str], the texts
            metadatas: Sequence[dict], the metadata of each entry
            embeddings: Sequence[Sequence[float]], the vector of each entry

        Returns:
            n: int, how many entries were written
        """
        ids = list(ids)
        if not ids:
            return 0
        existing = self.col.get(ids=ids, include=["metadatas"])
        refs = {i: {k: v for k, v in (m or {}).items() if k.startswith("ref_")}
                for i, m in zip(existing["ids"], existing["metadatas"])}
        metas = [{**m, **refs.get(i, {})} for i, m in zip(ids, metadatas)]
        for s in range(0, len(ids), self.MAX_BATCH):
            sl = slice(s, s + self.MAX_BATCH)
            self.col.upsert(ids=ids[sl], documents=list(texts)[sl], metadatas=metas[sl],
                            embeddings=[list(map(float, e)) for e in list(embeddings)[sl]])
        return len(ids)

    def add_refs(self, ids: Sequence[str], key: str, values: Sequence[str]) -> int:
        """
        Add reference values to entries' metadata field ``key``, kept as a ``|``-joined string.

        Values already in the field are not added again, and only entries that gain a value are
        updated. Ids with no entry are skipped. Reads and updates go in batches of ``MAX_BATCH``.

        Args:
            ids: Sequence[str], the entry ids, one per value
            key: str, the metadata field, e.g. ``ref_<relation>``
            values: Sequence[str], the values to add, paired with ``ids`` by position

        Returns:
            n: int, how many distinct ids had an entry
        """
        grouped = _group_refs(ids, values)
        uniq = list(grouped)
        by_id: Dict[str, Any] = {}
        for s in range(0, len(uniq), self.MAX_BATCH):
            got = self.col.get(ids=uniq[s:s + self.MAX_BATCH], include=["metadatas"])
            by_id.update(zip(got["ids"], got["metadatas"]))
        new_ids, new_meta = [], []
        for i, vs in grouped.items():
            if i not in by_id:
                continue
            meta = dict(by_id[i] or {})
            cur = [x for x in str(meta.get(key, "")).split("|") if x]
            add = [v for v in vs if v not in cur]
            if add:
                meta[key] = "|".join(cur + add)
                new_ids.append(i)
                new_meta.append(meta)
        for s in range(0, len(new_ids), self.MAX_BATCH):
            self.col.update(ids=new_ids[s:s + self.MAX_BATCH], metadatas=new_meta[s:s + self.MAX_BATCH])
        return len(by_id)

    def retain_refs(self, ids: Sequence[str], key: str, keep: Dict[str, Sequence[str]]) -> int:
        """
        Keep only the reference values still backed by the graph in entries' field ``key``.

        Values are dropped, never added, and the remaining ones keep their order. An entry with
        nothing left gets an empty field. Ids with no entry are skipped, and only entries that
        change are updated. Reads and updates go in batches of ``MAX_BATCH``.

        Args:
            ids: Sequence[str], the entry ids to check
            key: str, the metadata field, e.g. ``ref_<relation>``
            keep: Dict[str, Sequence[str]], entry id to the values that stay (missing: none stay)

        Returns:
            n: int, how many entries changed
        """
        uniq = list(dict.fromkeys(ids))
        by_id: Dict[str, Any] = {}
        for s in range(0, len(uniq), self.MAX_BATCH):
            got = self.col.get(ids=uniq[s:s + self.MAX_BATCH], include=["metadatas"])
            by_id.update(zip(got["ids"], got["metadatas"]))
        new_ids, new_meta = [], []
        for i, m in by_id.items():
            meta = dict(m or {})
            cur = [x for x in str(meta.get(key, "")).split("|") if x]
            stay = set(keep.get(i, ()))
            new = [x for x in cur if x in stay]
            if new != cur:
                meta[key] = "|".join(new)
                new_ids.append(i)
                new_meta.append(meta)
        for s in range(0, len(new_ids), self.MAX_BATCH):
            self.col.update(ids=new_ids[s:s + self.MAX_BATCH], metadatas=new_meta[s:s + self.MAX_BATCH])
        return len(new_ids)

    def get(self, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """
        Entries by id, in batches: chromadb's store caps the ids in one query (SQLite variables).

        Args:
            ids: Sequence[str], the entry ids

        Returns:
            entries: dict, id to its entry (``text``, ``meta``) for the ids that exist
        """
        ids, out = list(ids), {}
        for s in range(0, len(ids), self.MAX_BATCH):
            got = self.col.get(ids=ids[s:s + self.MAX_BATCH], include=["documents", "metadatas"])
            out.update({i: {"text": d, "meta": m} for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])})
        return out

    def count(self) -> int:
        """
        Count entries.

        Returns:
            n: int, the number of entries in the collection
        """
        return self.col.count()

    def query(self, vector, top_k: int = 10, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Nearest entries to a query vector.

        Args:
            vector: Sequence[float], the query embedding
            top_k: int, optional, how many entries to return (default 10)
            where: dict, optional, a Chroma metadata filter

        Returns:
            hits: list, dicts with ``id``, ``score`` (1 minus the cosine distance), ``text`` and
                ``meta``, best first
        """
        r = self.col.query(query_embeddings=[list(map(float, vector))], n_results=top_k, where=where or None,
                           include=["documents", "metadatas", "distances"])
        return [{"id": i, "score": 1.0 - d, "text": t, "meta": m}
                for i, t, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
