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
    """Each id once, with its values in first-seen order: many records share one text, and one text
    can name several targets, so one call may carry the same id many times."""
    out: Dict[str, List[str]] = {}
    for i, v in zip(ids, values):
        vs = out.setdefault(i, [])
        if v not in vs:
            vs.append(v)
    return out


# ======================================================================================== graph
class InMemoryGraph:
    """Test stand-in for Neo4j with the same merge semantics as ``Py2Neo``'s batch upserts."""

    name = "graph"

    def __init__(self, primary_keys: Optional[Dict[str, str]] = None):
        self.pk = primary_keys or {}
        self.nodes: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.edges: Dict[tuple, Dict[str, Any]] = {}
        self.fail_next = 0                      # test hook: raise on the next N writes

    def _maybe_fail(self):
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("simulated graph failure")

    def upsert_nodes(self, label: str, rows: List[Dict[str, Any]]) -> int:
        self._maybe_fail()
        key = self.pk.get(label, "id")
        bucket = self.nodes.setdefault(label, {})
        for r in rows:
            bucket.setdefault(r[key], {}).update(r)
        return len(rows)

    def upsert_edges(self, rel: str, from_label: str, to_label: str, rows: List[Dict[str, Any]]) -> int:
        self._maybe_fail()
        for r in rows:
            self.edges[(rel, r["from"], r["to"])] = {"from_label": from_label, "to_label": to_label, **r.get("attrs", {})}
        return len(rows)

    def delete_edges_by_producer(self, rel: str, producer: str, keep: Iterable[tuple]) -> int:
        keep = set(keep)
        gone = [k for k, v in self.edges.items()
                if k[0] == rel and v.get("prov_producer") == producer and (k[1], k[2]) not in keep]
        for k in gone:
            del self.edges[k]
        return len(gone)

    def exists(self, label: str, ids: Sequence[str]) -> set:
        have = self.nodes.get(label, {})
        return {i for i in ids if i in have}

    def count(self, label: Optional[str] = None) -> int:
        if label:
            return len(self.nodes.get(label, {}))
        return sum(len(v) for v in self.nodes.values())

    def query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        raise NotImplementedError("graph_query needs Neo4j; the in-memory stand-in has no Cypher")


class Neo4jGraph:
    """Neo4j through DACKAR's ``Py2Neo`` wrapper (``upsert_nodes_batch`` / ``upsert_edges_batch``)."""

    name = "graph"

    def __init__(self, uri: str, user: str, password: str, database: Optional[str] = None,
                 primary_keys: Optional[Dict[str, str]] = None):
        from dackar.knowledge_graph.py2neo import Py2Neo
        self.client = Py2Neo(uri, user, password)
        self.db = database
        self.pk = primary_keys or {}

    def close(self):
        self.client.close()

    def apply_constraints(self, schema: Dict[str, Any]) -> int:
        from dackar.knowledge_graph.kg_schema_builder_workflow import generate_ddl_from_schema
        ddl = generate_ddl_from_schema(schema)
        for stmt in ddl:
            self.client.query(stmt, db=self.db)
        return len(ddl)

    def upsert_nodes(self, label: str, rows: List[Dict[str, Any]]) -> int:
        self.client.upsert_nodes_batch([{"label": label, "attrs": r} for r in rows], db=self.db,
                                       primary_keys=self.pk)
        return len(rows)

    def upsert_edges(self, rel: str, from_label: str, to_label: str, rows: List[Dict[str, Any]]) -> int:
        self.client.upsert_edges_batch(
            [{"from_label": from_label, "to_label": to_label, "type": rel, "from": r["from"], "to": r["to"],
              "attrs": r.get("attrs", {})} for r in rows], db=self.db, primary_keys=self.pk)
        return len(rows)

    def delete_edges_by_producer(self, rel: str, producer: str, keep: Iterable[tuple]) -> int:
        from dackar.knowledge_graph.py2neo import _safe_token
        rel = _safe_token(rel, "relationship type")
        keep = [{"f": f, "t": t} for f, t in keep]
        res = self.client.query(
            f"MATCH (a)-[r:`{rel}`]->(b) WHERE r.prov_producer = $p "
            "AND NOT {f: a.id, t: b.id} IN $keep DELETE r RETURN count(r) AS n",
            {"p": producer, "keep": keep}, db=self.db)
        return int(res[0]["n"]) if res else 0

    def exists(self, label: str, ids: Sequence[str]) -> set:
        from dackar.knowledge_graph.py2neo import _safe_token
        label = _safe_token(label, "label")
        key = _safe_token(self.pk.get(label, "id"), "primary key")
        res = self.client.query(f"MATCH (n:`{label}`) WHERE n.`{key}` IN $ids RETURN n.`{key}` AS id",
                                {"ids": list(ids)}, db=self.db)
        return {r["id"] for r in res}

    def count(self, label: Optional[str] = None) -> int:
        from dackar.knowledge_graph.py2neo import _safe_token
        q = f"MATCH (n:`{_safe_token(label, 'label')}`) RETURN count(n) AS n" if label else "MATCH (n) RETURN count(n) AS n"
        return int(self.client.query(q, db=self.db)[0]["n"])

    def query(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        return self.client.query(cypher, params or {}, db=self.db)


# ====================================================================================== content
class InMemoryContent:
    """Test stand-in for Chroma: ids, texts, metadata and vectors in dicts."""

    name = "content"

    def __init__(self):
        self.rows: Dict[str, Dict[str, Any]] = {}
        self.fail_next = 0

    def upsert(self, ids, texts, metadatas, embeddings) -> int:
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
        n = 0
        for i, vs in _group_refs(ids, values).items():
            if i in self.rows:
                meta = self.rows[i]["meta"]
                cur = [x for x in str(meta.get(key, "")).split("|") if x]
                meta[key] = "|".join(cur + [v for v in vs if v not in cur])
                n += 1
        return n

    def get(self, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {i: self.rows[i] for i in ids if i in self.rows}

    def count(self) -> int:
        return len(self.rows)

    def query(self, vector, top_k: int = 10, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        q = np.asarray(vector, dtype=float)
        hits = []
        for i, r in self.rows.items():
            if where and any(r["meta"].get(k) != v for k, v in where.items()):
                continue
            denom = (np.linalg.norm(q) * np.linalg.norm(r["vec"])) or 1.0
            hits.append({"id": i, "score": float(q @ r["vec"] / denom), "text": r["text"], "meta": r["meta"]})
        return sorted(hits, key=lambda h: -h["score"])[:top_k]


class ChromaContent:
    """Local persistent Chroma collection with precomputed embeddings (cosine space)."""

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

    def get(self, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """Entries by id, in batches: chromadb's store caps the ids in one query (SQLite variables)."""
        ids, out = list(ids), {}
        for s in range(0, len(ids), self.MAX_BATCH):
            got = self.col.get(ids=ids[s:s + self.MAX_BATCH], include=["documents", "metadatas"])
            out.update({i: {"text": d, "meta": m} for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])})
        return out

    def count(self) -> int:
        return self.col.count()

    def query(self, vector, top_k: int = 10, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        r = self.col.query(query_embeddings=[list(map(float, vector))], n_results=top_k, where=where or None,
                           include=["documents", "metadatas", "distances"])
        return [{"id": i, "score": 1.0 - d, "text": t, "meta": m}
                for i, t, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
