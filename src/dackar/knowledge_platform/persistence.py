"""Persistence seam — the platform-owned contract over all stores.

Four roles, each a ``Protocol``. The concrete stores already in the merged RCA
tree satisfy them as-is (see the seam tests); a new store (an LLM wiki, a
different vector DB) joins by satisfying the same ``Protocol``, never by
changing callers.

Call convention: pass ``top_k`` / ``filters`` and the artifact name / payload by
keyword. One known divergence on main — ``ProcessedEvidenceStoreAdapter.query``
makes ``top_k`` keyword-only and required, while ``InMemoryEvidenceStore.query``
gives it a positional default — is absorbed by always calling with keywords.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Protocol, runtime_checkable

JsonDict = Dict[str, Any]


@runtime_checkable
class Retriever(Protocol):
    """
    Read side: one query shape over any evidence / record store.
    """

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[JsonDict]:
        """
        Find the records that best match a text query.

        Args:
            query_text: str, the query text
            top_k: int, optional, how many records to return (default 10)
            filters: dict, optional, conditions on record fields

        Returns:
            records: list, the matching records as dicts
        """
        ...


@runtime_checkable
class RecordSink(Protocol):
    """
    Write side for chunk / record stores (chroma): batch upsert, returns a count.
    """

    def upsert_records(
        self,
        records: Iterable[JsonDict],
        *,
        doc_type: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> int:
        """
        Insert or update a batch of records.

        Args:
            records: Iterable[dict], the records to write
            doc_type: str, optional, the document type of the records
            collection_name: str, optional, the collection to write to

        Returns:
            n: int, how many records were written
        """
        ...


@runtime_checkable
class ArtifactSink(Protocol):
    """
    Write side for run artifacts (files / object store): returns a storage key.
    """

    def save(self, run_id: str, artifact_name: str, payload: JsonDict) -> str:
        """
        Save one artifact.

        Args:
            run_id: str, the run the artifact belongs to
            artifact_name: str, the artifact type, e.g. its schema name
            payload: dict, the artifact

        Returns:
            key: str, where the artifact was stored
        """
        ...

    def save_list(self, run_id: str, artifact_name: str, payload: List[JsonDict]) -> str:
        """
        Save an artifact that is a list of items.

        Args:
            run_id: str, the run the artifact belongs to
            artifact_name: str, the artifact type, e.g. its schema name
            payload: list, the artifact's items, one dict each

        Returns:
            key: str, where the artifact was stored
        """
        ...


@runtime_checkable
class GraphSink(Protocol):
    """
    Write side for the KG — **contract only** in this increment.

    The concrete graph-write surface lives in ``dackar.knowledge_graph``
    (``kg_ingest_neo4j_workflow``, ``py2neo``), a separate package under names
    that do not yet match this shape. No adapter is shipped until that surface
    is confirmed; declaring the Protocol pins the intended shape.
    """

    def upsert_nodes(self, nodes: Iterable[JsonDict]) -> int:
        """
        Insert or update a batch of nodes.

        Args:
            nodes: Iterable[dict], the nodes to write

        Returns:
            n: int, how many nodes were written
        """
        ...

    def upsert_edges_batch(self, edges: Iterable[JsonDict]) -> int:
        """
        Insert or update a batch of edges.

        Args:
            edges: Iterable[dict], the edges to write

        Returns:
            n: int, how many edges were written
        """
        ...
