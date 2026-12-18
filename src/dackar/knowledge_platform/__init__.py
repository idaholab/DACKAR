"""dackar.knowledge_platform: turn plant records into connected, traceable knowledge.

The package has four parts:

* ``protocol``: the access protocol. Every write goes through one gate (checked
  against the knowledge-graph schemas) and one journal that applies it to both
  stores, the graph (Neo4j) and the content store (Chroma), so they stay in step.
  Reads are ``retrieve`` (vector search) and the read-only ``graph_query``.
* ``pipeline``: the plant-dashboard workflow (check, ingest, load, analyze,
  present), run with ``python -m dackar.knowledge_platform.pipeline.run``.
* ``panels``: the dashboard panels built from a run's findings.
* ``nlp``: entity recognition and stated-cause extraction used by the methods.

Only the early storage interfaces (``persistence``) and the artifact gate
(``validation``) are re-exported here. Everything else is imported from its
subpackage, so ``import dackar.knowledge_platform`` stays light and does not pull
in chromadb, langchain or jsonschema.
"""
from .persistence import ArtifactSink, GraphSink, RecordSink, Retriever
from .validation import (
    ArtifactValidationError,
    GatedArtifactSink,
    ValidationGate,
    default_validator,
)

__all__ = [
    "Retriever",
    "RecordSink",
    "ArtifactSink",
    "GraphSink",
    "ValidationGate",
    "GatedArtifactSink",
    "ArtifactValidationError",
    "default_validator",
]
