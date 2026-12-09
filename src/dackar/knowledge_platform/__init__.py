"""dackar.knowledge_platform — domain-agnostic ingest / store / reason substrate.

First increment: the **persistence seam** (read + write Protocols) and the
**validation gate**. Concrete stores from the merged RCA tree are the first
adapters; new stores and agents join behind these Protocols, not by surgery.

Kept import-light on purpose — only the Protocols and the gate are re-exported
here. The concrete stores (chroma, file artifact store) and the validator are
imported lazily where used, so ``import dackar.knowledge_platform`` does not drag
in chromadb / langchain / jsonschema.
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
