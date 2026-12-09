"""Seam smoke tests.

Two claims:
  1. The stores already merged in the RCA tree satisfy the platform Protocols
     (so the seam is a formalization, not a rewrite).
  2. The validation gate blocks an invalid artifact *before* any sink is touched.

Claim 1 tests ``importorskip`` the heavy store modules (chroma / langchain), so
they skip cleanly in a minimal env. Claim 2 uses a stand-in validator and a spy
sink, so it runs anywhere.
"""
from __future__ import annotations

import pytest

from dackar.knowledge_platform import (
    ArtifactSink,
    ArtifactValidationError,
    GatedArtifactSink,
    RecordSink,
    Retriever,
    ValidationGate,
)


def _issubclass_safe(cls, proto) -> bool:
    try:
        return issubclass(cls, proto)
    except TypeError:
        return False


# --- claim 1: merged impls satisfy the seam Protocols -----------------------

def test_inmemory_evidence_store_is_a_retriever():
    es = pytest.importorskip("dackar.RCA.orchestrators.evidence_retriever")
    assert isinstance(es.InMemoryEvidenceStore(), Retriever)


def test_processed_evidence_adapter_exposes_query():
    mod = pytest.importorskip("dackar.RCA.storage.processed_evidence_store_adapter")
    # Satisfies Retriever by method presence; note its top_k is keyword-only +
    # required, so callers pass top_k by keyword (see persistence.py).
    assert _issubclass_safe(mod.ProcessedEvidenceStoreAdapter, Retriever)


def test_chroma_record_store_is_a_record_sink():
    mod = pytest.importorskip("dackar.RCA.storage.chroma_store")
    assert _issubclass_safe(mod.ChromaRecordStore, RecordSink)


def test_file_artifact_store_is_an_artifact_sink(tmp_path):
    mod = pytest.importorskip("dackar.RCA.orchestrators.artifact_store")
    assert isinstance(mod.FileArtifactStore(root_dir=tmp_path), ArtifactSink)


# --- claim 2: the gate raises before persisting -----------------------------

class _SpySink:
    """Minimal ArtifactSink that records what it was asked to persist."""

    def __init__(self):
        self.saved = []

    def save(self, run_id, artifact_name, payload):
        self.saved.append((run_id, artifact_name, payload))
        return "key"

    def save_list(self, run_id, artifact_name, payload):
        self.saved.append((run_id, artifact_name, payload))
        return "key"


class _RejectingValidator:
    """Stand-in validator: a payload is valid only if it carries a ``doc_id``."""

    def validate_artifact(self, artifact_type, payload):
        from types import SimpleNamespace

        ok = isinstance(payload, dict) and "doc_id" in payload
        return SimpleNamespace(ok=ok, errors=[] if ok else ["doc_id required"])


def test_gate_blocks_invalid_before_persist():
    spy = _SpySink()
    gated = GatedArtifactSink(spy, ValidationGate(validator=_RejectingValidator()))
    with pytest.raises(ArtifactValidationError):
        gated.save("run1", "document", {"title": "no id"})
    assert spy.saved == []  # sink never reached


def test_gate_allows_valid_then_persists():
    spy = _SpySink()
    gated = GatedArtifactSink(spy, ValidationGate(validator=_RejectingValidator()))
    key = gated.save("run1", "document", {"doc_id": "cmms:CR:2024-0047"})
    assert key == "key"
    assert len(spy.saved) == 1
