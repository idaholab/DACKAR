"""Shared fixtures for the knowledge-platform tests."""
import types

import pytest


def _real_chromadb():
    """True when the real chromadb is importable (not absent, and not the RCA tests' stand-in mock)."""
    try:
        import chromadb
    except ImportError:
        return False
    return isinstance(chromadb, types.ModuleType)


@pytest.fixture
def chromadb_required():
    """Skip the test when chromadb is not installed (for example the core-only pip job)."""
    if not _real_chromadb():
        pytest.skip("chromadb is not installed")
