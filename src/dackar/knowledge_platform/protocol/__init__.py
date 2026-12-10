"""The knowledge platform's access protocol, minimal form.

Every write goes through one gate and a journal to both stores (a graph store and a content
store); see ``intents.py`` for the write intents and reads, ``envelope.py`` for the provenance each
derived write carries, and ``stores.py`` for the store adapters.
"""
from .envelope import Envelope, ingest_envelope
from .intents import GateError, Platform, load_schema

__all__ = ["Envelope", "GateError", "Platform", "ingest_envelope", "load_schema"]
