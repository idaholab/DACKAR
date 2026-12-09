"""The envelope: provenance and confidence on every derived write (cross_project_analysis.md §5e)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

ORIGINS = ("deterministic", "model", "human")

# Confidence bases seen in the two analyses (plan, section 3b). A basis names what kind of
# confidence a value is, so a consumer never gets a bare float.
BASES = ("exact_id", "tag_shape", "rule_ner", "similarity", "model_asserted", "human_confirmed",
         "source_record")


@dataclass(frozen=True)
class Envelope:
    """Who wrote a derived value, in which run, how, and how sure.

    ``producer`` names the method and its version (``ner-tagshape-v1``). A rerun of the same producer
    replaces its earlier output (``assert_relation``). ``confidence`` is optional; ``basis`` is not.
    """
    producer: str
    run_id: str
    origin: str
    basis: str
    confidence: Optional[float] = None

    def __post_init__(self):
        if not self.producer or not self.run_id:
            raise ValueError("envelope needs a producer and a run_id")
        if self.origin not in ORIGINS:
            raise ValueError(f"origin must be one of {ORIGINS}, not {self.origin!r}")
        if self.basis not in BASES:
            raise ValueError(f"basis must be one of {BASES}, not {self.basis!r}")
        if self.confidence is not None and not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def as_props(self) -> Dict[str, Any]:
        """Flat properties stored on a node or edge (prefixed so they never collide with data)."""
        d = {f"prov_{k}": v for k, v in asdict(self).items() if v is not None}
        return d


def ingest_envelope(run_id: str) -> Envelope:
    """Envelope for records persisted straight from a source file at ingest."""
    return Envelope(producer="ingest-v1", run_id=run_id, origin="deterministic", basis="source_record")
