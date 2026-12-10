"""The envelope: provenance and confidence carried by every derived write.

Every value the platform derives (a link, a cluster, a name) records who wrote it, in which run,
how (by rule, by a model or by a person) and on what kind of evidence, so a consumer never gets a
bare confidence number without knowing what it means.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

ORIGINS = ("deterministic", "model", "human")

# Kinds of confidence a value can carry. A basis names what kind of confidence a value is, so a
# consumer never gets a bare float.
BASES = ("exact_id", "tag_shape", "rule_ner", "similarity", "model_asserted", "human_confirmed",
         "source_record")


@dataclass(frozen=True)
class Envelope:
    """
    Who wrote a derived value, in which run, how, and how sure.

    A rerun of the same producer replaces its earlier output (``assert_relations``).

    Args:
        producer: str, the method and its version that wrote the value, e.g. ``ner-tagshape-v1``
        run_id: str, the run that wrote it
        origin: str, how it was written: ``deterministic``, ``model`` or ``human`` (``ORIGINS``)
        basis: str, the kind of evidence behind it, one of ``BASES``
        confidence: float, optional, a confidence in [0, 1]; the basis says what it means

    Raises:
        ValueError: if the producer or run id is empty, the origin or basis is unknown, or the
            confidence is outside [0, 1]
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
        """
        Flat properties to store on a node or edge, prefixed so they never collide with data.

        Returns:
            props: dict, ``prov_<field>`` for every field that is set
        """
        d = {f"prov_{k}": v for k, v in asdict(self).items() if v is not None}
        return d


def ingest_envelope(run_id: str) -> Envelope:
    """
    Envelope for records persisted straight from a source file at ingest.

    Args:
        run_id: str, the ingest or load run

    Returns:
        envelope: Envelope, producer ``ingest-v1``, deterministic, basis ``source_record``
    """
    return Envelope(producer="ingest-v1", run_id=run_id, origin="deterministic", basis="source_record")
