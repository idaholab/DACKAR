"""Validation gate — every artifact passes schema validation before it persists.

Wraps the merged ``RCAArtifactValidator`` (one Draft-7 schema per artifact type
in ``dackar.RCA.schemas``). The validator *reports*; the gate is what *raises*,
so a schema-invalid artifact cannot reach a sink.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

JsonDict = Dict[str, Any]


class ArtifactValidationError(ValueError):
    """Raised when an artifact fails schema validation at the gate."""

    def __init__(self, artifact_name: str, report: Any):
        self.artifact_name = artifact_name
        self.report = report
        errors = _report_errors(report)
        detail = "; ".join(errors) if errors else "schema validation failed"
        super().__init__(f"{artifact_name}: {detail}")


def _report_ok(report: Any) -> bool:
    """True when a validator report has no error-severity findings.

    Tolerates both report flavours the ``SchemaValidator`` protocol allows: a
    ``ValidationReport`` (``.ok``) and the legacy ``dict`` of ``NoOpSchemaValidator``.
    """
    if report is None:
        return True
    if hasattr(report, "ok"):
        return bool(report.ok)
    if isinstance(report, dict):
        return bool(report.get("ok", True))
    return True


def _report_errors(report: Any) -> List[str]:
    """Best-effort error messages from either report flavour, for the exception text."""
    if report is None:
        return []
    issues = getattr(report, "errors", None)
    if issues is not None:
        return [str(getattr(i, "message", i)) for i in issues]
    if isinstance(report, dict):
        return [str(i) for i in report.get("issues", [])]
    return []


def default_validator(mode: str = "compat"):
    """Build an ``RCAArtifactValidator`` over the bundled RCA artifact schemas.

    Imported lazily so ``import dackar.knowledge_platform`` stays dependency-light.
    """
    import dackar.RCA as _rca
    from dackar.RCA.validation.schema_validator import RCAArtifactValidator

    schema_dir = Path(_rca.__file__).parent / "schemas"
    return RCAArtifactValidator(schema_dir=schema_dir, mode=mode)


class ValidationGate:
    """Validate-then-raise front door for artifact persistence.

    ``validator`` is injected (any object exposing
    ``validate_artifact(name, payload) -> report``); when omitted,
    :func:`default_validator` is used.
    """

    def __init__(self, validator: Optional[Any] = None):
        self._validator = validator or default_validator()

    def validate(self, artifact_name: str, payload: JsonDict) -> None:
        """Raise :class:`ArtifactValidationError` if *payload* is not schema-valid."""
        report = self._validator.validate_artifact(artifact_name, payload)
        if not _report_ok(report):
            raise ArtifactValidationError(artifact_name, report)


class GatedArtifactSink:
    """An :class:`~dackar.knowledge_platform.persistence.ArtifactSink` wrapper that
    runs every payload through a :class:`ValidationGate` before delegating, so the
    gate cannot be bypassed.

    ``save_list`` validates each element under *artifact_name* (list artifacts share
    one element type). If some artifact's elements are not individually schema'd, a
    per-artifact rule plugs in here — flagged, deferred.
    """

    def __init__(self, sink: Any, gate: ValidationGate):
        self._sink = sink
        self._gate = gate

    def save(self, run_id: str, artifact_name: str, payload: JsonDict) -> str:
        self._gate.validate(artifact_name, payload)
        return self._sink.save(run_id, artifact_name, payload)

    def save_list(self, run_id: str, artifact_name: str, payload: List[JsonDict]) -> str:
        for item in payload:
            self._gate.validate(artifact_name, item)
        return self._sink.save_list(run_id, artifact_name, payload)
