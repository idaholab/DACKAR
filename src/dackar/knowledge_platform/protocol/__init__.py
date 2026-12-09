"""The knowledge platform's access protocol (cross_project_analysis.md §5), minimal form.

Plan: ``knowledge_platform/dec_04/plant_dashboard_pipeline_plan.md``, section 3b.
"""
from .envelope import Envelope, ingest_envelope
from .intents import GateError, Platform, load_schema

__all__ = ["Envelope", "GateError", "Platform", "ingest_envelope", "load_schema"]
