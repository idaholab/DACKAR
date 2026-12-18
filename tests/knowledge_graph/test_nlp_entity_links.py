"""Database-free tests for NLP-entity attachment points and FMEA ingestion maps.

NLP entities extracted from text are modeled as nuclear_entity (and
temporal_entity for time references), attached to the text-bearing record via
refers / has_temporal_reference. Condition reports had these; work tasks, log
entries and RCA cases now do too. Each schema file declares one endpoint pair
per relation name, and the merged curated set keeps every pair.

Separately, the FMEA ingestion entry point now passes the bfo_category and
relation-bounds maps to ingest_graph_toml, as the workflow-artifact path does,
so FMEA nodes receive their category label at ingestion.
"""
from pathlib import Path

import pytest

from dackar.knowledge_graph.kg_schema_builder_workflow import (
    GraphBatch,
    curated_module_names,
    load_and_merge_schemas,
)

SCHEMA_DIR = (
    Path(__file__).resolve().parents[2]
    / "src" / "dackar" / "knowledge_graph" / "schemas"
)


@pytest.fixture(scope="module")
def merged():
    return load_and_merge_schemas([str(SCHEMA_DIR / f"{n}.toml") for n in curated_module_names()])


def _pairs(merged, rel):
    return {(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]}


def test_refers_sources(merged):
    assert _pairs(merged, "refers") == {
        (src, "nuclear_entity") for src in ("condition_report", "work_task", "log_entry", "rca_case")
    }


def test_has_temporal_reference_sources(merged):
    assert _pairs(merged, "has_temporal_reference") == {
        (src, "temporal_entity") for src in ("condition_report", "work_order", "log_entry", "rca_case")
    }


def test_extracted_entity_attaches_and_grounds(merged):
    """A mention extracted from a log entry attaches via refers and grounds to
    the component it denotes, with a confidence on the grounding."""
    g = GraphBatch(merged)
    g.add_node("LOG:1", "log_entry", {"timestamp": "2020-02-10T02:05:00", "text": "Pump 2 tripped on low cooling flow"})
    g.add_node("NE:pump-2", "nuclear_entity", {"name": "Pump 2", "entity_class": "component"})
    g.add_node("TE:1", "temporal_entity", {"temporal_reference": "this morning"})
    g.add_node("FAC1:1-SYS1-P2", "element_usage", {"name": "Pump 2"})
    g.add_edge("LOG:1", "NE:pump-2", "refers", allow_untyped=False)
    g.add_edge("LOG:1", "TE:1", "has_temporal_reference", allow_untyped=False)
    g.add_edge("NE:pump-2", "FAC1:1-SYS1-P2", "resolves_to_asset", {"confidence": 0.9}, allow_untyped=False)
    assert len(g.as_lists()[1]) == 3


def test_fmea_ingestion_passes_bfo_and_bounds_maps():
    from dackar.knowledge_graph.kg_ingest_fmea_workflow import ingest_fmea_to_neo4j

    class _CaptureClient:
        def __init__(self):
            self.node_calls, self.edge_calls = [], []

        def upsert_nodes_batch(self, nodes, db=None, primary_keys=None, bfo_categories=None):
            self.node_calls.append(bfo_categories)

        def upsert_edges_batch(self, edges, db=None, primary_keys=None, relation_bounds=None):
            self.edge_calls.append(relation_bounds)

    schemas = [str(SCHEMA_DIR / n) for n in ("fmeaSchema.toml", "mbseSchema.toml", "hazopSchema.toml")]
    record = {"failure_mode_id": "FM-001", "failure_mode_name": "seal leak",
              "fmea_source_ref": "fmea_pump.xlsx", "local_effect": "external drip"}
    client = _CaptureClient()
    ingest_fmea_to_neo4j(client, schemas, [record], create_constraints=False)

    (bfo,) = client.node_calls
    assert bfo["failure_mode"] == "disposition"
    assert bfo["consequence"] == "information_artifact"
    (bounds,) = client.edge_calls
    assert bounds is not None
