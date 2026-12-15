"""Database-free tests for the mbseSchema v3.5 plant-context additions.

v3.5 adds facility / unit / functional_equipment_group nodes, the has_unit,
located_in_unit and member_of_feg relations, three plant-database identifiers
on element_usage (system_code, equipment_type, equipment_number), and the
"planned" / "removed" status values. These tests pin that contract and build
a small plant model through GraphBatch, which validates every edge's endpoint
labels against the merged curated schema.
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


def _props(merged, label):
    return {p["name"]: p for p in merged["node"][label]["node_properties"]}


def test_element_usage_carries_plant_database_identifiers(merged):
    props = _props(merged, "element_usage")
    for name in ("system_code", "equipment_type", "equipment_number", "tag", "unit"):
        assert props[name]["type"] == "string", name
        assert props[name]["optional"] is True, name
    statuses = props["status"]["enum_values"]
    # New values added; existing ones kept so previously ingested data stays valid.
    assert {"planned", "removed"} <= set(statuses)
    assert {"active", "inactive", "under_maintenance", "decommissioned"} <= set(statuses)


@pytest.mark.parametrize("rel, endpoints", [
    ("has_unit", ("facility", "unit")),
    ("located_in_unit", ("element_usage", "unit")),
    ("member_of_feg", ("element_usage", "functional_equipment_group")),
])
def test_plant_context_relation_endpoints(merged, rel, endpoints):
    pairs = [(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]]
    assert pairs == [endpoints]


def test_plant_model_builds_through_graph_batch(merged):
    """facility, unit, system, component and FEG wire together with the
    declared relations; GraphBatch raises on any endpoint mismatch."""
    g = GraphBatch(merged)
    g.add_node("FAC1", "facility", {"name": "Plant One"})
    g.add_node("FAC1:1", "unit", {"unit_number": "1"})
    g.add_node("FAC1:1:SYS1", "element_usage", {"name": "System 1 unit 1"})
    g.add_node("FAC1:1-208-P001A", "element_usage", {
        "name": "Pump 1A",
        "tag": "1-208-P001A",
        "unit": "1",
        "system_code": "208",
        "equipment_type": "P",
        "equipment_number": "P001A",
        "status": "planned",
    })
    g.add_node("FAC1:FEG-12", "functional_equipment_group", {"feg_code": "FEG-12"})

    g.add_edge("FAC1", "FAC1:1", "has_unit", allow_untyped=False)
    g.add_edge("FAC1:1:SYS1", "FAC1:1", "located_in_unit", allow_untyped=False)
    g.add_edge("FAC1:1:SYS1", "FAC1:1-208-P001A", "has_part_usage", allow_untyped=False)
    g.add_edge("FAC1:1-208-P001A", "FAC1:FEG-12", "member_of_feg", allow_untyped=False)

    nodes, edges = g.as_lists()
    assert len(nodes) == 5 and len(edges) == 4


def test_plant_context_relation_rejects_wrong_endpoint(merged):
    g = GraphBatch(merged)
    g.add_node("FAC1", "facility")
    g.add_node("FAC1:FEG-12", "functional_equipment_group")
    with pytest.raises(ValueError, match="member_of_feg expects"):
        g.add_edge("FAC1", "FAC1:FEG-12", "member_of_feg", allow_untyped=False)
