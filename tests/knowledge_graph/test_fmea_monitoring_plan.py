"""Database-free tests for the monitoring-plan additions.

fmeaSchema v1.2 adds detection-control fields on `control` with
detects_mechanism / applied_to_element, a source_item on characterized_by,
fails_function, defines_indicator, and fmea_case document fields.
equipmentOperationSchema v1.2 adds performance_indicator / measures_element.
mbseSchema v3.5 adds component criticality, single_point_vulnerability,
eq_status and the supports_usage dependency. These tests pin that contract and
rebuild one slice of a system monitoring plan through GraphBatch, which
validates every edge's endpoint labels against the merged curated schema.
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


@pytest.mark.parametrize("label, names", [
    ("control", ["parameter", "data_source", "frequency", "trending_method",
                 "acceptance_criteria", "remedial_action"]),
    ("fmea_case", ["document_number", "revision"]),
    ("element_usage", ["criticality", "single_point_vulnerability", "eq_status"]),
    ("performance_indicator", ["definition", "category", "data_source", "target", "per_unit"]),
])
def test_new_properties_are_optional(merged, label, names):
    props = _props(merged, label)
    for name in names:
        assert props[name]["optional"] is True, f"{label}.{name}"


def test_characterized_by_carries_source_item(merged):
    (spec,) = merged["relation"]["characterized_by"]
    assert "source_item" in {p["name"] for p in spec["relation_properties"]}


@pytest.mark.parametrize("rel, endpoints", [
    ("detects_mechanism", ("control", "degradation_mechanism")),
    ("applied_to_element", ("control", "element_usage")),
    ("fails_function", ("failure_mode", "function_definition")),
    ("defines_indicator", ("fmea_case", "performance_indicator")),
    ("measures_element", ("performance_indicator", "element_usage")),
    ("supports_usage", ("element_usage", "element_usage")),
])
def test_relation_endpoints(merged, rel, endpoints):
    pairs = [(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]]
    assert pairs == [endpoints]


def test_monitoring_plan_slice_builds_through_graph_batch(merged):
    g = GraphBatch(merged)
    g.add_node("PLAN:SYS1", "fmea_case", {"title": "Monitoring plan SYS1", "revision": "Rev. 2"})
    g.add_node("FN:SYS1-cooling", "function_definition", {"name": "Supply cooling water"})
    g.add_node("FM:SYS1-a", "failure_mode", {"name": "Pump/motor fails to deliver rated flow"})
    g.add_node("DM:SYS1-1.1", "degradation_mechanism", {
        "name": "Motor bearing wear from oil contamination",
        "affected_material": "motor bearing", "mechanism_class": "mechanical",
    })
    g.add_node("CTL:SYS1-1.1-temp", "control", {
        "control_type": "detection", "parameter": "bearing temperature",
        "data_source": "infrared survey", "frequency": "annually",
        "acceptance_criteria": "< 85 °C", "remedial_action": "sample and replace oil",
    })
    g.add_node("FAC1:1-SYS1-P1", "element_usage", {
        "name": "Pump 1", "criticality": "high", "single_point_vulnerability": False,
    })
    g.add_node("FAC1:1:SYS1", "element_usage", {"name": "System 1 unit 1"})
    g.add_node("FAC1:1:SYS2", "element_usage", {"name": "Cooling water system unit 1"})
    g.add_node("PI:SYS1-FF", "performance_indicator", {
        "name": "Functional failures", "target": "< 3 per year", "per_unit": False,
    })

    g.add_edge("PLAN:SYS1", "FM:SYS1-a", "identifies_failure_mode", allow_untyped=False)
    g.add_edge("FM:SYS1-a", "FN:SYS1-cooling", "fails_function", allow_untyped=False)
    g.add_edge("FM:SYS1-a", "DM:SYS1-1.1", "characterized_by", {"source_item": "1.1"}, allow_untyped=False)
    g.add_edge("FM:SYS1-a", "CTL:SYS1-1.1-temp", "has_control", allow_untyped=False)
    g.add_edge("CTL:SYS1-1.1-temp", "DM:SYS1-1.1", "detects_mechanism", allow_untyped=False)
    g.add_edge("CTL:SYS1-1.1-temp", "FAC1:1-SYS1-P1", "applied_to_element", allow_untyped=False)
    g.add_edge("PLAN:SYS1", "PI:SYS1-FF", "defines_indicator", allow_untyped=False)
    g.add_edge("PI:SYS1-FF", "FAC1:1:SYS1", "measures_element", allow_untyped=False)
    g.add_edge("FAC1:1:SYS2", "FAC1:1-SYS1-P1", "supports_usage",
               {"support_type": "cooling water"}, allow_untyped=False)

    nodes, edges = g.as_lists()
    assert len(nodes) == 9 and len(edges) == 9


def test_detects_mechanism_rejects_failure_mode_target(merged):
    g = GraphBatch(merged)
    g.add_node("CTL:x", "control", {"control_type": "detection"})
    g.add_node("FM:x", "failure_mode", {"name": "x"})
    with pytest.raises(ValueError, match="detects_mechanism expects"):
        g.add_edge("CTL:x", "FM:x", "detects_mechanism", allow_untyped=False)
