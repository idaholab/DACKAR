"""Database-free tests for operatorLogSchema v1.0.

The schema adds log_entry and work_control_record (permits, tags, operating
orders and temporary configuration records, which share one document number
space in the source) with refers_to_element, records_action, controls_element,
references_work_order and references_condition_report. These tests pin that
contract and rebuild a few log entries through GraphBatch: a permit issued
and terminated on a screen, a pump trip, and a temporary configuration change
that raises setpoints.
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


def test_operator_log_schema_is_curated():
    assert "operatorLogSchema" in curated_module_names()


def test_log_entry_properties(merged):
    props = {p["name"]: p for p in merged["node"]["log_entry"]["node_properties"]}
    assert props["timestamp"]["type"] == "datetime" and props["timestamp"]["optional"] is False
    assert props["text"]["optional"] is False
    assert set(props["entry_type"]["enum_values"]) == {
        "work_protection", "state_change", "configuration_change", "work_request", "other",
    }


@pytest.mark.parametrize("rel, endpoints", [
    ("refers_to_element", ("log_entry", "element_usage")),
    ("records_action", ("log_entry", "work_control_record")),
    ("controls_element", ("work_control_record", "element_usage")),
    ("references_work_order", ("log_entry", "work_order")),
    ("references_condition_report", ("log_entry", "condition_report")),
])
def test_relation_endpoints(merged, rel, endpoints):
    pairs = [(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]]
    assert pairs == [endpoints]


def test_log_entries_build_through_graph_batch(merged):
    g = GraphBatch(merged)
    g.add_node("FAC1:1-SYS3-SC1", "element_usage", {"name": "Intake screen 1"})
    g.add_node("FAC1:1-SYS1-P2", "element_usage", {"name": "Pump 2"})
    g.add_node("WCR:1001", "work_control_record", {"record_type": "PERMIT-A", "purpose": "repair screen door"})
    g.add_node("WCR:1002", "work_control_record", {"record_type": "TEMP-CHANGE", "purpose": "raise vibration setpoints"})
    g.add_node("WO:0042", "work_order", {"status": "closed"})
    common = {"log_name": "Unit 1 - Control Room", "plant_unit": "1"}
    g.add_node("LOG:1", "log_entry", {**common, "timestamp": "2020-02-03T08:15:00", "system_code": "SYS3",
                                      "text": "PERMIT-A 1001 on 1-SYS3-SC1 issued", "entry_type": "work_protection"})
    g.add_node("LOG:2", "log_entry", {**common, "timestamp": "2020-02-03T15:40:00", "system_code": "SYS3",
                                      "text": "PERMIT-A 1001 on 1-SYS3-SC1 terminated", "entry_type": "work_protection"})
    g.add_node("LOG:3", "log_entry", {**common, "timestamp": "2020-02-10T02:05:00", "system_code": "SYS1",
                                      "text": "Pump 2 tripped on low cooling flow", "entry_type": "state_change"})
    g.add_node("LOG:4", "log_entry", {**common, "timestamp": "2020-02-10T04:30:00", "system_code": "SYS0",
                                      "text": "TEMP-CHANGE 1002 installed to raise pump 3 vibration setpoints",
                                      "entry_type": "configuration_change"})

    g.add_edge("WCR:1001", "FAC1:1-SYS3-SC1", "controls_element", allow_untyped=False)
    g.add_edge("LOG:1", "WCR:1001", "records_action", {"action": "issued"}, allow_untyped=False)
    g.add_edge("LOG:2", "WCR:1001", "records_action", {"action": "terminated"}, allow_untyped=False)
    g.add_edge("LOG:3", "FAC1:1-SYS1-P2", "refers_to_element", {"equipment_state": "tripped"}, allow_untyped=False)
    g.add_edge("LOG:4", "WCR:1002", "records_action", {"action": "installed"}, allow_untyped=False)
    g.add_edge("LOG:3", "WO:0042", "references_work_order", allow_untyped=False)

    nodes, edges = g.as_lists()
    assert len(nodes) == 9 and len(edges) == 6


def test_records_action_rejects_element_target(merged):
    g = GraphBatch(merged)
    g.add_node("LOG:1", "log_entry", {"timestamp": "2020-02-03T08:15:00", "text": "x"})
    g.add_node("FAC1:1-SYS3-SC1", "element_usage")
    with pytest.raises(ValueError, match="records_action expects"):
        g.add_edge("LOG:1", "FAC1:1-SYS3-SC1", "records_action", allow_untyped=False)
