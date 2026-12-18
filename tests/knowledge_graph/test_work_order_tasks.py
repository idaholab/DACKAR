"""Database-free tests for the workOrderSchema v1.1 additions.

v1.1 adds the work_task node with has_task / performed_on, the order-level
title / work_order_type / status_date properties, the "planned" / "authorized"
/ "closed" status values, and makes created_on / description optional (source
extracts may carry neither). These tests pin that contract and build a work
order with tasks through GraphBatch endpoint validation.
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


def test_work_order_properties(merged):
    props = _props(merged, "work_order")
    for name in ("title", "work_order_type", "status_date", "created_on", "description"):
        assert props[name]["optional"] is True, name
    statuses = set(props["status"]["enum_values"])
    assert {"planned", "authorized", "closed"} <= statuses
    # Existing values kept so previously ingested data stays valid.
    assert {"open", "in_progress", "completed", "cancelled"} <= statuses


def test_work_task_properties(merged):
    props = _props(merged, "work_task")
    assert props["task_number"]["type"] == "string"  # keeps leading zeros
    assert props["start_time"]["type"] == props["complete_time"]["type"] == "datetime"
    # Raw equipment identifiers match the element_usage fields they resolve to.
    usage = _props(merged, "element_usage")
    for name in ("system_code", "equipment_type", "equipment_number"):
        assert props[name]["type"] == usage[name]["type"] == "string", name


@pytest.mark.parametrize("rel, endpoints", [
    ("has_task", ("work_order", "work_task")),
    ("performed_on", ("work_task", "element_usage")),
])
def test_work_task_relation_endpoints(merged, rel, endpoints):
    pairs = [(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]]
    assert pairs == [endpoints]


def test_work_order_with_tasks_builds_through_graph_batch(merged):
    """A work order whose two tasks act on different equipment, one of them a
    system-level usage; GraphBatch raises on any endpoint mismatch."""
    g = GraphBatch(merged)
    g.add_node("WO:0001", "work_order", {
        "title": "PUMP OVERHAUL", "work_order_type": "PM",
        "status": "closed", "status_date": "2020-05-20",
    })
    g.add_node("WO:0001-01", "work_task", {"task_number": "01", "start_time": "2020-05-04"})
    g.add_node("WO:0001-02", "work_task", {"task_number": "02", "system_code": "SYS4"})
    g.add_node("FAC1:1-SYS4-P3", "element_usage", {"name": "Pump 3"})
    g.add_node("FAC1:1:SYS4", "element_usage", {"name": "System SYS4"})

    g.add_edge("WO:0001", "WO:0001-01", "has_task", allow_untyped=False)
    g.add_edge("WO:0001", "WO:0001-02", "has_task", allow_untyped=False)
    g.add_edge("WO:0001-01", "FAC1:1-SYS4-P3", "performed_on", allow_untyped=False)
    g.add_edge("WO:0001-02", "FAC1:1:SYS4", "performed_on", allow_untyped=False)
    g.add_edge("WO:0001", "FAC1:1-SYS4-P3", "targets_element", allow_untyped=False)

    nodes, edges = g.as_lists()
    assert len(nodes) == 5 and len(edges) == 5


def test_performed_on_rejects_work_order_source(merged):
    g = GraphBatch(merged)
    g.add_node("WO:0001", "work_order")
    g.add_node("FAC1:1-SYS4-P3", "element_usage")
    with pytest.raises(ValueError, match="performed_on expects"):
        g.add_edge("WO:0001", "FAC1:1-SYS4-P3", "performed_on", allow_untyped=False)
