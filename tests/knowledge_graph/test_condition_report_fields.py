"""Database-free tests for conditionReportSchema v1.1 and rootCauseAnalysisSchema v1.3.

CR v1.1 adds title, narrative sections, discovery/event dates, the
equipment-failure flag, significance level, facility and unit, plus
mentions.is_primary and linked_to_report.link_type. RCA v1.3 adds the
evaluation method, discussion and conclusions on rca_case, a raw cause_code
on causal_factor, and makes rca_case.start_date / status optional (an
evaluation recorded inside a condition record carries neither). These tests
pin that contract and build an evaluated condition report through GraphBatch.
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


def test_condition_report_properties(merged):
    props = _props(merged, "condition_report")
    assert props["date"]["optional"] is False  # report date stays required
    for name in ("title", "description", "action_taken", "recommended_resolution",
                 "discovery_date", "event_date", "equipment_failure",
                 "significance_level", "facility_code", "plant_unit"):
        assert props[name]["optional"] is True, name
    assert props["discovery_date"]["type"] == props["event_date"]["type"] == "datetime"
    assert props["equipment_failure"]["type"] == "boolean"


def test_rca_case_and_causal_factor_properties(merged):
    case = _props(merged, "rca_case")
    for name in ("start_date", "status", "analysis_method", "discussion", "conclusions"):
        assert case[name]["optional"] is True, name
    assert _props(merged, "causal_factor")["cause_code"]["optional"] is True


@pytest.mark.parametrize("rel, prop", [
    ("mentions", "is_primary"),
    ("linked_to_report", "link_type"),
])
def test_relation_properties(merged, rel, prop):
    (spec,) = merged["relation"][rel]
    assert prop in {p["name"] for p in spec["relation_properties"]}


def test_evaluated_condition_report_builds_through_graph_batch(merged):
    g = GraphBatch(merged)
    g.add_node("CR:CR-0002", "condition_report", {
        "date": "2020-03-12", "event_date": "2020-03-10", "discovery_date": "2020-03-11",
        "title": "Pump manually shut down after bearing alarm",
        "equipment_failure": True, "significance_level": "L2", "facility_code": "FAC1", "plant_unit": "2",
    })
    g.add_node("CR:CR-0001", "condition_report", {"date": "2018-06-04"})
    g.add_node("FAC1:2-SYS1-P2", "element_usage", {"name": "Pump 2"})
    g.add_node("FAC1:2-SYS2-V10", "element_usage", {"name": "Cooling water valve 10"})
    g.add_node("RCA:CR-0002", "rca_case", {"analysis_method": "apparent_cause_evaluation", "conclusions": "..."})
    g.add_node("CF:CR-0002-1", "causal_factor", {
        "factor_type": "organizational", "description": "Work management issue",
        "cause_code": "CC-12",
    })

    g.add_edge("CR:CR-0002", "FAC1:2-SYS1-P2", "mentions", {"is_primary": True}, allow_untyped=False)
    g.add_edge("CR:CR-0002", "FAC1:2-SYS2-V10", "mentions", {"is_primary": False}, allow_untyped=False)
    g.add_edge("CR:CR-0002", "CR:CR-0001", "linked_to_report",
               {"link_type": "previous_similar_condition"}, allow_untyped=False)
    g.add_edge("RCA:CR-0002", "CR:CR-0002", "investigates", allow_untyped=False)
    g.add_edge("RCA:CR-0002", "CF:CR-0002-1", "identifies_causal_factor", allow_untyped=False)

    nodes, edges = g.as_lists()
    assert len(nodes) == 6 and len(edges) == 5
