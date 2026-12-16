"""Database-free tests pinning four cross-schema links of the curated set.

1. FMEA failure modes link to MBSE components (subject_to).
2. Work orders link to MBSE components (targets_element, and per task
   performed_on).
3. Monitored variables map to FMEA failure modes and degradation mechanisms
   (indicates_failure_mode, indicates_mechanism; monitoringSystemSchema v1.1),
   and a detection control names the variable it observes (uses_variable).
4. Anomalies link to the monitored variable that detected them (detected_by).

A single graph exercising all four is built through GraphBatch, which raises
on any undeclared relation or endpoint mismatch, and the chain from an anomaly
to candidate failure modes and mechanisms is then walked over the batch.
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


@pytest.mark.parametrize("rel, endpoints", [
    ("subject_to", ("element_usage", "failure_mode")),
    ("targets_element", ("work_order", "element_usage")),
    ("performed_on", ("work_task", "element_usage")),
    ("indicates_failure_mode", ("monitored_variable", "failure_mode")),
    ("indicates_mechanism", ("monitored_variable", "degradation_mechanism")),
    ("uses_variable", ("control", "monitored_variable")),
    ("detected_by", ("anomaly", "monitored_variable")),
])
def test_link_is_declared(merged, rel, endpoints):
    pairs = [(s["from_entity"], s["to_entity"]) for s in merged["relation"][rel]]
    assert endpoints in pairs


def test_anomaly_reaches_failure_mode_and_mechanism(merged):
    g = GraphBatch(merged)
    g.add_node("FAC1:1-SYS1-P1", "element_usage", {"name": "Pump 1"})
    g.add_node("FM:bearing-failure", "failure_mode", {"name": "Motor bearing failure"})
    g.add_node("DM:bearing-wear", "degradation_mechanism", {"name": "Bearing wear"})
    g.add_node("MV:P1-bearing-temp", "monitored_variable", {"variable": "bearing temperature", "tag_id": "P1-TT1"})
    g.add_node("CTL:P1-bearing-temp", "control", {"control_type": "detection", "acceptance_criteria": "< 85 °C"})
    g.add_node("AN:0001", "anomaly", {"t_detection": "2020-02-10T02:05:00"})
    g.add_node("WO:0042", "work_order", {"status": "closed"})

    g.add_edge("FAC1:1-SYS1-P1", "FM:bearing-failure", "subject_to", allow_untyped=False)            # 1
    g.add_edge("WO:0042", "FAC1:1-SYS1-P1", "targets_element", allow_untyped=False)                  # 2
    g.add_edge("MV:P1-bearing-temp", "FM:bearing-failure", "indicates_failure_mode", allow_untyped=False)  # 3
    g.add_edge("MV:P1-bearing-temp", "DM:bearing-wear", "indicates_mechanism", allow_untyped=False)  # 3
    g.add_edge("CTL:P1-bearing-temp", "MV:P1-bearing-temp", "uses_variable", allow_untyped=False)    # 3
    g.add_edge("AN:0001", "MV:P1-bearing-temp", "detected_by", allow_untyped=False)                  # 4
    g.add_edge("MV:P1-bearing-temp", "FAC1:1-SYS1-P1", "monitors", allow_untyped=False)

    _, edges = g.as_lists()
    out = {}
    for e in edges:
        out.setdefault((e["from"], e["type"]), set()).add(e["to"])

    (variable,) = out[("AN:0001", "detected_by")]
    assert out[(variable, "indicates_failure_mode")] == {"FM:bearing-failure"}
    assert out[(variable, "indicates_mechanism")] == {"DM:bearing-wear"}
    # The component the variable monitors is subject to the same failure mode,
    # and a work order targets that component.
    (component,) = out[(variable, "monitors")]
    assert out[(component, "subject_to")] == {"FM:bearing-failure"}
    assert out[("WO:0042", "targets_element")] == {component}


@pytest.mark.parametrize("label", ["condition_report", "log_entry", "work_task"])
def test_plant_unit_is_not_named_unit(merged, label):
    """'unit' means a unit of measure elsewhere in the set, and a plant unit is
    its own node, so record-level plant-unit fields are named plant_unit."""
    names = {p["name"] for p in merged["node"][label]["node_properties"]}
    assert "plant_unit" in names and "unit" not in names
    assert "facility" not in names


def test_indicates_mechanism_rejects_failure_mode_target(merged):
    g = GraphBatch(merged)
    g.add_node("MV:x", "monitored_variable")
    g.add_node("FM:x", "failure_mode", {"name": "x"})
    with pytest.raises(ValueError, match="indicates_mechanism expects"):
        g.add_edge("MV:x", "FM:x", "indicates_mechanism", allow_untyped=False)
