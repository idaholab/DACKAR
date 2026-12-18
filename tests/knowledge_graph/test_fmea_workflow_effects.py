"""Database-free regression test for FMEA effect ingestion (PR #86 review).

Ontology-assessment A2 folded fmeaSchema's ``effect`` node into hazopSchema's
``consequence`` and retargeted ``leads_to_effect`` at it. ``build_fmea_graph``
must therefore emit ``consequence`` nodes for a record's local/system/end
effect text; emitting ``effect`` fails endpoint validation in ``GraphBatch``.
"""
from pathlib import Path

from dackar.knowledge_graph.kg_ingest_fmea_workflow import build_fmea_graph

SCHEMA_DIR = (
    Path(__file__).resolve().parents[2]
    / "src" / "dackar" / "knowledge_graph" / "schemas"
)

# The schema set documented in the module's CLI usage.
CLI_SCHEMAS = [
    str(SCHEMA_DIR / "fmeaSchema.toml"),
    str(SCHEMA_DIR / "mbseSchema.toml"),
    str(SCHEMA_DIR / "hazopSchema.toml"),
]


def test_build_fmea_graph_emits_consequence_nodes_for_effects():
    record = {
        "failure_mode_id": "FM-001",
        "failure_mode_name": "seal leak",
        "fmea_source_ref": "fmea_pump.xlsx",
        "local_effect": "external drip",
        "system_effect": "reduced flow",
        "end_effect": "pump trip",
    }
    nodes, edges = build_fmea_graph(CLI_SCHEMAS, [record])

    assert not [n for n in nodes if n["label"] == "effect"]
    consequences = {n["id"]: n["attrs"] for n in nodes if n["label"] == "consequence"}
    assert {(a["level"], a["description"]) for a in consequences.values()} == {
        ("local", "external drip"),
        ("next_higher", "reduced flow"),
        ("end_effect", "pump trip"),
    }

    effect_edges = [e for e in edges if e["type"] == "leads_to_effect"]
    assert len(effect_edges) == 3
    for e in effect_edges:
        assert (e["from_label"], e["to_label"]) == ("failure_mode", "consequence")
        assert e["to"] in consequences


def test_build_fmea_graph_links_resolved_components_via_subject_to(monkeypatch):
    """Each element_usage resolved for the record's component_type gets a
    declared subject_to edge to the failure mode. The former undeclared
    "applies_to" edge was rejected by GraphBatch, so no link was written."""
    import dackar.knowledge_graph.kg_ingest_fmea_workflow as workflow

    # Stand-in for the live-KG lookup of usages by component type.
    monkeypatch.setattr(
        workflow, "_resolve_component_type",
        lambda client, component_type, database, cache: ["FAC1:1-SYS1-P1", "FAC1:1-SYS1-P2"],
    )
    record = {
        "failure_mode_id": "FM-001",
        "failure_mode_name": "seal leak",
        "fmea_source_ref": "fmea_pump.xlsx",
        "component_type": "centrifugal_pump",
    }
    nodes, edges = build_fmea_graph(CLI_SCHEMAS, [record], client=object())

    links = [e for e in edges if e["type"] == "subject_to"]
    assert {(e["from"], e["to"]) for e in links} == {
        ("FAC1:1-SYS1-P1", "FM:FM-001"),
        ("FAC1:1-SYS1-P2", "FM:FM-001"),
    }
    assert all((e["from_label"], e["to_label"]) == ("element_usage", "failure_mode") for e in links)
    assert not [e for e in edges if e["type"] == "applies_to"]
