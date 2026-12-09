"""Load step: projection of every contract type to nodes and structural relations (synthetic data)."""
import pandas as pd

from dackar.knowledge_platform.pipeline.nodes import node_rows, structural_edges
from dackar.knowledge_platform.protocol import Platform, ingest_envelope
from dackar.knowledge_platform.protocol.stores import InMemoryContent, InMemoryGraph

CODES = {"work_order": {"status": {"CLOSED": "completed", "CANCEL": "cancelled"}},
         "outage_report": {"outage_type": {"FO": "forced", "PO": "planned"}},
         "topology_edge": {"relation": {"composition": "has_part_usage"}},
         "operator_log": {"node_attributes": ["loge_sci"]}}


def rec(type_, rows):
    df = pd.DataFrame(rows)
    df["canonical_id"] = [f"p:{type_}:{i}" for i in range(len(df))]
    for c in ("source_file", "source_row"):
        df[c] = ["f", 0][c == "source_row"] if c not in df else df[c]
    return df


def test_one_node_per_tag_and_mapped_codes():
    eq = rec("equipment_master", [{"source_id": "P1", "name": "pump A", "type": "pump"},
                                  {"source_id": "P1", "name": "pump A (unit 2)", "type": "pump"},
                                  {"source_id": "V1", "name": None, "type": "valve"}])
    rows, st = node_rows("equipment_master", eq, CODES)
    assert list(rows["canonical_id"]) == ["p:element:P1", "p:element:V1"] and st["rows_collapsed"] == 1
    assert list(rows["name"]) == ["pump A", "V1"]                         # first row wins; tag as a fallback name
    wo = rec("work_order", [{"source_id": "1", "date": pd.Timestamp("2020-01-01"), "status": "CLOSED", "text": "fix"},
                            {"source_id": "2", "date": pd.Timestamp("2020-01-02"), "status": "WEIRD", "text": "x"}])
    rows, st = node_rows("work_order", wo, CODES)
    assert list(rows["status"]) == ["completed", "open"] and list(rows["raw_status"]) == ["CLOSED", "WEIRD"]
    assert st["status unmapped"] == 1 and "text" in rows                 # text kept for content, not for the node


def test_structural_relations_load_through_the_gate(tmp_path):
    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    eq = rec("equipment_master", [{"source_id": "SYS", "name": "system"}, {"source_id": "P1", "name": "pump"}])
    topo = rec("topology_edge", [{"from_id": "SYS", "to_id": "P1", "relation": "composition"},
                                 {"from_id": "SYS", "to_id": "P1", "relation": "composition"},
                                 {"from_id": "P1", "to_id": "SYS", "relation": "link", "medium": "water"}])
    mv = rec("monitored_variable", [{"source_id": "T1", "equipment_ref": "P1"}, {"source_id": "T1", "equipment_ref": "SYS"}])
    an = rec("sensor_anomaly", [{"variable": "T1", "date": pd.Timestamp("2020-01-01")}])
    env = ingest_envelope("r1")
    for t, df in (("equipment_master", eq), ("monitored_variable", mv), ("sensor_anomaly", an)):
        rows, _ = node_rows(t, df, CODES)
        plat.persist_many({"equipment_master": "element_usage", "monitored_variable": "monitored_variable",
                           "sensor_anomaly": "anomaly"}[t], rows, env)
    for rel, fl, tl, pairs in structural_edges({"topology_edge": [topo], "monitored_variable": [mv],
                                                "sensor_anomaly": [an]}, CODES):
        plat.assert_relations(rel, fl, tl, pairs, env)
    E = plat.graph.edges
    assert ("has_part_usage", "p:element:SYS", "p:element:P1") in E                       # stated twice, one edge
    assert E[("references_element_usage", "p:element:P1", "p:element:SYS")]["medium"] == "water"
    assert {k[2] for k in E if k[0] == "monitors"} == {"p:element:P1", "p:element:SYS"}  # one variable, two links
    assert ("detected_by", "p:sensor_anomaly:0", "p:variable:T1") in E
    assert plat.graph.count("monitored_variable") == 1


def test_required_fields_lists_what_the_gate_checks(tmp_path):
    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    assert {"id", "date", "site", "text_hash"} <= set(plat.required_fields("log_entry"))
    assert plat.required_fields("monitored_variable") == ["id"]


def test_one_relation_from_two_files_is_written_once_and_kept_whole(tmp_path):
    """Composition edges come from two topology files; writing them as two calls under one producer
    would let the second delete the first (the replace rule). They must be pooled."""
    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    eq = rec("equipment_master", [{"source_id": x, "name": x} for x in ("SYS", "P1", "P2")])
    rows, _ = node_rows("equipment_master", eq, CODES)
    plat.persist_many("element_usage", rows, ingest_envelope("r1"))
    t1 = rec("topology_edge", [{"from_id": "SYS", "to_id": "P1", "relation": "composition"}])
    t2 = rec("topology_edge", [{"from_id": "SYS", "to_id": "P2", "relation": "composition"}])
    edges = structural_edges({"topology_edge": [t1, t2]}, CODES)
    assert [(r, len(p)) for r, _, _, p in edges] == [("has_part_usage", 2)]
    for rel, fl, tl, pairs in edges:
        plat.assert_relations(rel, fl, tl, pairs, ingest_envelope("r1"))
    assert sum(1 for k in plat.graph.edges if k[0] == "has_part_usage") == 2
