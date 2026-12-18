"""Phase-3 protocol: write intents, gate, envelope, journal and replay, on in-memory stores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dackar.knowledge_platform.protocol import Envelope, GateError, Platform, ingest_envelope
from dackar.knowledge_platform.protocol.stores import InMemoryContent, InMemoryGraph



def fake_embed(texts):
    return np.array([[len(t), t.count("a"), 1.0] for t in texts], dtype=float)


@pytest.fixture
def plat(tmp_path):
    return Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), run_id="r1",
                    embed=fake_embed, batch_size=2)


def entries(n=4):
    return pd.DataFrame({
        "canonical_id": [f"p:operator_log:{i}" for i in range(n)],
        "date": pd.to_datetime(["2020-01-01"] * n), "site": ["A"] * n,
        "text": ["pump tripped", "pump tripped", "fan noise", "valve leak"][:n],
        "text_hash": ["h1", "h1", "h2", "h3"][:n],
        "source_file": ["f"] * n, "source_row": list(range(n))})


def test_persist_writes_nodes_without_text_and_one_content_entry_per_text(plat):
    out = plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    assert out == {"nodes": 4, "content": 3, "embedded_now": 3, "batches": 2}
    nodes = plat.graph.nodes["log_entry"]
    assert len(nodes) == 4 and all("text" not in n for n in nodes.values())
    assert nodes["p:operator_log:0"]["prov_producer"] == "ingest-v1"
    assert nodes["p:operator_log:0"]["date"].startswith("2020-01-01")
    assert plat.content.count() == 3                      # h1 shared by two entries, embedded once
    assert plat.journal.stats() == {"entries": 2, "pending": 0}


def test_rerun_adds_nothing_new(plat):
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    again = plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    assert again["embedded_now"] == 0 and plat.graph.count("log_entry") == 4 and plat.content.count() == 3


def test_precomputed_vectors_skip_embedding(plat):
    vecs = {"h1": [1, 0, 0], "h2": [0, 1, 0], "h3": [0, 0, 1]}
    out = plat.persist_many("log_entry", entries(), ingest_envelope("r1"), vectors=vecs)
    assert out["embedded_now"] == 0
    assert plat.retrieve([0, 1, 0], top_k=1)[0]["id"] == "h2"


def test_gate_rejects_undeclared_label_missing_field_and_bad_enum(plat):
    with pytest.raises(GateError, match="not declared"):
        plat.persist_many("no_such_node", entries(), ingest_envelope("r1"))
    with pytest.raises(GateError, match="missing required"):
        plat.persist_many("log_entry", entries().drop(columns=["site"]), ingest_envelope("r1"))
    env = Envelope("tagshape-v1", "r1", "deterministic", "tag_shape")
    with pytest.raises(GateError, match="not in"):
        plat.persist_many("provisional_equipment", [{"id": "e:1", "tag": "P-1", "status": "maybe"}], env)
    assert plat.graph.count() == 0 and plat.content.count() == 0          # nothing written


def test_envelope_validates():
    with pytest.raises(ValueError):
        Envelope("p", "r", "agent", "tag_shape")
    with pytest.raises(ValueError):
        Envelope("p", "r", "model", "guess")
    with pytest.raises(ValueError):
        Envelope("p", "r", "model", "similarity", confidence=1.5)


def _equipment(plat):
    env = Envelope("tagshape-v1", "r1", "deterministic", "tag_shape")
    plat.persist_many("provisional_equipment", [{"id": "e:P-1", "tag": "P-1", "status": "provisional"},
                                                {"id": "e:F-2", "tag": "F-2", "status": "provisional"}], env)
    return env


def test_assert_relation_gate_and_content_refs(plat):
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    with pytest.raises(GateError, match="declared for"):
        plat.assert_relations("mentions_equipment", "provisional_equipment", "log_entry", [("e:P-1", "p:operator_log:0")], env)
    with pytest.raises(GateError, match="do not exist"):
        plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment", [("p:operator_log:9", "e:P-1")], env)
    refs = {"p:operator_log:0": "h1", "p:operator_log:2": "h2"}
    out = plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                                [("p:operator_log:0", "e:P-1"), ("p:operator_log:2", "e:F-2", {"score": 0.9})],
                                env, content_ref=refs)
    assert out == {"edges": 2, "replaced": 0}
    e = plat.graph.edges[("mentions_equipment", "p:operator_log:2", "e:F-2")]
    assert e["score"] == 0.9 and e["prov_basis"] == "tag_shape" and e["prov_run_id"] == "r1"
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1"     # stores agree


def test_rerun_of_a_producer_replaces_its_edges(plat):
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1"), ("p:operator_log:2", "e:F-2")], env)
    out = plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                                [("p:operator_log:0", "e:P-1")], env)
    assert out["replaced"] == 1
    assert ("mentions_equipment", "p:operator_log:2", "e:F-2") not in plat.graph.edges
    other = Envelope("alias-v1", "r1", "deterministic", "exact_id")             # another producer: kept
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:3", "e:F-2")], other)
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1")], env)
    assert ("mentions_equipment", "p:operator_log:3", "e:F-2") in plat.graph.edges


def test_failed_store_write_is_finished_by_replay(plat):
    plat.content.fail_next = 1                           # graph succeeds, content fails, first batch
    with pytest.raises(ConnectionError):
        plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    assert plat.graph.count("log_entry") == 2 and plat.content.count() == 0
    assert plat.journal.stats()["pending"] == 1
    assert plat.replay() == {"persist": 1, "assert_relation": 0}
    assert plat.content.count() == 1 and plat.journal.stats()["pending"] == 0
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))         # the rest, as a rerun would
    assert plat.graph.count("log_entry") == 4 and plat.content.count() == 3


def test_replay_after_a_graph_failure_on_relations(plat):
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    plat.graph.fail_next = 1
    with pytest.raises(ConnectionError):
        plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                              [("p:operator_log:0", "e:P-1")], env, content_ref={"p:operator_log:0": "h1"})
    assert not plat.graph.edges
    assert plat.replay()["assert_relation"] == 1
    assert ("mentions_equipment", "p:operator_log:0", "e:P-1") in plat.graph.edges
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1"


def test_derived_concept_id_is_stable_and_artifacts_are_saved(plat):
    from dackar.knowledge_platform.protocol.intents import derived_id
    a = derived_id("recurrence-v1", ["x", "b", "a"])
    assert a == derived_id("recurrence-v1", ["a", "b", "x"]) != derived_id("recurrence-v2", ["a", "b", "x"])
    # same members, two work orders: two threads, two ids; each stable on rerun
    t1, t2 = derived_id("wo-v1", ["a", "b"], key="S:1"), derived_id("wo-v1", ["a", "b"], key="S:2")
    assert t1 != t2 and t1 == derived_id("wo-v1", ["b", "a"], key="S:1") and a == derived_id("recurrence-v1", ["a", "b", "x"], key="")
    path = plat.save_artifact("findings/profile.json", {"rows": 4})
    assert Path(path).parts[-3:] == ("artifacts", "findings", "profile.json")   # either path separator
    assert json.loads(Path(path).read_text()) == {"rows": 4}


def test_node_fields_may_name_canonical_id_and_leave_columns_off_the_node(plat):
    df = entries().assign(author=["u1", "u2", "u3", "u4"])
    fields = [c for c in df.columns if c not in ("text", "author")]          # includes canonical_id
    plat.persist_many("log_entry", df, ingest_envelope("r1"), node_fields=fields)
    node = plat.graph.nodes["log_entry"]["p:operator_log:0"]
    assert node["id"] == "p:operator_log:0" and "author" not in node and "canonical_id" not in node
    assert plat.content.rows["h1"]["meta"]["site"] == "A"                     # content carries site


def test_ollama_embedder_retries_then_falls_back_to_zero_vectors(monkeypatch):
    import json as _json
    import urllib.error
    from dackar.knowledge_platform.pipeline import load as L
    calls = {"n": 0}

    class Resp:
        def __init__(self, body): self.body = body
        def read(self): return self.body
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        calls["n"] += 1
        texts = _json.loads(req.data)["input"]
        if len(texts) > 1 or texts == ["bad"]:
            raise urllib.error.HTTPError(req.full_url, 500, "boom", {}, None)
        return Resp(_json.dumps({"embeddings": [[3.0, 4.0]]}).encode())

    monkeypatch.setattr(L.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(L.json, "load", lambda r: _json.loads(r.read()))
    embed = L.ollama_embedder(retries=2, pause=0)
    v = embed(["ok", "bad"])
    assert embed.failed == 1 and v.shape == (2, 2)
    assert abs(float(np.linalg.norm(v[0])) - 1.0) < 1e-6 and float(np.linalg.norm(v[1])) < 1e-6


def test_refs_for_a_shared_text_naming_several_targets(plat):
    # records 0 and 1 share text h1; it names two pieces of equipment, so h1 appears four times
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    pairs = [("p:operator_log:0", "e:P-1"), ("p:operator_log:0", "e:F-2"),
             ("p:operator_log:1", "e:P-1"), ("p:operator_log:1", "e:F-2")]
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment", pairs, env,
                          content_ref={"p:operator_log:0": "h1", "p:operator_log:1": "h1"})
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1|e:F-2"
    assert len(plat.graph.edges) == 4


@pytest.mark.usefixtures("chromadb_required")
def test_chroma_add_refs_with_repeated_ids(tmp_path):
    from dackar.knowledge_platform.protocol.stores import ChromaContent
    c = ChromaContent(str(tmp_path / "chroma"), "test_col")
    c.upsert(["a"], ["pump trip"], [{"label": "x"}], [[1.0, 0.0]])
    assert c.add_refs(["a", "a", "a"], "ref_m", ["e:1", "e:2", "e:1"]) == 1
    assert c.get(["a"])["a"]["meta"]["ref_m"] == "e:1|e:2"


@pytest.mark.usefixtures("chromadb_required")
def test_chroma_collection_is_cosine_and_refuses_another_model(tmp_path):
    from dackar.knowledge_platform.protocol.stores import ChromaContent
    c = ChromaContent(str(tmp_path / "chroma"), "test_col", embed_model="model-a")
    c.upsert(["a"], ["pump trip"], [{"label": "x"}], [[0.6, 0.8]])
    assert abs(c.query([1.8, 2.4], top_k=1)[0]["score"] - 1.0) < 1e-5       # cosine: scale does not matter
    assert ChromaContent(str(tmp_path / "chroma"), "test_col", embed_model="model-a").count() == 1
    with pytest.raises(ValueError, match="holds model-a"):
        ChromaContent(str(tmp_path / "chroma"), "test_col", embed_model="model-b")


@pytest.mark.usefixtures("chromadb_required")
def test_chroma_get_handles_more_ids_than_one_query_allows(tmp_path):
    from dackar.knowledge_platform.protocol.stores import ChromaContent
    c = ChromaContent(str(tmp_path / "chroma"), "test_col")
    c.MAX_BATCH = 7                                            # force several batches
    ids = [f"t{i}" for i in range(20)]
    c.upsert(ids, ids, [{"label": "x"}] * 20, [[1.0, float(i)] for i in range(20)])
    assert set(c.get(ids + ["missing"])) == set(ids)


# ------------------------------------------------------------------ stale references and read-only reads

def test_rerun_that_drops_an_edge_also_drops_its_content_ref(plat):
    # the no-drift rule: when a rerun removes an edge, the source's content entry loses the target id
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1"), ("p:operator_log:2", "e:F-2")], env,
                          content_ref={"p:operator_log:0": "h1", "p:operator_log:2": "h2"})
    assert plat.content.rows["h2"]["meta"]["ref_mentions_equipment"] == "e:F-2"
    out = plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                                [("p:operator_log:0", "e:P-1")], env, content_ref={"p:operator_log:0": "h1"})
    assert out["replaced"] == 1
    assert ("mentions_equipment", "p:operator_log:2", "e:F-2") not in plat.graph.edges
    assert plat.content.rows["h2"]["meta"]["ref_mentions_equipment"] == ""          # stores agree again
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1"


def test_shared_text_keeps_a_ref_another_record_still_backs(plat):
    # records 0 and 1 share text h1: dropping record 1's edge must not drop P-1 from h1
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    both = {"p:operator_log:0": "h1", "p:operator_log:1": "h1"}
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1"), ("p:operator_log:1", "e:P-1"),
                           ("p:operator_log:1", "e:F-2")], env, content_ref=both)
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1|e:F-2"
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1")], env, content_ref={"p:operator_log:0": "h1"})
    assert plat.content.rows["h1"]["meta"]["ref_mentions_equipment"] == "e:P-1"     # F-2 gone, P-1 kept


def test_ref_cleanup_survives_a_failure_and_is_finished_by_replay(plat):
    plat.persist_many("log_entry", entries(), ingest_envelope("r1"))
    env = _equipment(plat)
    plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                          [("p:operator_log:0", "e:P-1"), ("p:operator_log:2", "e:F-2")], env,
                          content_ref={"p:operator_log:0": "h1", "p:operator_log:2": "h2"})
    plat.graph.fail_next = 1                       # the rerun's graph write fails after its delete
    with pytest.raises(ConnectionError):
        plat.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                              [("p:operator_log:0", "e:P-1")], env, content_ref={"p:operator_log:0": "h1"})
    assert plat.content.rows["h2"]["meta"]["ref_mentions_equipment"] == "e:F-2"    # not yet cleaned
    assert plat.replay()["assert_relation"] == 1
    assert plat.content.rows["h2"]["meta"]["ref_mentions_equipment"] == ""          # the journal kept h2
    assert plat.journal.stats()["pending"] == 0


def test_graph_query_refuses_writes(plat):
    for q in ("MATCH (n) DETACH DELETE n", "MATCH (n) SET n.x = 1", "CREATE (n:x)",
              "MERGE (n {id: 1})", "MATCH (n) REMOVE n.x"):
        with pytest.raises(GateError, match="read-only"):
            plat.graph_query(q)
    # a read gets past the guard to the store (the in-memory stand-in has no Cypher)
    with pytest.raises(NotImplementedError):
        plat.graph_query("MATCH (n) WHERE n.text = 'SET point' RETURN n")


def test_neo4j_reads_run_in_a_read_transaction():
    from neo4j import READ_ACCESS
    from dackar.knowledge_platform.protocol.stores import Neo4jGraph

    seen = {}

    class _Tx:
        def run(self, cypher, params):
            seen["cypher"] = cypher
            return iter([{"n": 1}])

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute_read(self, fn):
            seen["read_tx"] = True
            return fn(_Tx())

    class _Driver:
        def session(self, database=None, default_access_mode=None):
            seen["mode"] = default_access_mode
            return _Session()

    g = Neo4jGraph.__new__(Neo4jGraph)          # no connection: the read driver is a stand-in
    g.db, g._reader = None, _Driver()
    assert g.read("MATCH (n) RETURN count(n) AS n") == [{"n": 1}]
    assert seen == {"mode": READ_ACCESS, "read_tx": True, "cypher": "MATCH (n) RETURN count(n) AS n"}
