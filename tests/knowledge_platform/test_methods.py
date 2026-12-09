"""Phase-4a framework: the flag-expression parser, profile loading and the runner's skip logic."""
import pandas as pd
import pytest
import yaml

from dackar.knowledge_platform.pipeline.methods.core import flag_expression
from dackar.knowledge_platform.pipeline.profile import load_profile
from dackar.knowledge_platform.pipeline.runner import Context, Method, run_methods

FLAGS = pd.DataFrame({"problem": [True, False, True, False], "monitoring": [False, True, False, False],
                      "template": [False, False, True, False]})


def test_flag_expression_precedence_and_parentheses():
    assert flag_expression("(problem or monitoring) and not template", FLAGS).tolist() == [True, True, False, False]
    assert flag_expression("problem or monitoring and template", FLAGS).tolist() == [True, False, True, False]
    assert flag_expression("not not problem", FLAGS).tolist() == [True, False, True, False]


@pytest.mark.parametrize("bad", ["__import__('os')", "problem; template", "problem or", "(problem",
                                 "problem template", "unknown_flag", "problem.real"])
def test_flag_expression_refuses_anything_but_flags(bad):
    with pytest.raises(ValueError):
        flag_expression(bad, FLAGS)


def test_plant_profile_overrides_defaults(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump({"plant": "x", "ner": {"drop_equipment": ["foo"]},
                                 "patterns": {"problem": {"pattern": "LEAK"}}}))
    prof = load_profile(p)
    assert prof["ner"]["drop_equipment"] == ["foo"] and prof["ner"]["lowercase"] is True     # merged
    assert list(prof["patterns"]) == ["problem"]           # a plant's pattern set replaces the default set
    assert prof.re("problem").search("OIL LEAK") and prof.get_path("cooccurrence.min_pair") == 15


def test_runner_skips_with_reasons_and_respects_order(tmp_path):
    ran = []
    mk = lambda code, needs: Method(code, code, f"{code}-v1", needs, [], lambda ctx: ran.append(code) or {"n": 1})
    methods = [mk("A1", ["type:operator_log"]), mk("A2", ["type:work_order"]), mk("A3", ["method:A2"]),
               mk("A4", ["profile:nope.key"]), mk("A5", ["field:operator_log.date", "method:A1"])]
    ctx = Context(str(tmp_path), "r", load_profile(), {"operator_log": pd.DataFrame({"date": [1]})})
    log = run_methods(methods, ctx)
    status = {m["code"]: (m["status"], m.get("reason", "")) for m in log["methods"]}
    assert ran == ["A1", "A5"]
    assert status["A2"] == ("skipped", "no work_order records")
    assert status["A3"] == ("skipped", "needs A2, which did not run")
    assert status["A4"] == ("skipped", "profile has no nope.key")
    assert (tmp_path / "run_log.json").exists()


def test_issue_names_prefer_human_edits_and_keep_issue_fields(tmp_path, monkeypatch):
    """A10: a reviewed name in the profile wins (human_confirmed); a draft comes from the model;
    the name update resends A9's required fields, so the gate accepts it."""
    import numpy as np
    from dackar.knowledge_platform.pipeline.methods import recurrence as rec
    from dackar.knowledge_platform.protocol import Envelope, Platform
    from dackar.knowledge_platform.protocol.stores import InMemoryContent, InMemoryGraph

    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    issues = pd.DataFrame({"issue": ["i1", "i2"], "site": ["A", "A"], "kind": ["recurring problem"] * 2,
                           "texts": [3, 2], "distinct_months": [5, 4], "score": [2.0, 1.0],
                           "probably_generic": [False, False]})
    units = pd.DataFrame({"issue": ["i1", "i1", "i1", "i2", "i2"], "text": list("abcde"),
                          "first": pd.to_datetime(["2020-01-01"] * 5)})
    nodes = {f"x:{i}": {"id": f"x:{i}", "kind": "recurring_problem", "members": 3} for i in ("i1", "i2")}
    plat.persist_many("issue_cluster", list(nodes.values()), Envelope("t", "r1", "deterministic", "similarity"))
    prof = load_profile()
    prof["issue_names"] = {"x:i1": "Pump oil leaks"}
    ctx = Context(str(tmp_path), "r1", prof, {}, platform=plat,
                  data={"problem_units": units, "issues": issues, "issue_nodes": nodes,
                        "issue_ids": {"i1": "x:i1", "i2": "x:i2"}})
    calls = {"llm": 0}
    monkeypatch.setattr(rec, "_llm_name", lambda llm, samples: "Fan trips")
    monkeypatch.setattr(rec, "_start_llm", lambda: calls.__setitem__("llm", calls["llm"] + 1) or object())
    out = rec._a10(ctx)
    names = {n["issue"]: (n["name"], n["basis"]) for n in out["names"]}
    assert names == {"x:i1": ("Pump oil leaks", "human_confirmed"), "x:i2": ("Fan trips", "model_asserted")}
    g = plat.graph.nodes["issue_cluster"]
    assert g["x:i1"]["name"] == "Pump oil leaks" and g["x:i1"]["name_basis"] == "human_confirmed"
    assert g["x:i2"]["members"] == 3 and g["x:i2"]["prov_origin"] == "model"
    assert (tmp_path / "run" / "artifacts" / "review" / "A10_issue_names.json").exists()
    assert g["x:i1"]["prov_origin"] == "human" and g["x:i1"]["prov_basis"] == "human_confirmed"
    # a rerun reuses the cached draft: the LLM is not started, the wording does not change
    monkeypatch.setattr(rec, "_llm_name", lambda llm, samples: "A different wording")
    again = rec._a10(ctx)
    assert calls["llm"] == 1 and again["from_cache"] == 1 and again["llm_used"] is False
    assert {n["issue"]: n["name"] for n in again["names"]}["x:i2"] == "Fan trips"


def test_load_records_keeps_grouping_columns_plain(tmp_path):
    """Grouping on a category column returns combinations that never occur; site and unit must stay
    plain so method results are unchanged by the memory saving."""
    import json
    from dackar.knowledge_platform.pipeline.analyze import load_records
    (tmp_path / "ingest").mkdir()
    pd.DataFrame({"canonical_id": ["a", "b"], "site": ["A", "B"], "unit": ["1", None], "text": ["x", "y"],
                  "entry_type": ["T", "T"], "author": ["u1", "u2"]}).to_parquet(tmp_path / "ingest" / "log.parquet")
    (tmp_path / "ingest" / "ingest_report.json").write_text(json.dumps({"sources": [{"type": "operator_log", "output": "log.parquet"}]}))
    df = load_records(str(tmp_path))["operator_log"]
    assert "author" not in df.columns
    assert df["entry_type"].dtype.name == "category" and df["site"].dtype.name != "category"
    assert len(df.groupby(["site", "text"])) == 2            # no unobserved combinations


def test_issue_name_drafts_must_be_plain_english():
    from dackar.knowledge_platform.pipeline.methods import recurrence as rec

    class R:
        def __init__(self, name): self.content = '{"name": "%s"}' % name

    class LLM:
        def __init__(self, name): self.name = name
        def invoke(self, msgs): return R(self.name)

    assert rec._llm_name(LLM("Cooling Tower Fans Tripping"), ["x"]) == "Cooling Tower Fans Tripping"
    assert rec._llm_name(LLM("No. 1/2 Pump Bearing Alarms"), ["x"]) == "No. 1/2 Pump Bearing Alarms"
    assert rec._llm_name(LLM("泵频繁跳闸"), ["x"]) == ""


def test_a5_list_match_needs_the_system_code(tmp_path):
    """A short code is matched only within the record's own system: 'p1' in system 12340 is
    equipment 12340-p1, while 'p1' in a system not in the list matches nothing."""
    from dackar.knowledge_platform.pipeline.methods.core import _a5
    from dackar.knowledge_platform.protocol import Platform
    from dackar.knowledge_platform.protocol.stores import InMemoryContent, InMemoryGraph
    from dackar.knowledge_platform.pipeline.nodes import node_rows
    from dackar.knowledge_platform.protocol import ingest_envelope
    eq = pd.DataFrame({"source_id": ["12340-p1", "12340-p2", "56780-p1"], "name": ["pump 1", "pump 2", "other pump"],
                       "canonical_id": ["c:equipment_master:a", "c:equipment_master:b", "c:equipment_master:c"],
                       "source_file": "f", "source_row": [0, 1, 2]})
    d = pd.to_datetime(["2020-01-01", "2020-03-01", "2020-05-01", "2020-07-01"])
    log = pd.DataFrame({"canonical_id": [f"c:operator_log:{i}" for i in range(4)], "site": "S",
                        "text": ["P1 tripped", "p1 and p2 tripped", "p1 tripped", "p1 tripped again"],
                        "attr.loge_sci": ["12340", "12340", "99999", "56780"], "text_hash": ["h0", "h1", "h2", "h3"],
                        "date": d, "timestamp": d, "has_text": True, "source_file": "f", "source_row": range(4)})
    units = pd.DataFrame({"site": "S", "text": log["text"], "text_hash": log["text_hash"],
                          "dates": [[x] for x in d], "first": d})
    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    rows, _ = node_rows("equipment_master", eq, {})
    plat.persist_many("element_usage", rows, ingest_envelope("r1"))
    plat.persist_many("log_entry", log.drop(columns=["text"]), ingest_envelope("r1"))   # nodes only
    prof = load_profile()
    prof["equipment_ids"] = {"mode": "list_match", "system_attribute": "loge_sci", "min_entries": 1, "min_months": 1}
    ctx = Context(str(tmp_path), "r1", prof, {"operator_log": log, "equipment_master": eq}, platform=plat,
                  data={"problem_units": units})
    out = _a5(ctx)
    L = ctx.data["equipment_links"]
    assert sorted(zip(L["record"], L["tag"])) == [("c:operator_log:0", "12340-p1"), ("c:operator_log:1", "12340-p1"),
                                                  ("c:operator_log:1", "12340-p2"), ("c:operator_log:3", "56780-p1")]
    assert out["records_linked"] == 3 and out["basis"] == "exact_id"      # record 2's system is not in the list
    e = plat.graph.edges[("mentions_element", "c:operator_log:0", "c:element:12340-p1")]
    assert e["prov_basis"] == "exact_id"
    assert {r["tag"]: r["description"] for r in out["top"]["S"]}["12340-p1"] == "pump 1"


def test_load_records_concatenates_several_sources_of_one_type(tmp_path):
    import json
    from dackar.knowledge_platform.pipeline.analyze import load_records
    (tmp_path / "ingest").mkdir()
    pd.DataFrame({"canonical_id": ["a"], "source_id": ["T1"]}).to_parquet(tmp_path / "ingest" / "e1.parquet")
    pd.DataFrame({"canonical_id": ["b", "c"], "source_id": ["T2", "T3"]}).to_parquet(tmp_path / "ingest" / "e2.parquet")
    (tmp_path / "ingest" / "ingest_report.json").write_text(json.dumps({"sources": [
        {"type": "equipment_master", "output": "e1.parquet"}, {"type": "equipment_master", "output": "e2.parquet"}]}))
    assert list(load_records(str(tmp_path))["equipment_master"]["source_id"]) == ["T1", "T2", "T3"]


def _structure_ctx(tmp_path):
    from dackar.knowledge_platform.pipeline.runner import Context
    d = pd.to_datetime
    recs = {
        "sensor_anomaly": pd.DataFrame({"canonical_id": ["a1", "a2", "a3"], "variable": ["T_P1", "T_P1", "AIR"],
                                        "date": d(["2020-01-10", "2021-06-01", "2020-01-10"]),
                                        "end": d(["2020-01-11", "2021-06-01", "2020-01-10"])}),
        "monitored_variable": pd.DataFrame({"source_id": ["T_P1", "AIR"], "equipment_ref": ["P1", "BAY"]}),
        "topology_edge": pd.DataFrame({"from_id": ["P1", "P1", "SYS"], "to_id": ["V1", "P1", "P1"]}),
        "system": pd.DataFrame({"source_id": ["SYS"]}),
        "equipment_master": pd.DataFrame({"source_id": ["P1", "V1", "BAY"], "name": ["pump", "valve", "bay"]}),
        "operator_log": pd.DataFrame({"canonical_id": ["l1", "l2"], "date": d(["2020-01-12", "2020-01-09"])}),
        "work_order": pd.DataFrame({"canonical_id": ["w1"], "date": d(["2021-03-01"])}),
    }
    ctx = Context(str(tmp_path), "r", load_profile(), recs)
    ctx.data["equipment_links"] = pd.DataFrame({"record": ["l1", "l2"], "tag": ["P1", "V1"]})
    ctx.data["document_equipment_links"] = {"work_order": pd.DataFrame({"record": ["w1"], "tag": ["P1"], "unit": [None]})}
    ctx.profile["corroboration"] = {"days_before": 7, "days_after": 7}
    return ctx


def test_a13_separates_own_equipment_from_neighbours(tmp_path):
    from dackar.knowledge_platform.pipeline.methods.structure import _a13
    out = _a13(_structure_ctx(tmp_path))
    assert out["anomalies"] == 3 and out["corroborated"] == 1 and out["neighbour_only"] == 0
    chain = out["chains"][0]
    assert chain["anomaly"] == "a1" and chain["records"] == {"operator_log": 1}       # l1 on P1, 2 days after
    assert chain["neighbour_records"] == {"operator_log": 1}                           # l2 on neighbour V1
    by = {v["variable"]: v for v in out["by_variable"]}
    assert by["AIR"]["corroborated"] == 0 and by["T_P1"]["anomalies"] == 2            # a2: w1 is 3 months early


def test_a14_ranks_hubs_by_own_records_and_skips_systems(tmp_path):
    from dackar.knowledge_platform.pipeline.methods.structure import _a14
    out = _a14(_structure_ctx(tmp_path))
    assert [h["tag"] for h in out["hubs"]][:2] == ["P1", "V1"]                         # SYS is a container
    assert out["hubs"][0]["records_own"] == {"operator_log": 1, "work_order": 1, "condition_report": 0}
    assert out["equipment_with_records"] == 2


def test_a3_only_where_limits_the_problem_view_to_flagged_records():
    from dackar.knowledge_platform.pipeline.methods.core import _a3
    df = pd.DataFrame({"site": ["S"] * 4, "date": pd.to_datetime(["2020-01-01"] * 4), "has_text": True,
                       "text": ["PUMP A TRIPPED ON LOW FLOW", "PUMP A TRIPPED ON LOW FLOW", "FAN B TRIPPED ON OVERLOAD",
                                "ROUTINE ROUND COMPLETED OK"],
                       "text_hash": ["a", "a", "b", "c"], "attr.sys_flag": [False, True, False, True]})
    prof = load_profile()
    ctx = Context(run_dir="", run_id="t", profile=prof, records={"operator_log": df})
    assert _a3(ctx)["kept"] == 2                                    # both trips, no restriction
    prof["problem_filter"] = dict(prof["problem_filter"], only_where="sys_flag")
    ctx = Context(run_dir="", run_id="t", profile=prof, records={"operator_log": df})
    out = _a3(ctx)
    assert out["kept"] == 1 and out["only_where"] == "sys_flag"     # one of its two records is flagged
    assert ctx.data["problem_units"]["text"].tolist() == ["PUMP A TRIPPED ON LOW FLOW"]
    prof["problem_filter"]["only_where"] = "no_such_flag"
    with pytest.raises(ValueError, match="no attribute"):
        _a3(Context(run_dir="", run_id="t", profile=prof, records={"operator_log": df}))


def test_a8_sets_aside_log_entries_missing_a_required_field(tmp_path, monkeypatch):
    """As the load does: a log entry with no date is not written to the graph, and is counted."""
    import numpy as np
    from dackar.knowledge_platform.pipeline import load as L
    from dackar.knowledge_platform.pipeline.methods.embed import _a8
    from dackar.knowledge_platform.protocol import Platform
    from dackar.knowledge_platform.protocol.stores import InMemoryContent, InMemoryGraph

    def fake_embedder(model=None):
        def embed(texts):
            return np.ones((len(texts), 4), dtype="float32")
        embed.failed = 0
        return embed
    monkeypatch.setattr(L, "ollama_embedder", fake_embedder)
    df = pd.DataFrame({"canonical_id": ["c:operator_log:0", "c:operator_log:1"], "site": ["S", "S"],
                       "date": [pd.Timestamp("2020-01-01"), pd.NaT], "has_text": True,
                       "text": ["PUMP A TRIPPED ON LOW FLOW", "PUMP B TRIPPED ON LOW FLOW"],
                       "text_hash": ["a", "b"], "source_type": "c", "source_file": "f", "source_row": [0, 1]})
    prof = load_profile()
    prof["embeddings"] = {"model": "x", "scope": "all"}
    plat = Platform(InMemoryGraph(), InMemoryContent(), str(tmp_path / "run"), "r1")
    out = _a8(Context(run_dir=str(tmp_path / "run"), run_id="r1", profile=prof, records={"operator_log": df}, platform=plat))
    assert out["set_aside_missing_required"] == 1 and plat.graph.count() == 1
