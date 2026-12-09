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
    monkeypatch.setattr(rec, "_esoms", lambda m: type("B", (), {"mask": staticmethod(lambda t, n: t)}))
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
