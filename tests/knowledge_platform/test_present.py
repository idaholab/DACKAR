"""Phase 5: the page builder, on synthetic findings (no stores, no plant data)."""
import json
import re

from dackar.knowledge_platform.pipeline.present import PANELS, _issue_lists, build_data, mask, render
from dackar.knowledge_platform.pipeline.profile import load_profile


class Text:
    """Stand-in for TextSource."""
    missing = 0
    def __call__(self, h, maxlen=None): return f"text of {h} by A123456"


def issue(i, site="A", kind="recurring problem", score=1.0, texts=5):
    return {"issue": i, "id": f"p:issue:{i}", "site": site, "kind": kind, "texts": texts, "months": 6, "score": score,
            "generic": False, "first": "Jan 2020", "last": "Dec 2020", "quarters": {"2020-01": 2}, "wo": 1,
            "samples": [{"date": "2020-01-01", "text_hash": f"h{i}"}]}


A9 = {"issue_list": [issue("1", score=3), issue("2", score=2), issue("3", score=1), issue("4", kind="monitored condition")],
      "threshold": 0.9, "min_gap_days": 7}
A10 = {"names": [{"issue": "p:issue:1", "name": "Pump oil leaks", "basis": "model_asserted"},
                 {"issue": "p:issue:2", "name": "Oil top-ups", "basis": "model_asserted"}]}


def test_drafts_are_marked_and_unnamed_issues_say_so():
    out = _issue_lists(A9, A10, None, None, load_profile(), ["A"], Text())
    rows = {r["issue"]: r for r in out["top"]["A|recurring problem"]}
    assert rows["p:issue:1"]["name_basis"] == "model_asserted" and rows["p:issue:1"]["label"] == "Pump oil leaks"
    assert rows["p:issue:3"]["name_basis"] == "none"
    assert rows["p:issue:1"]["samples"][0]["text"] == "text of h1 by A123456"     # masking happens in TextSource


def test_reviewer_merges_by_name_and_excludes_by_id():
    prof = load_profile()
    prof["issue_names"] = {"p:issue:1": "Pump oil leaks", "p:issue:2": "Pump oil leaks"}
    prof["issue_excluded"] = {"p:issue:3": "grid notices"}
    out = _issue_lists(A9, A10, None, None, prof, ["A"], Text())
    rows = out["top"]["A|recurring problem"]
    assert len(rows) == 1 and rows[0]["merged_from"] == 2 and rows[0]["texts"] == 10
    assert rows[0]["name_basis"] == "human_confirmed" and rows[0]["quarters"] == {"2020-01": 4}
    assert out["excluded"] == [{"site": "A", "reason": "grid notices", "texts": 5}]


def test_model_drafts_with_the_same_name_are_not_merged():
    a10 = {"names": [{"issue": "p:issue:1", "name": "Same", "basis": "model_asserted"},
                     {"issue": "p:issue:2", "name": "Same", "basis": "model_asserted"}]}
    rows = _issue_lists(A9, a10, None, None, load_profile(), ["A"], Text())["top"]["A|recurring problem"]
    assert [r["merged_from"] for r in rows] == [1, 1, 1]


def test_panels_without_findings_are_dropped_markup_and_script():
    F = {"A1": {"records": 1, "sites": {}}, "A3": {"kept": 1, "kept_by_site": {}}}
    D = build_data(F, load_profile(), Text())
    html = render(D, F, load_profile())
    assert "<!--panel:coverage-->" in html and "/*panel:coverage*/" in html
    for p in ("recurring", "causes", "equipment_ids"):
        assert f"<!--panel:{p}-->" not in html and f"/*panel:{p}*/" not in html
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    assert {p["panel"] for p in data["panels_skipped"]} == {p for p, need in PANELS.items() if set(need) - set(F)}


def test_mask_removes_personnel_ids_and_names():
    assert mask("Done by A123456 and ABCD12. Verified by Jane Doe.") == "Done by [id] and [id]. Verified by [name]."


def test_per_site_list_sizes_and_minimum_span():
    prof = load_profile()
    prof["dashboard"] = {"recurring_per_site": {"A": 1, "B": 2}, "recurring_min_months": 7}
    a9 = {"issue_list": [dict(issue("1", score=3), months=8), dict(issue("2", score=2), months=8),
                         dict(issue("3", score=1), months=5)], "threshold": 0.9, "min_gap_days": 7}
    out = _issue_lists(a9, None, None, None, prof, ["A"], Text())
    assert [r["issue"] for r in out["top"]["A|recurring problem"]] == ["p:issue:1"]     # size 1 at site A
    assert out["hidden_short"] == 1                                                    # issue 3: 5 months
