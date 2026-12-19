"""Phase 5: the page builder, on synthetic findings (no stores, no plant data)."""
import json
import re

from dackar.knowledge_platform.panels.common import issue_lists as _issue_lists
from dackar.knowledge_platform.pipeline import present
from dackar.knowledge_platform.pipeline.present import PANELS, build_data, load_panels, mask, render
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


def _page(F, profile=None):
    profile = profile or load_profile()
    html = render(build_data(F, profile, Text()), F, profile)
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    return html, data, re.findall(r'<span class="tag">([^<]*)</span><h2>([^<]*)</h2>', html)


A1 = {"records": 10, "sites": {"A": {"years": {"2020": 10}}}, "distinct_text": 8}
A3 = {"kept": 4, "kept_by_site": {"A": 4}}
A6 = {"by_site": {"A": {"units": 4, "cause": 2, "cause_hedged": 1, "hedged": 1, "hedged_dackar": 1}}}
A12 = {"by_site": {"A": {"entries": 4, "with_equipment": 3, "with_failure": 2, "offenders": [], "pairs": []}}}


def test_panels_without_findings_are_left_off_and_listed():
    F = {"A1": A1, "A3": A3}
    html, data, sections = _page(F)
    assert 'id="coverage"' in html and 'id="recurring"' not in html and 'id="catab"' not in html
    assert {p["panel"] for p in data["panels_skipped"]} == {n for n, p in PANELS.items() if set(p.needs) - set(F)}
    assert [m for m, _ in sections] == ["0", "1", "i"]          # coverage, the ask, how to read: numbered as shown


def test_a_panel_needing_two_methods_waits_for_both():
    _, data, _ = _page({"A1": A1, "A3": A3, "A6": A6})          # A6 without A12: no fact-or-guess panel
    assert "fact_or_guess" in {p["panel"] for p in data["panels_skipped"]} and "ner" not in data
    _, data, sections = _page({"A1": A1, "A3": A3, "A6": A6, "A12": A12})
    assert [t for _, t in sections][1:3] == [PANELS["entities"].html.split("<h2>")[1].split("</h2>")[0],
                                             PANELS["fact_or_guess"].html.split("<h2>")[1].split("</h2>")[0]]


def test_sub_sections_and_profile_order():
    F = {"A1": A1, "A3": A3, "A6": A6, "A12": A12,
         "A5": {"mode": "tag_shape", "units_with_id_by_site": {}, "units_by_site": {}, "list_units_by_site": {},
                "recurring_ids_by_site": {}, "top": {}}}
    _, _, sections = _page(F)
    assert [m for m, _ in sections] == ["0", "1", "1b", "2", "3", "i"]     # equipment IDs sit under entities
    prof = load_profile()
    prof["dashboard"] = {"panel_order": ["coverage", "entities", "fact_or_guess", "equipment_ids"]}
    _, _, sections = _page(F, prof)
    assert [m for m, _ in sections] == ["0", "1", "2", "3", "4", "i"]      # not right after its parent: its own number


def test_a_panel_is_added_by_adding_a_folder(tmp_path, monkeypatch):
    for n in ("coverage", "method"):
        d = tmp_path / n
        d.mkdir()
        for f in ("panel.py", "panel.html", "panel.js"):
            (d / f).write_text((present.PANEL_DIR / n / f).read_text())
    new = tmp_path / "hello"
    new.mkdir()
    (new / "panel.py").write_text('NEEDS = ["A1"]\nORDER = 5\nKEY = "hello"\n\ndef data(F, profile, sites, text):\n'
                                  '    return {"records": F["A1"]["records"]}\n')
    (new / "panel.html").write_text('<section><div class="sec-h"><span class="tag">{{mark}}</span><h2>Hello</h2></div>'
                                    '<div id="hello"></div></section>\n')
    (new / "panel.js").write_text('$("hello").textContent = fmt(D.hello.records);\n')
    monkeypatch.setattr(present, "PANELS", load_panels(tmp_path))
    html, data, sections = _page({"A1": A1, "A3": A3})
    assert sections == [("0", "What each section covers"), ("1", "Hello"), ("i", "How to read this page")]
    assert data["hello"] == {"records": 10} and '$("hello").textContent' in html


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
