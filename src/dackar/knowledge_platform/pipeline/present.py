"""Present (phase 5): build the plant dashboard from saved findings and the stores.

Each panel names the methods whose findings it needs (``PANELS``). A panel whose findings are missing
is dropped from the page, markup and script together, and listed as skipped on the coverage panel.
The page data (``D``) is built only from findings files (counts, no text) plus sample texts fetched
from Chroma by text hash at build time, with personnel ids masked. No notebook is run here.

Issue names come from A10: a reviewed name (``human_confirmed``) is shown as is; a model draft is
shown marked "draft name"; an issue with no name is marked "unnamed". Merging issues (giving them the
same reviewed name) and leaving issues out (``issue_excluded``) are the reviewer's decisions.

Run:  python -m dackar.knowledge_platform.pipeline.present <run_dir> <profile.yaml> [out.html]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .profile import load_profile

PAGE = Path(__file__).resolve().parents[1] / "panels" / "plant_page.html"

# panel -> methods whose findings it needs (rule §2f-4, applied to presentation)
PANELS = {
    "coverage": ["A1", "A3"], "practice": ["A1b"], "content": ["A1b"], "worked_example": ["A7"],
    "recurring": ["A9", "A10"], "monitored": ["A9", "A10"], "entities": ["A12"], "equipment_ids": ["A5"],
    "fact_or_guess": ["A6"], "causes": ["A11"], "ask": ["A1b"], "method": ["A3", "A9", "A11"],
}
PERSON_ID_RE = re.compile(r"\b[A-Z]\d{6}\b|\b[A-Z]{4}\d{2}\b")
PERSON_NAME_RE = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+(?= is the dedicated| was the dedicated| notified| reported)"
                            r"|(?<=\bverified by )[A-Z][a-z]+(?: [A-Z][a-z]+)?|(?<=\bVerified by )[A-Z][a-z]+(?: [A-Z][a-z]+)?")


def mask(text: str, maxlen: int = 260) -> str:
    t = PERSON_NAME_RE.sub("[name]", PERSON_ID_RE.sub("[id]", str(text)))
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= maxlen else t[: maxlen - 1].rstrip() + "…"


def load_findings(run_dir: str) -> Dict[str, Any]:
    """The latest findings file per method code (``artifacts/findings/<code>_<producer>.json``)."""
    out: Dict[str, Any] = {}
    files = sorted(glob.glob(os.path.join(run_dir, "artifacts", "findings", "*.json")), key=os.path.getmtime)
    for f in files:
        out[os.path.basename(f).split("_", 1)[0]] = json.load(open(f))
    return out


class TextSource:
    """Sample texts by hash from the content store, masked; counts how many were missing."""

    def __init__(self, content, maxlen: int = 220):
        self.content, self.maxlen, self.missing = content, maxlen, 0
        self._cache: Dict[str, str] = {}

    def prefetch(self, hashes: List[str]) -> None:
        need = [h for h in dict.fromkeys(hashes) if h not in self._cache]
        for s in range(0, len(need), 5000):
            for h, row in self.content.get(need[s:s + 5000]).items():
                self._cache[h] = row["text"]

    def __call__(self, h: str, maxlen: Optional[int] = None) -> str:
        if h not in self._cache:
            self.missing += 1
            return "(text not in the store)"
        return mask(self._cache[h], maxlen or self.maxlen)


def _samples(xs: List[Dict[str, Any]], text: TextSource, maxlen: int) -> List[Dict[str, str]]:
    return [{"date": x["date"], "text": text(x["text_hash"], maxlen)} for x in xs]


def build_data(F: Dict[str, Any], profile, text: TextSource) -> Dict[str, Any]:
    """The page data object, from findings. Mirrors what build_esoms_dashboard.assemble() produced."""
    dash = profile.get("dashboard") or {}
    sites_names = profile.get("sites") or {}
    D: Dict[str, Any] = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
                         "site_names": sites_names, "panels_skipped": []}
    a1, sc = F.get("A1"), F.get("A1b")
    sites = sc["sites"] if sc else sorted((a1 or {}).get("sites", {}))
    D["sites"] = sites
    if sc:
        D.update(practice=sc["practice"], content=sc["content"], years=sc["years"], trend=sc["trend"])
        yrs = sorted(int(y) for y in sc["years"])
        D["headline"] = {"entries": int(sum(sc["practice"][s]["log entries"] for s in sites)),
                         "distinct": int(sum(sc["practice"][s]["distinct entries"] for s in sites)),
                         "work_orders": int(sum(sc["content"][s]["distinct work orders cited"] for s in sites)),
                         "year_first": yrs[0], "year_last": yrs[-1], "sites": len(sites)}
    a3, a7 = F.get("A3"), F.get("A7")
    D["coverage"] = {"all": D.get("headline", {}).get("entries", (a1 or {}).get("records", 0)),
                     "distinct": D.get("headline", {}).get("distinct", 0),
                     "wo_texts": (a7 or {}).get("wo_texts", 0), "recurrence": (a3 or {}).get("kept", 0)}

    if a7 and a7.get("worked_example"):
        w = dict(a7["worked_example"])
        w["samples"] = _samples(w["samples"], text, 200)
        w["title"] = (profile.get("worked_example") or {}).get("title", "")
        w.update(n_threads_event=a7["with_event"], n_event_first=a7["event_first"], n_precursor=a7["precursor_candidates"])
        D["hookA"] = w

    a9, a10, a11 = F.get("A9"), F.get("A10"), F.get("A11")
    if a9:
        D["hookB"] = _issue_lists(a9, a10, a11, a3, profile, sites, text)

    a5, a6, a12 = F.get("A5"), F.get("A6"), F.get("A12")
    if a12 and a6:
        D["ner"] = {s: {**a12["by_site"][s], **a6["by_site"][s]} for s in sites if s in a12["by_site"]}
        for s in D["ner"]:
            D["ner"][s]["offenders"] = D["ner"][s]["offenders"][:12]
            D["ner"][s]["pairs"] = D["ner"][s]["pairs"][:12]
    if a5:
        D["tags"] = {s: {"entries_with_tag": a5["units_with_id_by_site"].get(s, 0),
                         "entries": a5["units_by_site"].get(s, 0), "list_entries": a5["list_units_by_site"].get(s, 0),
                         "tags_recurring": a5["recurring_ids_by_site"].get(s, 0),
                         "top": [{**r, "samples": _samples(r["samples"], text, 200)} for r in a5["top"].get(s, [])]}
                     for s in sites}
    if a11:
        D["causal"] = {"sites": {s: {k: v for k, v in a11["by_site"][s].items()} for s in sites if s in a11["by_site"]},
                       "scope": a11["scope"], "read": a11["read"]}
    return D


def _issue_lists(a9, a10, a11, a3, profile, sites, text) -> Dict[str, Any]:
    """Top issues per site and kind, named from A10, with the reviewer's two decisions applied
    (both made at the A10 review point, rule §2f-3, never by the model):
    - **merge:** issues the reviewer gave the same name (``issue_names``) are pooled into one row;
    - **exclude:** issues listed under ``issue_excluded: {<issue id>: <reason>}`` are left out, and
      counted on the method panel by reason.
    """
    dash = profile.get("dashboard") or {}
    names = {n["issue"]: n for n in (a10 or {}).get("names", [])}
    causes = (a11 or {}).get("by_issue", {})
    reviewed = profile.get("issue_names") or {}
    excluded_cfg = profile.get("issue_excluded") or {}
    def per_site(key, default, site):
        v = dash.get(key, default)
        return int(v.get(site, default) if isinstance(v, dict) else v)    # one number, or one per site

    min_months = {"recurring problem": int(dash.get("recurring_min_months", 0)),
                  "monitored condition": int(dash.get("monitored_min_months", 0))}
    pool, excluded, hidden = {}, [], 0
    for i in sorted((x for x in a9["issue_list"] if not x["generic"]), key=lambda x: -x["score"]):
        if i["id"] in excluded_cfg:
            excluded.append({"site": i["site"], "reason": excluded_cfg[i["id"]], "texts": i["texts"]})
            continue
        if i["months"] < min_months.get(i["kind"], 0):
            hidden += 1                     # real, but under the page's minimum span; still in the graph
            continue
        if i["id"] in reviewed:
            label, basis = reviewed[i["id"]], "human_confirmed"
        else:
            nm = names.get(i["id"]) or {}
            label, basis = nm.get("name") or "", nm.get("basis") or ""
        # merge only on a reviewed name: a person decided these are the same problem
        key = (i["site"], i["kind"], label) if basis == "human_confirmed" else (i["site"], i["kind"], i["id"])
        pool.setdefault(key, []).append((i, label, basis))
    rows_by = {}
    for (site, kind, _), parts in pool.items():
        i0, label, basis = parts[0]
        quarters: Dict[str, int] = {}
        for i, _, _ in parts:
            for q, v in i["quarters"].items():
                quarters[q] = quarters.get(q, 0) + v
        cz = sorted([c for i, _, _ in parts for c in causes.get(i["issue"], [])], key=lambda c: -c["n"])[:3]
        rows_by.setdefault((site, kind), []).append({
            "issue": "+".join(i["id"] for i, _, _ in parts), "site": site, "kind": kind,
            "label": label or "Recurring entries", "name_basis": basis if label else "none",
            "auto_label": False, "merged_from": len(parts),
            "texts": sum(i["texts"] for i, _, _ in parts), "months": max(i["months"] for i, _, _ in parts),
            "first": i0["first"], "last": i0["last"], "wo": sum(i["wo"] for i, _, _ in parts),
            "score": max(i["score"] for i, _, _ in parts), "quarters": quarters, "causes": cz,
            "samples": _samples(i0["samples"], text, 220)})
    top = {}
    for s in sites:
        for kind, key, default in (("recurring problem", "recurring_per_site", 15),
                                   ("monitored condition", "monitored_per_site", 6)):
            top[f"{s}|{kind}"] = sorted(rows_by.get((s, kind), []), key=lambda r: -r["score"])[:per_site(key, default, s)]
    stats = {s: {"entries": (a3 or {}).get("kept_by_site", {}).get(s, 0),
                 "recurring": sum(1 for i in a9["issue_list"] if i["site"] == s and i["kind"] == "recurring problem"),
                 "monitored": sum(1 for i in a9["issue_list"] if i["site"] == s and i["kind"] == "monitored condition")}
             for s in sites}
    return {"top": top, "stats": stats, "excluded": excluded, "hidden_short": hidden, "min_months": min_months,
            "threshold": a9["threshold"], "min_gap": a9["min_gap_days"]}


def _hashes(F: Dict[str, Any]) -> List[str]:
    out = [x["text_hash"] for x in (F.get("A7") or {}).get("worked_example", {}).get("samples", [])]
    out += [x["text_hash"] for i in (F.get("A9") or {}).get("issue_list", []) for x in i.get("samples", [])]
    out += [x["text_hash"] for rows in (F.get("A5") or {}).get("top", {}).values() for r in rows for x in r.get("samples", [])]
    return out


def render(D: Dict[str, Any], F: Dict[str, Any], profile, page: Path = PAGE) -> str:
    html = page.read_text()
    skipped = []
    for panel, needs in PANELS.items():
        missing = [m for m in needs if m not in F]
        if missing:
            skipped.append({"panel": panel, "missing": missing})
            html = re.sub(rf"<!--panel:{panel}-->.*?<!--/panel:{panel}-->", "", html, flags=re.S)
            html = re.sub(rf"/\*panel:{panel}\*/.*?/\*/panel:{panel}\*/", "", html, flags=re.S)
    D["panels_skipped"] = skipped
    dash = profile.get("dashboard") or {}
    title = dash.get("title", "Plant Log Readout")
    html = html.replace("/*__TITLE__*/", re.sub(r":.*$", "", title).strip() or "Plant Log Readout")
    payload = json.dumps(D, default=str).replace("</", "<\\/")
    return html.replace("/*__DATA__*/", payload)


def present(run_dir: str, profile_path: str, out_path: Optional[str] = None) -> Dict[str, Any]:
    from .load import make_platform
    profile = load_profile(profile_path)
    F = load_findings(run_dir)
    plat = make_platform(run_dir, "present")
    text = TextSource(plat.content)
    text.prefetch(_hashes(F))
    D = build_data(F, profile, text)
    html = render(D, F, profile)
    assert "http://" not in html.split("<script>")[0] and "https://" not in html, "page must stay self-contained"
    out_path = out_path or os.path.join(run_dir, "artifacts", "dashboard.html")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(html)
    return {"out": out_path, "bytes": len(html), "panels_skipped": D["panels_skipped"],
            "samples_missing_text": text.missing, "findings": sorted(F)}


def main(argv: List[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    print(json.dumps(present(*argv), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
