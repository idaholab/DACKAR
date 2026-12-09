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
    "equipment_history": ["A5:list_match"], "corroboration": ["A13"], "network": ["A14"],
    "recurring": ["A9", "A10"], "monitored": ["A9", "A10"], "entities": ["A12"], "equipment_ids": ["A5:tag_shape"],
    "fact_or_guess": ["A6"], "causes": ["A11"], "ask": ["A1"], "method": ["A1"],
}
# Page wording a plant profile can override (``dashboard.text``); these defaults read for any plant.
DEFAULT_TEXT = {
    "eyebrow": "DACKAR · plant records",
    "h1": "Plant Record Readout: What the Records Already Show",
    "sub": "An analysis of the plant's own records: what they hold, which equipment and problems keep coming back, "
           "and how they connect. <b>This is not a root-cause analysis</b>: it shows what the record says, for engineers to review.",
    "lead": "<b>{entries}</b> log entries ({year_first}–{year_last}) were read, together with the plant's other records.",
    "leadnote": "Only {distinct} entries ({pct_distinct}%) are distinct text; the rest repeat. The problem lists look at the "
                "{recurrence} distinct entries that report a problem.",
    "source": "the plant's records listed in its manifest",
    "ask": "<p>Every count on this page comes from the records named below. They tell us <b>that</b> something keeps happening; "
           "they rarely say <b>why</b>, or whether the fix held. That is in the detailed work and condition records.</p>",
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
    if a1 and not sc:                                     # headline from A1 when no site comparison ran
        yrs = sorted(int(y) for s in sites for y in (a1.get("sites") or {}).get(s, {}).get("years", {}))
        D["headline"] = {"entries": int(a1.get("records", 0)), "distinct": int(a1.get("distinct_text", 0)),
                         "work_orders": 0, "year_first": yrs[0] if yrs else None, "year_last": yrs[-1] if yrs else None,
                         "sites": len(sites)}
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
    if a5 and a5.get("mode") == "list_match":
        D["equipment_history"] = {
            "records_linked": a5["records_linked"], "tags_linked": a5["tags_linked"],
            "documents_linked": a5.get("documents_linked", {}), "scope": a5.get("scope", "problem"),
            "recurring": {s: a5["recurring_ids_by_site"].get(s, 0) for s in sites},
            "top": {s: [{**r, "samples": _samples(r["samples"], text, 200)} for r in a5["top"].get(s, [])] for s in sites},
            "documents_by_tag": a5.get("documents_by_tag") or _documents_by_tag(F),
            "note": ((profile.get("dashboard") or {}).get("notes") or {}).get("equipment_history", "")}
    if F.get("A13"):
        D["corroboration"] = F["A13"]
    if F.get("A14"):
        D["network"] = F["A14"]
    D["coverage_rows"] = _coverage_rows(D)
    D["text"] = _page_text(D, profile)
    D["chips"] = _chips(D)
    D["method"] = _method_bullets(D, F, profile)
    return D


def _coverage_rows(D: Dict[str, Any]) -> List[List[Any]]:
    """[label, count, what] per reading scope on the page; CV.all is the denominator."""
    CV, rows = D.get("coverage") or {}, []
    if CV.get("all"):
        rows.append(["Counts and logging practice", CV["all"], "every log entry"])
    eh = D.get("equipment_history")
    if eh:
        n = CV.get("distinct") or CV.get("all")
        rows.append(["Equipment history", n if eh.get("scope") == "all" else CV.get("recurrence", 0),
                     "distinct entries read for equipment names"])
    if D.get("hookA") and CV.get("wo_texts"):
        rows.append(["Work-order threads (worked example)", CV["wo_texts"], "distinct entries that cite a work order"])
    if CV.get("recurrence"):
        rows.append(["Problems, equipment terms, causes", CV["recurrence"], "distinct entries that report a problem"])
    return rows


def _documents_by_tag(F: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Work orders and condition reports per listed tag, from A14's per-equipment counts."""
    out = {}
    for h in (F.get("A14") or {}).get("hubs", []):
        out[h["tag"]] = {"work_order": h["records_own"]["work_order"], "condition_report": h["records_own"]["condition_report"]}
    return out


def _page_text(D: Dict[str, Any], profile) -> Dict[str, str]:
    H, CV = D.get("headline") or {}, D.get("coverage") or {}
    vals = {"entries": f"{H.get('entries', 0):,}", "distinct": f"{H.get('distinct', 0):,}",
            "pct_distinct": round(100 * H["distinct"] / H["entries"]) if H.get("entries") else 0,
            "work_orders": f"{H.get('work_orders', 0):,}", "sites": H.get("sites", 0),
            "year_first": H.get("year_first", ""), "year_last": H.get("year_last", ""),
            "recurrence": f"{CV.get('recurrence', 0):,}"}
    text = {**DEFAULT_TEXT, **((profile.get("dashboard") or {}).get("text") or {})}
    return {k: (v.format(**vals) if isinstance(v, str) else v) for k, v in text.items()}


def _chips(D: Dict[str, Any]) -> List[List[str]]:
    """Headline numbers, from what is on the page."""
    H, out = D.get("headline") or {}, []
    if H.get("entries"):
        out += [[f"{H['entries']:,}", "log entries"], [f"{H['distinct']:,}", "distinct entries"]]
    if H.get("work_orders"):
        out.append([f"{H['work_orders']:,}", "work orders cited"])
    eh = D.get("equipment_history")
    if eh:
        out += [[f"{eh['tags_linked']:,}", "listed components named"],
                [f"{sum(eh['recurring'].values()):,}", "recurring components"]]
    if D.get("corroboration"):
        c = D["corroboration"]
        out.append([f"{c['corroborated']} / {c['anomalies']}", "sensor anomalies backed by records"])
    B = D.get("hookB")
    if B:
        out += [[f"{sum(B['stats'][s]['recurring'] for s in B['stats']):,}", "recurring problems"],
                [f"{sum(B['stats'][s]['monitored'] for s in B['stats']):,}", "monitored conditions"]]
    return out


def _method_bullets(D: Dict[str, Any], F: Dict[str, Any], profile) -> List[str]:
    """How to read the page: one bullet per method that ran, in plain words."""
    H, b = D.get("headline") or {}, []
    src = (D.get("text") or {}).get("source", DEFAULT_TEXT["source"])
    if H.get("entries"):
        b.append(f"<b>Source:</b> {src}; {H['entries']:,} log entries, {H.get('year_first')}–{H.get('year_last')}.")
    if "A3" in F:
        b.append("<b>Problems only:</b> the problem lists read entries with a problem word (trip, failed, leak, vibration, erratic, "
                 "would not, …); routine status lines and negated wording are left out.")
    if D.get("hookB"):
        B = D["hookB"]
        b.append(f"<b>Same meaning:</b> entries are compared with a text-embedding model; a similarity of at least {B['threshold']} "
                 "counts as \"the same problem\", logged at least " f"{B['min_gap']} days apart. Recurrence means logged again: read it as leads to check.")
        ex: Dict[str, int] = {}
        for x in B.get("excluded", []):
            ex[x["reason"]] = ex.get(x["reason"], 0) + x["texts"]
        if ex:
            b.append("<b>Left out of the lists</b> by a reviewer: " + "; ".join(f"{k} ({v:,} entries)" for k, v in ex.items()) + ".")
        b.append("<b>Issue names</b> marked \"draft name\" were written by a local language model and not yet reviewed; the others were reviewed by a person.")
    if D.get("causal"):
        b.append(f"<b>Stated causes</b> come from DACKAR's causal extractor with a local language model; no text leaves this machine. "
                 f"It read {D['causal']['read']:,} cause-stating entries. It records what was written, not a verified cause.")
    eh = D.get("equipment_history")
    if eh:
        b.append("<b>Equipment</b> is matched against the plant's equipment list: a short code in a log entry is read with the entry's "
                 "system code (the same code means different equipment in different systems); work and condition records match "
                 "where they write the full tag, with or without a unit number.")
    elif D.get("tags"):
        b.append("<b>Equipment IDs</b> are found by their written shape (letters, dash, digits: P-123A, CV-12345, 2R-34, 12B-AB).")
    if D.get("corroboration"):
        c = D["corroboration"]
        b.append(f"<b>Corroboration:</b> each sensor anomaly is traced to the equipment its variable monitors; records about that "
                 f"equipment within {c['window_days'][0]} days before to {c['window_days'][1]} days after count as corroboration. "
                 "Records about a neighbouring component are counted separately.")
    if D.get("ner"):
        b.append("<b>Equipment and failure terms</b> come from DACKAR's rule-based entity recognition with its general keyword library; "
                 "they name equipment types, not specific equipment.")
    b.append("<b>Personnel identifiers</b> (user ids, personnel codes, names) are masked in the sample entries.")
    return b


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


def _have(F: Dict[str, Any], need: str) -> bool:
    """A need is a method code, or ``code:mode`` for a method that ran in a given mode (A5)."""
    code, _, mode = need.partition(":")
    if code not in F:
        return False
    return not mode or (F[code].get("mode") or "tag_shape") == mode


def _reorder(html: str, order: List[str]) -> str:
    """Put the listed panels' sections first, in that order (scripts keep their order: they are
    independent blocks). Unlisted panels follow in template order."""
    blocks = {m.group(1): m.group(0) for m in re.finditer(r"<!--panel:(\w+)-->.*?<!--/panel:\1-->", html, flags=re.S)}
    present_ = [p for p in order if p in blocks]
    if not present_:
        return html
    first = min(html.index(blocks[p]) for p in blocks)
    body = html
    for p in blocks:
        body = body.replace(blocks[p], "", 1)
    rest = [p for p in blocks if p not in present_]
    return body[:first] + "".join(blocks[p] for p in present_ + rest) + body[first:]


def render(D: Dict[str, Any], F: Dict[str, Any], profile, page: Path = PAGE) -> str:
    html = page.read_text()
    skipped = []
    for panel, needs in PANELS.items():
        missing = [m for m in needs if not _have(F, m)]
        if missing:
            skipped.append({"panel": panel, "missing": missing})
            html = re.sub(rf"<!--panel:{panel}-->.*?<!--/panel:{panel}-->", "", html, flags=re.S)
            html = re.sub(rf"/\*panel:{panel}\*/.*?/\*/panel:{panel}\*/", "", html, flags=re.S)
    D["panels_skipped"] = skipped
    dash = profile.get("dashboard") or {}
    if dash.get("panel_order"):
        html = _reorder(html, dash["panel_order"])
    title = (D.get("text") or {}).get("h1") or dash.get("title", "Plant Record Readout")
    html = html.replace("/*__TITLE__*/", re.sub(r":.*$", "", title).strip() or "Plant Record Readout")
    payload = json.dumps(D, default=str).replace("</", "<\\/")
    return html.replace("/*__DATA__*/", payload)


def present(run_dir: str, profile_path: str, out_path: Optional[str] = None,
            findings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the page from ``findings`` (one run's, as ``run.py`` passes them), else from the latest
    findings files on disk."""
    from .load import make_platform
    profile = load_profile(profile_path)
    F = findings if findings is not None else load_findings(run_dir)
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
