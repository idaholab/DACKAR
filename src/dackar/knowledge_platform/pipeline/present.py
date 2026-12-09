"""Present (phase 5): build the plant dashboard from saved findings and the stores.

The page is a frame (``panels/page.html``) plus one folder per panel (``panels/<name>/``, see
``panels/__init__.py``). Each panel names the findings it needs; a panel whose findings are missing is
left off the page and listed as skipped on the coverage panel. Section marks are numbered from the
panels shown.
The page data (``D``) is built only from findings files (counts, no text) plus sample texts fetched
from Chroma by text hash at build time, with personnel ids masked. No notebook is run here.

Issue names come from A10: a reviewed name (``human_confirmed``) is shown as is; a model draft is
shown marked "draft name"; an issue with no name is marked "unnamed". Merging issues (giving them the
same reviewed name) and leaving issues out (``issue_excluded``) are the reviewer's decisions.

Run:  python -m dackar.knowledge_platform.pipeline.present <run_dir> <profile.yaml> [out.html]
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .profile import load_profile

PANEL_DIR = Path(__file__).resolve().parents[1] / "panels"
PAGE = PANEL_DIR / "page.html"


@dataclass
class Panel:
    name: str
    needs: List[str]
    order: int
    key: Optional[str]
    data: Optional[Callable]
    mark: Optional[str]
    subof: Optional[str]
    html: str
    js: str


def load_panels(root: Path = PANEL_DIR) -> Dict[str, Panel]:
    """Every panel folder, in page order (``ORDER``)."""
    out = []
    for d in sorted(p for p in root.iterdir() if (p / "panel.py").exists()):
        spec = importlib.util.spec_from_file_location(f"dackar_panel_{d.name}", d / "panel.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        js = d / "panel.js"
        out.append(Panel(d.name, list(mod.NEEDS), int(mod.ORDER), getattr(mod, "KEY", None), getattr(mod, "data", None),
                         getattr(mod, "MARK", None), getattr(mod, "SUBOF", None),
                         (d / "panel.html").read_text(), js.read_text() if js.exists() else ""))
    return {p.name: p for p in sorted(out, key=lambda p: p.order)}


PANELS = load_panels()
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


def build_data(F: Dict[str, Any], profile, text: TextSource) -> Dict[str, Any]:
    """The page data object, from findings: the page-wide parts here, each panel's part from its folder."""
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
                     "wo_texts": (a7 or {}).get("wo_texts", 0), "recurrence": (a3 or {}).get("kept", 0),
                     "problem_scope": (profile.get("dashboard") or {}).get("problem_scope", "")}
    # each panel's own data, for the panels whose findings exist
    for p in PANELS.values():
        if p.data is None or p.key in D or _missing(F, p):
            continue
        v = p.data(F, profile, sites, text)
        if v is not None:
            D[p.key] = v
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
        scope = (profile.get("dashboard") or {}).get("problem_scope")
        left_out = "routine status lines and negated wording are" if F["A3"].get("flag_status_record") is not None \
            else "negated wording is"
        b.append(f"<b>Problems only:</b> the problem lists read {scope + ' ' if scope else ''}entries with a problem word "
                 f"(trip, failed, leak, vibration, erratic, would not, …); {left_out} left out.")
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


def _missing(F: Dict[str, Any], p: Panel) -> List[str]:
    return [m for m in p.needs if not _have(F, m)]


def _order(names: List[str], profile) -> List[str]:
    """The profile's ``dashboard.panel_order`` first, in its order; then the other panels, in page order."""
    first = [p for p in ((profile.get("dashboard") or {}).get("panel_order") or []) if p in names]
    return first + [p for p in names if p not in first]


def _marks(shown: List[str]) -> Dict[str, str]:
    """Section marks from the panels shown: the coverage panel is 0, the rest 1, 2, ...; a sub-section
    (``SUBOF``) right after its parent gets the parent's mark and a letter ("6b")."""
    out, n, prev = {}, 0, None
    for name in shown:
        p = PANELS[name]
        if p.mark:
            out[name] = p.mark
        elif name == "coverage":
            out[name] = "0"
        elif p.subof and p.subof == prev and p.subof in out:
            out[name] = out[p.subof] + "b"
        else:
            n += 1
            out[name] = str(n)
        prev = name
    return out


def render(D: Dict[str, Any], F: Dict[str, Any], profile, page: Path = PAGE) -> str:
    skipped, shown = [], []
    for name in _order(list(PANELS), profile):
        p = PANELS[name]
        miss = _missing(F, p) or ([] if p.key is None or p.key in D else ["(no data)"])
        if miss:
            skipped.append({"panel": name, "missing": miss})
        else:
            shown.append(name)
    skipped.sort(key=lambda x: PANELS[x["panel"]].order)
    D["panels_skipped"] = skipped
    marks = _marks(shown)
    html = page.read_text()
    sections = "\n".join(PANELS[n].html.replace("{{mark}}", marks[n]) for n in shown)
    scripts = "\n".join("{\n" + PANELS[n].js + "}" for n in shown if PANELS[n].js)
    dash = profile.get("dashboard") or {}
    title = (D.get("text") or {}).get("h1") or dash.get("title", "Plant Record Readout")
    payload = json.dumps(D, default=str).replace("</", "<\\/")
    # one pass over the frame's placeholders, so text inside a panel or the data is never read as one
    fill = {"/*__TITLE__*/": re.sub(r":.*$", "", title).strip() or "Plant Record Readout",
            "<!--__PANELS__-->": sections, "/*__SCRIPTS__*/": scripts, "/*__DATA__*/": payload}
    return re.sub("|".join(re.escape(k) for k in fill), lambda m: fill[m.group(0)], html)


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
