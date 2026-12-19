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
    """
    One dashboard panel, as read from its folder.

    Args:
        name: str, the folder name
        needs: list, the findings it needs (method codes, or ``code:mode``)
        order: int, its place on the page
        key: str or None, its key in the page data; None when the page builder fills its data
        data: callable or None, ``data(F, profile, sites, text)`` returning its data, or None
        mark: str or None, a fixed section mark, or None to number it
        subof: str or None, the panel it is a sub-section of, or None
        html: str, its section (``panel.html``)
        js: str, its script (``panel.js``), empty when it has none
    """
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
    """
    Every panel folder, in page order (``ORDER``).

    A folder is a panel when it holds a ``panel.py``; its module is imported from that file.

    Args:
        root: Path, optional, the folder that holds the panel folders

    Returns:
        panels: dict, panel name to Panel, in page order
    """
    out = []
    for d in sorted(p for p in root.iterdir() if (p / "panel.py").exists()):
        spec = importlib.util.spec_from_file_location(f"dackar_panel_{d.name}", d / "panel.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        js = d / "panel.js"
        out.append(Panel(d.name, list(mod.NEEDS), int(mod.ORDER), getattr(mod, "KEY", None), getattr(mod, "data", None),
                         getattr(mod, "MARK", None), getattr(mod, "SUBOF", None),
                         (d / "panel.html").read_text(encoding="utf-8"), js.read_text(encoding="utf-8") if js.exists() else ""))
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
    """
    A text with personnel ids and names masked, spaces collapsed, and cut to a length.

    Args:
        text: str, the text
        maxlen: int, optional, the longest text to return; a longer one is cut and ends in an ellipsis

    Returns:
        text: str, ids become ``[id]`` and names ``[name]``
    """
    t = PERSON_NAME_RE.sub("[name]", PERSON_ID_RE.sub("[id]", str(text)))
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= maxlen else t[: maxlen - 1].rstrip() + "…"


def load_findings(run_dir: str) -> Dict[str, Any]:
    """
    The latest findings file per method code (``artifacts/findings/<code>_<producer>.json``).

    Files are read oldest first, so for a code with several files the newest one wins.

    Args:
        run_dir: str, the run folder

    Returns:
        findings: dict, method code to its findings
    """
    out: Dict[str, Any] = {}
    files = sorted(glob.glob(os.path.join(run_dir, "artifacts", "findings", "*.json")), key=os.path.getmtime)
    for f in files:
        out[os.path.basename(f).split("_", 1)[0]] = json.load(open(f, encoding="utf-8"))
    return out


class TextSource:
    """
    Sample texts by hash from the content store, masked; counts how many were missing.

    Texts are fetched in advance with ``prefetch``, then read by calling the object with a hash.

    Args:
        content: InMemoryContent or ChromaContent, the content store (rows keyed by text hash)
        maxlen: int, optional, the default longest text to return
    """

    def __init__(self, content, maxlen: int = 220):
        self.content, self.maxlen, self.missing = content, maxlen, 0
        self._cache: Dict[str, str] = {}

    def prefetch(self, hashes: List[str]) -> None:
        """
        Fetch and keep the texts for these hashes, in batches of 5000.

        Hashes already kept are not fetched again; hashes not in the store are left out.

        Args:
            hashes: list, the text hashes
        """
        need = [h for h in dict.fromkeys(hashes) if h not in self._cache]
        for s in range(0, len(need), 5000):
            for h, row in self.content.get(need[s:s + 5000]).items():
                self._cache[h] = row["text"]

    def __call__(self, h: str, maxlen: Optional[int] = None) -> str:
        """
        The masked text for a hash.

        Args:
            h: str, the text hash
            maxlen: int, optional, the longest text to return; the default length when not given

        Returns:
            text: str, the masked text, or ``(text not in the store)`` when the hash was not
                fetched (counted in ``missing``)
        """
        if h not in self._cache:
            self.missing += 1
            return "(text not in the store)"
        return mask(self._cache[h], maxlen or self.maxlen)


def build_data(F: Dict[str, Any], profile, text: TextSource) -> Dict[str, Any]:
    """
    The page data object, from findings: the page-wide parts here, each panel's part from its folder.

    The sites come from A1b when it ran, else from A1. The headline counts come from A1b, or from
    A1 when A1b did not run. A panel's ``data`` is called only when its findings exist and its key
    is not filled yet; a None result leaves the key out.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile
        text: TextSource, the sample texts by hash

    Returns:
        D: dict, the page data: ``generated``, ``site_names``, ``sites``, ``headline`` (when A1 or
            A1b ran), ``coverage``, the A1b site comparison (``practice``, ``content``, ``years``,
            ``trend``) when it ran, each panel's data under its key, ``coverage_rows``, ``text``,
            ``chips``, ``method`` and an empty ``panels_skipped`` (filled by ``render``)
    """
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
    """
    One row per reading scope on the page; ``CV.all`` is the denominator.

    Args:
        D: dict, the page data (``coverage``, and the panel data it looks for)

    Returns:
        rows: list, ``[label, count, what]`` per scope shown on the page
    """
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
    """
    The page wording: ``DEFAULT_TEXT`` with the profile's ``dashboard.text`` over it, filled in.

    Each string has its ``{entries}``, ``{distinct}``, ``{pct_distinct}``, ``{work_orders}``,
    ``{sites}``, ``{year_first}``, ``{year_last}`` and ``{recurrence}`` placeholders filled from
    the headline and coverage counts.

    Args:
        D: dict, the page data (``headline``, ``coverage``)
        profile: Profile, the plant profile

    Returns:
        text: dict, text key (``eyebrow``, ``h1``, ``lead``, ...) to its wording
    """
    H, CV = D.get("headline") or {}, D.get("coverage") or {}
    vals = {"entries": f"{H.get('entries', 0):,}", "distinct": f"{H.get('distinct', 0):,}",
            "pct_distinct": round(100 * H["distinct"] / H["entries"]) if H.get("entries") else 0,
            "work_orders": f"{H.get('work_orders', 0):,}", "sites": H.get("sites", 0),
            "year_first": H.get("year_first", ""), "year_last": H.get("year_last", ""),
            "recurrence": f"{CV.get('recurrence', 0):,}"}
    text = {**DEFAULT_TEXT, **((profile.get("dashboard") or {}).get("text") or {})}
    return {k: (v.format(**vals) if isinstance(v, str) else v) for k, v in text.items()}


def _chips(D: Dict[str, Any]) -> List[List[str]]:
    """
    Headline numbers, from what is on the page.

    Args:
        D: dict, the page data

    Returns:
        chips: list, ``[number, label]`` per headline number, the number already formatted
    """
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
    """
    How to read the page: one bullet per method that ran, in plain words.

    Args:
        D: dict, the page data (with ``text`` already set)
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (``dashboard.problem_scope``)

    Returns:
        bullets: list, one HTML string per bullet; the last one always says personnel
            identifiers are masked
    """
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
    """
    The text hashes of every sample the panels show (A7's worked example, A9's issues, A5's top rows).

    Args:
        F: dict, the findings, keyed by method code

    Returns:
        hashes: list, the text hashes, possibly with repeats
    """
    out = [x["text_hash"] for x in (F.get("A7") or {}).get("worked_example", {}).get("samples", [])]
    out += [x["text_hash"] for i in (F.get("A9") or {}).get("issue_list", []) for x in i.get("samples", [])]
    out += [x["text_hash"] for rows in (F.get("A5") or {}).get("top", {}).values() for r in rows for x in r.get("samples", [])]
    return out


def _have(F: Dict[str, Any], need: str) -> bool:
    """
    Whether a panel's need is met by the findings.

    A need is a method code, or ``code:mode`` for a method that ran in a given mode (A5). A
    finding with no ``mode`` counts as ``tag_shape``.

    Args:
        F: dict, the findings, keyed by method code
        need: str, a method code or ``code:mode``

    Returns:
        have: bool, True when the method ran (in that mode, when one is given)
    """
    code, _, mode = need.partition(":")
    if code not in F:
        return False
    return not mode or (F[code].get("mode") or "tag_shape") == mode


def _missing(F: Dict[str, Any], p: Panel) -> List[str]:
    """
    The needs of a panel that the findings do not meet.

    Args:
        F: dict, the findings, keyed by method code
        p: Panel, the panel

    Returns:
        missing: list, the unmet needs, empty when the panel can be shown
    """
    return [m for m in p.needs if not _have(F, m)]


def _order(names: List[str], profile) -> List[str]:
    """
    The profile's ``dashboard.panel_order`` first, in its order; then the other panels, in page order.

    Args:
        names: list, the panel names, in page order
        profile: Profile, the plant profile

    Returns:
        names: list, the panel names in the order they go on the page; names in
            ``dashboard.panel_order`` that are not panels are dropped
    """
    first = [p for p in ((profile.get("dashboard") or {}).get("panel_order") or []) if p in names]
    return first + [p for p in names if p not in first]


def _marks(shown: List[str]) -> Dict[str, str]:
    """
    Section marks from the panels shown.

    A panel with a fixed ``MARK`` keeps it; the coverage panel is 0; the rest are numbered 1, 2, ...
    A sub-section (``SUBOF``) shown right after its parent gets the parent's mark and a letter ("6b").

    Args:
        shown: list, the names of the panels shown, in page order

    Returns:
        marks: dict, panel name to its section mark
    """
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
    """
    The self-contained HTML page: the frame with the panels shown, their scripts and the page data.

    A panel is shown when its needs are met and, when it has a key, its data is in ``D``; the others
    are listed in ``D["panels_skipped"]`` with what they miss (set here, before the data is written
    into the page). The page title is the ``h1`` text (else ``dashboard.title``) up to its first colon.

    Args:
        D: dict, the page data (``build_data``); ``panels_skipped`` is filled here
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (``dashboard.panel_order``, ``dashboard.title``)
        page: Path, optional, the page frame

    Returns:
        html: str, the page
    """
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
    html = page.read_text(encoding="utf-8")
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
    """
    Build the page from ``findings`` (one run's, as ``run.py`` passes them), else from the latest
    findings files on disk.

    Sample texts are fetched from the run's content store (``make_platform``). The page is written
    to ``out_path``, by default ``<run_dir>/artifacts/dashboard.html``. An assertion stops the build
    if the page refers to the web (an ``http://`` address before its first script, or any
    ``https://`` address), so the page stays self-contained.

    Args:
        run_dir: str, the run folder
        profile_path: str or None, the plant profile file; None for the default profile
        out_path: str, optional, where to write the page
        findings: dict, optional, the findings, keyed by method code; read from disk when not given

    Returns:
        result: dict, ``out`` (the page path), ``bytes``, ``panels_skipped``,
            ``samples_missing_text`` (samples whose text was not in the store) and ``findings``
            (the method codes used)
    """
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
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return {"out": out_path, "bytes": len(html), "panels_skipped": D["panels_skipped"],
            "samples_missing_text": text.missing, "findings": sorted(F)}


def main(argv: List[str]) -> int:
    """
    Command line: build the page and print the result.

    Args:
        argv: list, ``<run_dir> <profile.yaml> [out.html]``

    Returns:
        code: int, 0 when the page is built, 2 (after printing the usage) for wrong arguments
    """
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    print(json.dumps(present(*argv), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
