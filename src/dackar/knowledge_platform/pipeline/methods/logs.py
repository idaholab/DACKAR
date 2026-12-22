"""Operator-log methods that compare sites and follow work orders: A1b site comparison, A7 threads.

Ported from the first plant's site-comparison and work-order-thread analyses, so results are unchanged;
they read the ingested records (``operator_log``) instead of the raw export, and every pattern from the
plant profile (``site_comparison`` and ``threads``, each its own set: the two analyses used different
versions of the work-order, event and equipment-word patterns, and each method keeps its own).
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from dackar.utils.nlp.identifiers import IdentifierConfig, find_ids

from ..profile import Profile
from ..runner import Context, Method

LOG = "operator_log"


def _sub(profile: Profile, section: str) -> Profile:
    """
    A section of the profile with its own ``patterns`` (``threads``, ``site_comparison``).

    Args:
        profile: Profile, the merged plant profile
        section: str, the profile section whose ``patterns`` are used

    Returns:
        sub: Profile, a profile holding only that section's patterns (empty when it has none)
    """
    return Profile({"patterns": (profile.get(section) or {}).get("patterns") or {}})


def _pct(x, n) -> float:
    """
    A count as a percentage of a total.

    Args:
        x: int, the count
        n: int, the total

    Returns:
        pct: float, 100 x ``x`` / ``n``, or 0.0 when ``n`` is 0
    """
    return 100.0 * x / n if n else 0.0


def _log(ctx: Context) -> pd.DataFrame:
    """
    The operator log as a working frame for the methods in this module.

    Args:
        ctx: Context, the run context, read for its ``operator_log`` records

    Returns:
        log: pd.DataFrame, one row per record with ``site`` (string), ``text`` (string, stripped, empty
            when missing), ``date`` and ``ts`` (datetime; the entry time when the record has one, else
            the date), plus ``entry_type``, ``position``, ``unit``, ``author`` and every ``attr.*``
            column the records carry
    """
    df = ctx.frame(LOG)
    out = pd.DataFrame({"site": df["site"].astype("string"), "text": df["text"].fillna("").astype("string").str.strip(),
                        "date": pd.to_datetime(df["date"])})
    out["ts"] = pd.to_datetime(df["timestamp"]).fillna(out["date"]) if "timestamp" in df else out["date"]
    for c in ("entry_type", "position", "unit", "author"):
        if c in df:
            out[c] = df[c]
    for c in [c for c in df.columns if c.startswith("attr.")]:
        out[c] = df[c]
    return out


# ======================================================================== A1b site comparison
def _a1b(ctx: Context) -> Dict[str, Any]:
    """
    A1b site comparison: logging practice, content and trends per site.

    Distinct users are not counted: personnel ids are never loaded into analysis
    (``analyze.SKIP_COLS``). Content features are computed once per distinct text. Reads the profile
    section ``site_comparison``: its ``patterns`` (``date``, ``time``, ``xref``, ``equip``, ``sys``,
    ``noun``), ``flags`` (``{attr flag: label}``, the share of entries carrying each), ``excluded_prefixes``
    (equipment-tag prefixes not counted as tags) and ``events`` (``{name: pattern}``, the share of
    entries matching each). Sets nothing in ``ctx.data`` and writes nothing to the graph.

    Args:
        ctx: Context, the run context

    Returns:
        findings: dict, ``sites`` (sorted site list); ``practice`` (per site: entry counts, share
            distinct, median length, first and last year, entry types and positions used, the profile
            flags and the share open); ``content`` (per site, over distinct entries: shares naming
            equipment by tag or by word, citing a work order or a work or action request, distinct work
            orders cited, the share for each event, and for ``trip*`` and ``failure*`` events the shares
            naming equipment and citing a work order); ``years`` (``{year: {site: entries}}``);
            ``trend`` (``{year: {"<measure>|<site>": value}}`` for entries, work-order citations per
            1,000 and, when those events are defined, trip/scram and failure/degraded per 1,000).
            Missing values are None.
    """
    cfg = ctx.profile.get("site_comparison") or {}
    p = _sub(ctx.profile, "site_comparison")
    df = _log(ctx)
    df["year"] = df["date"].dt.year
    sites = sorted(df["site"].dropna().unique())
    # practice
    practice = {}
    for s in sites:
        d = df[df["site"] == s]
        txt = d.loc[d["text"] != "", "text"]
        r = {"log entries": len(d), "distinct entries": txt.nunique(), "% distinct": _pct(txt.nunique(), len(txt)),
             "median entry length (chars)": float(txt.str.len().median()) if len(txt) else 0.0,
             "first year": d["year"].min(), "last year": d["year"].max(),
             "entry types used": d["entry_type"].astype("string").str.upper().nunique() if "entry_type" in d else None,
             "operator positions": d["position"].nunique() if "position" in d else None}
        for flag, label in (cfg.get("flags") or {}).items():
            col = f"attr.{flag}"
            if col in d:
                r[label] = _pct(d[col].fillna(False).astype(bool).sum(), len(d))
        if "attr.is_open" in d:
            has = d["attr.is_open"].notna()
            r["% open (of entries carrying the flag)"] = _pct(d.loc[has, "attr.is_open"].astype(bool).sum(), has.sum())
        practice[s] = r
    # content features, once per unique text
    date_re, time_re, xref_re = p.re("date"), p.re("time"), p.re("xref")
    equip_re, sys_re, noun_re = p.re("equip"), p.re("sys"), p.re("noun")
    excluded = set(cfg.get("excluded_prefixes") or [])
    events = {k: __import__("re").compile(v) for k, v in (cfg.get("events") or {}).items()}

    def features(s):
        """
        Equipment and cross-reference features of one distinct text, dates and times blanked first.

        Args:
            s: str, the entry text

        Returns:
            tuple: (prefixes, xrefs, has_sys)

                - prefixes: set, the equipment-tag prefixes found, less the excluded ones
                - xrefs: set, the cross-references as ``<kind>-<number>`` with leading zeros dropped
                - has_sys: bool, whether the ``sys`` pattern matches
        """
        s2 = time_re.sub(" ", date_re.sub(" ", s.upper()))
        pref = set()
        for m in equip_re.finditer(s2):
            pr = m.group("p1") or m.group("p2") or ("relay " + m.group("p3"))
            if pr not in excluded:
                pref.add(pr)
        xrefs = {f"{m.group(1)}-{m.group(2).lstrip('0') or '0'}" for m in xref_re.finditer(s2)}
        return pref, xrefs, bool(sys_re.search(s2))

    uniq = pd.Index(df.loc[df["text"] != "", "text"].unique(), name="text")
    vals = [features(s) for s in uniq]
    up = pd.Series(uniq, index=uniq).str.upper()
    F = pd.DataFrame(index=uniq)
    F["xrefs"] = [v[1] for v in vals]
    F["has_tag"] = [bool(v[0]) or v[2] for v in vals]
    F["has_word"] = up.str.contains(noun_re).to_numpy()
    F["cites_wo"] = [any(x.startswith("WO-") for x in v[1]) for v in vals]
    F["cites_wr_ar"] = [any(x[:3] in ("WR-", "AR-") for x in v[1]) for v in vals]
    for k, rx in events.items():
        F[k] = up.str.contains(rx).to_numpy()
    dd = df.loc[df["text"] != "", ["site", "text"]].drop_duplicates().join(F, on="text")
    content = {}
    for s in sites:
        d = dd[dd["site"] == s]
        n = len(d)
        r = {"distinct entries": n, "% name equipment by tag": _pct(d["has_tag"].sum(), n),
             "% name equipment by word": _pct(d["has_word"].sum(), n),
             "% by word but no tag": _pct((d["has_word"] & ~d["has_tag"]).sum(), n),
             "% by tag or word": _pct((d["has_tag"] | d["has_word"]).sum(), n),
             "% cite a work order": _pct(d["cites_wo"].sum(), n),
             "% cite a work request or action request": _pct(d["cites_wr_ar"].sum(), n),
             "distinct work orders cited": len({x for xs in d["xrefs"] for x in xs if x.startswith("WO-")})}
        for k in events:
            r[f"% {k}"] = _pct(d[k].sum(), n)
        for k in [k for k in events if k.startswith(("trip", "failure"))]:
            ev = d[d[k]]
            r[f"  of '{k}': % naming equipment"] = _pct((ev["has_tag"] | ev["has_word"]).sum(), len(ev))
            r[f"  of '{k}': % citing a work order"] = _pct(ev["cites_wo"].sum(), len(ev))
        content[s] = r
    # years and trend
    year_counts = pd.crosstab(df["year"], df["site"])
    R = df.loc[df["text"] != "", ["site", "year", "text"]].join(F[["cites_wo"] + list(events)], on="text")
    g = R.groupby(["year", "site"])
    trend_cols = {"log entries": g.size(), "work-order citations per 1,000": 1000 * g["cites_wo"].mean()}
    for k, label in (("trip / scram / runback", "trip/scram per 1,000"), ("failure / degraded", "failure/degraded per 1,000")):
        if k in events:
            trend_cols[label] = 1000 * g[k].mean()
    trend = pd.concat(trend_cols, axis=1).unstack("site")
    clean = lambda v: None if pd.isna(v) else float(v)
    return {"sites": sites,
            "practice": {s: {k: clean(v) for k, v in practice[s].items()} for s in sites},
            "content": {s: {k: clean(v) for k, v in content[s].items()} for s in sites},
            "years": {str(int(y)): {s: int(year_counts.loc[y, s]) for s in sites} for y in year_counts.index if not pd.isna(y)},
            "trend": {str(int(y)): {f"{m}|{s}": clean(trend.loc[y, (m, s)]) for m in trend.columns.levels[0] for s in sites}
                      for y in trend.index}}


A1b_site_comparison = Method("A1b", "site comparison", "sitecompare-v1",
                             ["type:operator_log", "field:operator_log.site", "profile:site_comparison.patterns"],
                             ["site_comparison"], _a1b)


# ========================================================================== A7 work-order threads
def threads(ctx: Context):
    """
    Work-order threads from the operator log: the entries citing each work order, per site.

    Reads the patterns of the profile section ``threads``: ``date`` and ``time`` (blanked before
    matching), ``wo`` (work-order citations), ``event`` and ``not_event`` (event wording, with the
    ``not_event`` matches blanked first), ``planned`` (planned-work wording), ``tag`` and ``noun``
    (equipment). An entry citing several work orders is in each of their threads. A repeated text counts
    once, at its first time. Each thread gets a kind: "no event", "event first" (no entry before the
    first event), "same day" (the lead-up is under one day), "planned-work lead-up" (at least half the
    entries before the event are planned work) or "precursor candidate".

    Args:
        ctx: Context, the run context

    Returns:
        tuple: (threads, entries)

            - threads: pd.DataFrame, indexed by (``site``, ``wo``), with ``n_distinct``, ``first``, ``last``,
              ``n_event``, ``any_equip``, ``n_mentions``, ``span_days``, ``first_event``,
              ``n_before_event``, ``lead_days``, ``planned_share_before`` and ``kind``
            - entries: pd.DataFrame, the deduplicated thread entries, one row per (site, work order, text),
              with ``site``, ``ts``, ``etype``, ``text``, ``wo``, ``event``, ``equip`` and ``planned``
    """
    p = _sub(ctx.profile, "threads")
    df = _log(ctx)
    df["etype"] = df["entry_type"].astype("string").str.strip().str.upper() if "entry_type" in df else pd.NA
    df = df[(df["text"] != "") & df["ts"].notna()]
    date_re, time_re = p.re("date"), p.re("time")
    # work-order citations through DACKAR's identifier finder: the profile's pattern, searched for;
    # its first group is the number
    spec = p["patterns"]["wo"]
    wo_cfg = IdentifierConfig.from_dict({"mode": "search", "types": [
        {"label": "work_order", "shapes": [("(?x)" if spec.get("verbose") else "") + spec["pattern"]]}]})
    event_re, not_event_re, planned_re = p.re("event"), p.re("not_event"), p.re("planned")
    tag_re, noun_re = p.re("tag"), p.re("noun")
    uniq = pd.Index(df["text"].unique())
    up = [s.upper() for s in uniq]
    clean = [time_re.sub(" ", date_re.sub(" ", s)) for s in up]
    feat = pd.DataFrame({
        "wos": [sorted({x.text.lstrip("0") or "0" for x in find_ids(s, wo_cfg)}) for s in clean],
        "event": [bool(event_re.search(not_event_re.sub(" ", s))) for s in up],
        "equip": [bool(tag_re.search(s) or noun_re.search(s)) for s in clean],
        "planned": [bool(planned_re.search(s)) for s in up]}, index=uniq)
    feat = feat[feat["wos"].map(len) > 0]
    m = df.loc[df["text"].isin(feat.index), ["site", "ts", "etype", "text"]].join(feat, on="text")
    m = m.explode("wos").rename(columns={"wos": "wo"})
    raw = m.groupby(["site", "wo"]).size().rename("n_mentions")
    d = m.sort_values("ts").drop_duplicates(["site", "wo", "text"])     # repeated text once, at its first date
    g = d.groupby(["site", "wo"])
    th = pd.concat({"n_distinct": g.size(), "first": g["ts"].min(), "last": g["ts"].max(),
                    "n_event": g["event"].sum(), "any_equip": g["equip"].any()}, axis=1).join(raw)
    th["span_days"] = (th["last"] - th["first"]).dt.total_seconds() / 86400
    th = th.join(d[d["event"]].groupby(["site", "wo"])["ts"].min().rename("first_event"))
    th["n_before_event"] = 0
    ev = th["first_event"].notna()
    before = d.join(th["first_event"], on=["site", "wo"])
    before = before[before["first_event"].notna() & (before["ts"] < before["first_event"])]
    th.loc[ev, "n_before_event"] = before.groupby(["site", "wo"]).size().reindex(th.index[ev]).fillna(0).astype(int)
    th["lead_days"] = (th["first_event"] - th["first"]).dt.total_seconds() / 86400
    th["planned_share_before"] = before.groupby(["site", "wo"])["planned"].mean().reindex(th.index).fillna(0).round(2)

    def kind(r):
        """
        The kind of one thread, from its first event and lead-up.

        Args:
            r: pd.Series, one row of the threads table

        Returns:
            kind: str, "no event", "event first", "same day", "planned-work lead-up" or
                "precursor candidate"
        """
        if pd.isna(r["first_event"]):
            return "no event"
        if r["n_before_event"] == 0:
            return "event first"
        if r["lead_days"] < 1:
            return "same day"
        return "planned-work lead-up" if r["planned_share_before"] >= 0.5 else "precursor candidate"
    th["kind"] = th.apply(kind, axis=1)
    return th, d


def worked_example(d: pd.DataFrame, wx: Dict[str, Any]) -> Dict[str, Any]:
    """
    The thread the profile names by a keyword its entries contain, as quarters of each class of entry.

    The thread is the (site, work order) with the most entries containing the keyword. Samples are six
    entries spread evenly over the entries in the sample classes; they are given as text hashes, and the
    page builder fetches their text.

    Args:
        d: pd.DataFrame, the deduplicated thread entries from ``threads``
        wx: dict, the profile's ``worked_example``: ``keyword`` (pattern matched on uppercased text),
            ``classes`` (``{class: pattern}``) and ``sample_classes`` (the classes samples are drawn from)

    Returns:
        example: dict, ``site``, ``wo``, ``first`` and ``last`` (month and year), ``days``,
            ``n_entries``, ``n_<class>`` per class, ``quarters`` (list of ``{"q": quarter, <class>:
            count}``) and ``samples`` (list of ``{"date", "text_hash"}``)
    """
    rows = d[d["text"].str.upper().str.contains(wx["keyword"])]
    site, wo = rows.groupby(["site", "wo"]).size().sort_values(ascending=False).index[0]
    t = d[(d["site"] == site) & (d["wo"] == wo)].sort_values("ts").copy()
    U = t["text"].str.upper()
    for k, rx in wx["classes"].items():
        t[k] = U.str.contains(rx)
    t["q"] = t["ts"].dt.to_period("Q").astype(str)
    sample = t[t[list(wx["sample_classes"])].any(axis=1)]
    pick = sample.iloc[np.linspace(0, max(0, len(sample) - 1), 6).astype(int)] if len(sample) else sample
    th = lambda s: hashlib.sha1(str(s).strip().encode("utf-8")).hexdigest()[:16]
    return {"site": str(site), "wo": str(wo), "first": f"{t['ts'].min():%b %Y}", "last": f"{t['ts'].max():%b %Y}",
            "days": int((t["ts"].max() - t["ts"].min()).days), "n_entries": int(len(t)),
            **{f"n_{k}": int(t[k].sum()) for k in wx["classes"]},
            "quarters": [{"q": q, **{k: int(t.loc[t["q"] == q, k].sum()) for k in wx["classes"]}}
                         for q in pd.period_range(t["ts"].min(), t["ts"].max(), freq="Q").astype(str)],
            "samples": [{"date": f"{r.ts:%Y-%m-%d}", "text_hash": th(r.text)} for r in pick.itertuples()]}
