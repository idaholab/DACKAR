"""Phase-4a methods for text records (operator logs first): A1, A3, A4, A5, A6, A12.

They wrap what the eSOMS analysis built, with every word list and threshold read from the plant
profile instead of code:
- A3 reproduces the recurrence notebook's problem filter (cells rc03-rc05);
- A4 runs DACKAR's own NER (the OPM entity ruler plus ``conjecture_entity``, ``nlp/ner.py``) with a
  per-run cache, then the profile's drop lists and variant merges;
- A5 finds equipment IDs by their written shape and writes provisional equipment (rule §2f-1) and
  ``mentions_equipment`` relations through the protocol;
- A6 flags hedged and cause-stating entries; A12 counts equipment-failure pairs.

Text units: as in the notebook, text methods work on **distinct (site, text) pairs** of at least
``text.min_chars`` characters (each distinct text read once per site), and their flags map back to
every record by that pair. Findings hold counts only; texts stay in memory (``ctx.data``).
"""
from __future__ import annotations

import collections
import os
import re
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..runner import Context, Method

LOG = "operator_log"


def units(ctx: Context) -> pd.DataFrame:
    """Distinct (site, text) pairs of the operator log, with their dates; built once per run."""
    if "units" in ctx.data:
        return ctx.data["units"]
    df = ctx.frame(LOG)
    m = df["has_text"] & (df["text"].str.len() >= int(ctx.profile.get_path("text.min_chars", 20)))
    d = df.loc[m, [c for c in ("site", "text", "date", "timestamp", "text_hash") if c in df.columns]]
    # the entry time when the plant has one (optional in the contract), else the date
    when = (d["timestamp"].fillna(d["date"]) if "timestamp" in d else d["date"]).dt.normalize()
    g = d.assign(when=when).groupby(["site", "text"], sort=True)
    u = g["when"].agg(lambda s: sorted(s.unique())).rename("dates").reset_index()
    u["first"] = u["dates"].map(lambda x: x[0])
    u["text_hash"] = g["text_hash"].first().values
    u["n_records"] = g.size().values
    ctx.data["units"] = u
    return u


# ===================================================================================== A1 profile
def _a1(ctx: Context) -> Dict[str, Any]:
    df = ctx.frame(LOG)
    out: Dict[str, Any] = {"records": int(len(df)), "sites": {}}
    for s, d in df.groupby("site"):
        txt = d.loc[d["has_text"], "text"]
        out["sites"][str(s)] = {
            "records": int(len(d)), "distinct_text": int(txt.nunique()),
            "pct_distinct": round(100 * txt.nunique() / max(1, len(txt)), 2),
            "median_chars": float(txt.str.len().median()) if len(txt) else 0.0,
            "first": f"{d['date'].min():%Y-%m-%d}", "last": f"{d['date'].max():%Y-%m-%d}",
            "entry_types": int(d["entry_type"].nunique()) if "entry_type" in d else None,
            "positions": int(d["position"].nunique()) if "position" in d else None,
            "years": {str(int(k)): int(v) for k, v in d["date"].dt.year.value_counts().sort_index().items()},
        }
        for flag in ("is_rolled_forward", "is_standing_order", "is_automatic_log_entry"):
            col = f"attr.{flag}"
            if col in d:
                out["sites"][str(s)][f"pct_{flag}"] = round(100 * d[col].fillna(False).astype(bool).mean(), 2)
    out["distinct_text"] = int(df.loc[df["has_text"], "text"].nunique())
    return out


A1_profile = Method("A1", "profile", "profile-v1", ["type:operator_log"], ["profile"], _a1, review=True)


# =============================================================================== A3 problem filter
_TOKEN = re.compile(r"\s*(\(|\)|and\b|or\b|not\b|[A-Za-z_][A-Za-z0-9_]*)")


def flag_expression(expr: str, flags: pd.DataFrame) -> pd.Series:
    """Evaluate a profile's flag expression ("(problem or monitoring) and not template") over boolean
    flag columns. Only flag names, and/or/not and parentheses are allowed: a profile is data, never
    code, so it is parsed here rather than passed to eval."""
    toks, pos = [], 0
    while pos < len(expr.rstrip()):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"bad flag expression near {expr[pos:pos + 15]!r}")
        toks.append(m.group(1))
        pos = m.end()
    it = iter(toks)
    cur = [next(it, None)]

    def take():
        t = cur[0]; cur[0] = next(it, None); return t        # None marks the end of the expression

    def atom():
        t = take()
        if t is None:
            raise ValueError(f"flag expression ends too early: {expr!r}")
        if t == "(":
            v = disj()
            if take() != ")":
                raise ValueError("unbalanced parentheses in flag expression")
            return v
        if t == "not":
            return ~atom()
        if t not in flags:
            raise ValueError(f"unknown flag {t!r} in flag expression")
        return flags[t].astype(bool)

    def conj():
        v = atom()
        while cur[0] == "and":
            take(); v = v & atom()
        return v

    def disj():
        v = conj()
        while cur[0] == "or":
            take(); v = v | conj()
        return v

    out = disj()
    if cur[0] is not None:
        raise ValueError(f"unexpected {cur[0]!r} in flag expression")
    return out


def _only_where(ctx: Context, u: pd.DataFrame, attr: str) -> pd.Series:
    """Distinct texts at least one of whose records has the attribute ``attr`` set (a record flag from
    the manifest, ``attr.<name>``), for a problem view limited to part of the log (one system)."""
    df = ctx.frame(LOG)
    col = f"attr.{attr}"
    if col not in df:
        raise ValueError(f"problem_filter.only_where: the operator log has no attribute '{attr}'")
    hit = df.loc[df[col].fillna(False).astype(bool), ["site", "text"]].drop_duplicates()
    keys = set(zip(hit["site"], hit["text"]))
    return pd.Series([(s, t) in keys for s, t in zip(u["site"], u["text"])], index=u.index)


def _a3(ctx: Context) -> Dict[str, Any]:
    p, pf = ctx.profile, ctx.profile["problem_filter"]
    u = units(ctx)
    U = u["text"].str.upper()
    P = U
    for name in pf.get("blank_before_matching", []):
        P = P.str.replace(p.re(name), " ", regex=True)
    blank = set(pf.get("blank_flags", []))
    flags = pd.DataFrame(index=u.index)
    for flag, pats in (pf.get("flags") or {}).items():
        names = pats if isinstance(pats, list) else [pats]
        src = P if flag in blank else U
        hit = pd.Series(False, index=u.index)
        for nm in names:
            hit |= src.str.contains(p.re(nm))
        flags[flag] = hit
    sat = pf.get("sat_complete")
    if sat:
        flags["sat_complete"] = U.str.contains(re.compile(sat["pattern"])) & ~flags[sat.get("unless", "problem")]
    keep = flag_expression(pf["keep"], flags)
    if pf.get("only_where"):                       # the problem view reads one part of the log only
        keep &= _only_where(ctx, u, pf["only_where"])
    u = u.join(flags)
    u["keep"] = keep
    ctx.data["units"] = u
    ctx.data["problem_units"] = u[u["keep"]].reset_index(drop=True)
    out = {"units": int(len(u)), "kept": int(keep.sum()),
           "kept_by_site": {str(k): int(v) for k, v in u.loc[keep, "site"].value_counts().sort_index().items()}}
    for f in flags:
        out[f"flag_{f}"] = int(flags[f].sum())
    if pf.get("only_where"):
        out["only_where"] = pf["only_where"]
    return out


A3_problem_filter = Method("A3", "problem filter", "problem-filter-v1",
                           ["type:operator_log", "profile:problem_filter.keep"], ["problem_units"], _a3, review=True)


# ===================================================================================== A4 entities
def _a4(ctx: Context) -> Dict[str, Any]:
    from ...nlp.ner import run_ner
    nerp = ctx.profile["ner"]
    E = ctx.data["problem_units"]
    raw = run_ner(E["text"].tolist(), cache_dir=os.path.join(ctx.run_dir, "cache"))   # DACKAR NER, cached by content
    # profile-driven version of esoms_ner.clean_entities
    ents = raw.copy()
    eq_pref, fail = tuple(nerp["equipment_label_prefixes"]), set(nerp["failure_labels"])
    ents["kind"] = np.where(ents["label"].str.startswith(eq_pref), "equipment",
                   np.where(ents["label"].isin(fail), "failure",
                   np.where(ents["label"] == "conjecture", "hedge", "")))
    ents = ents[ents["kind"] != ""].copy()
    ents["entity"] = ents["entity"].replace(nerp.get("canon") or {})
    seen = set(ents.loc[ents["kind"] == "equipment", "entity"])
    plural = ents["entity"].str.endswith("s") & ents["entity"].str[:-1].isin(seen) & (ents["kind"] == "equipment")
    ents.loc[plural, "entity"] = ents.loc[plural, "entity"].str[:-1]
    sched = re.compile(nerp["schedule_words"]) if nerp.get("schedule_words") else None
    drop = (((ents["kind"] == "equipment") & ents["entity"].isin(nerp.get("drop_equipment", [])))
            | ((ents["kind"] == "failure") & ents["entity"].isin(nerp.get("drop_failure", [])))
            | ((ents["kind"] == "hedge") & (ents["entity"].str.match(sched) if sched else False)))
    ents = ents[~drop][["doc", "entity", "kind"]].drop_duplicates()
    ctx.data["entities"] = ents
    by = ents.merge(E[["site"]], left_on="doc", right_index=True)
    return {"units": int(len(E)), "raw_entities": int(len(raw)), "entities": int(len(ents)),
            "with_equipment_by_site": {str(k): int(v) for k, v in by[by.kind == "equipment"].groupby("site")["doc"].nunique().items()},
            "with_failure_by_site": {str(k): int(v) for k, v in by[by.kind == "failure"].groupby("site")["doc"].nunique().items()}}


A4_entities = Method("A4", "entities (NER)", "ner-opm-v1", ["method:A3", "profile:ner"], ["entities"], _a4, review=True)


# ============================================================================== A5 equipment IDs
def _find_ids(text: str, mask_re, shapes, not_prefix, xref, skip_word) -> set:
    u = mask_re.sub(" ", text.upper())
    if skip_word:
        u = re.sub(rf"\b{re.escape(skip_word)}\s+\S+", " ", u)
    out = set()
    for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", u):
        t = raw.rstrip(".-_")
        if xref.fullmatch(t):
            continue
        for rx in shapes:
            m = rx.fullmatch(t)
            if m:
                if not (m.groups() and m.group(1) in not_prefix):
                    out.add(t)
                break
    return out


def _equipment_list(ctx: Context) -> pd.DataFrame:
    """The plant's equipment list (canonical records of type equipment_master), one row per tag."""
    frames = [ctx.records[t] for t in ("equipment_master",) if t in ctx.records]
    if not frames:
        return pd.DataFrame(columns=["source_id", "name"])
    eq = pd.concat(frames, ignore_index=True)
    return eq[~eq["source_id"].duplicated()]


def _a5_list_match(ctx: Context, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Equipment by list match: a record's short equipment codes, read together with the record's system
    code, are looked up in the equipment list (a tag is ``<system>-<code>``). The same short code means
    different equipment in different systems, so a code alone is never matched. Basis ``exact_id``."""
    E = ctx.data["problem_units"]
    df = ctx.frame(LOG)
    sys_col, sep = cfg["system_attribute"], cfg.get("tag_separator", "-")
    word = re.compile(cfg.get("code_pattern", r"\b([a-z]{1,4}\d{1,3}[a-z]?)\b"))
    eq = _equipment_list(ctx)
    tags = eq["source_id"].astype(str)
    codes_by_sys: Dict[str, Dict[str, str]] = {}
    for t, name in zip(tags, eq["name"].astype(str)):
        if sep in t:
            sy, code = t.split(sep, 1)
            codes_by_sys.setdefault(sy.lower(), {})[code.lower()] = t
    names = dict(zip(tags, eq["name"].astype(str)))
    # scope: "problem" links only the problem entries (A3); "all" links every log entry, for plants whose
    # equipment history lives mostly in routine entries (starts, swaps, inspections)
    if cfg.get("scope", "problem") == "all":
        sub = df[df["has_text"]]
    else:
        keep = set(zip(E["site"], E["text"]))
        sub = df[pd.Series([(s, t) in keep for s, t in zip(df["site"], df["text"])], index=df.index)]
    links = []                                             # (record id, tag, text_hash, site, text)
    for rid, t, sy, h, site in zip(sub["canonical_id"], sub["text"].str.lower(), sub[f"attr.{sys_col}"].astype(str).str.strip(),
                                   sub["text_hash"], sub["site"]):
        codes = codes_by_sys.get(sy.lower())
        if not codes:
            continue
        for w in set(word.findall(t)):
            if w in codes:
                links.append((rid, codes[w], h, site))
    L = pd.DataFrame(links, columns=["record", "tag", "text_hash", "site"])
    ctx.data["equipment_links"] = L
    # other text types (work orders, condition reports) carry no system code, so they are linked only
    # where they write the full listed tag (system-code, separator, code): an exact match
    full_tags = sorted(tags.str.lower().unique(), key=len, reverse=True)
    # a document may prefix the tag with a unit number ("1-12345-p1": unit 1), the per-unit form of the
    # equipment master; the unit is kept on the link, the tag without it is the equipment
    full_re = re.compile(r"(?<![\w-])(?:(\d)-)?(" + "|".join(map(re.escape, full_tags)) + r")(?![\w-])") if full_tags else None
    lower_to_tag = {t.lower(): t for t in tags}
    doc_links = {}
    for t_, label in (("work_order", "work_order"), ("condition_report", "condition_report")):
        if t_ not in ctx.records or full_re is None:
            continue
        d = ctx.records[t_]
        d = d[d["text"].notna()]
        rows = [(rid, lower_to_tag[tag], unit or None)
                for rid, txt in zip(d["canonical_id"], d["text"].astype(str).str.lower())
                for unit, tag in set(full_re.findall(txt))]
        doc_links[t_] = pd.DataFrame(rows, columns=["record", "tag", "unit"]).drop_duplicates(["record", "tag"])
    ctx.data["document_equipment_links"] = doc_links
    # recurring listed equipment, counted on distinct texts as on the eSOMS page
    if cfg.get("scope", "problem") == "all":
        E = units(ctx)                                     # every distinct (site, text), not only problems
    unit_of = dict(zip(zip(E["site"], E["text_hash"]), E.index))
    month = E["dates"].map(lambda d: {(x.year, x.month) for x in pd.to_datetime(d)})
    recurring: Dict[str, List[Dict[str, Any]]] = {}
    for s, Ls in L.groupby("site"):
        rows = []
        for tag, g in Ls.groupby("tag"):
            docs = sorted({unit_of[(s, h)] for h in g["text_hash"] if (s, h) in unit_of})
            if not docs:
                continue
            months = set().union(*month.loc[docs])
            if len(docs) >= int(cfg["min_entries"]) and len(months) >= int(cfg["min_months"]):
                days = sorted({x for d in E.loc[docs, "dates"] for x in d})
                ends = E.loc[docs].sort_values("first").index[[0, -1]].unique()
                rows.append({"tag": tag, "entries": len(docs), "months": len(months),
                             "first": f"{pd.Timestamp(days[0]):%b %Y}", "last": f"{pd.Timestamp(days[-1]):%b %Y}",
                             "description": names.get(tag, ""), "failures": _failure_terms(ctx, docs),
                             "monitored": bool(E.loc[docs, "monitoring"].mean() >= 0.5) if "monitoring" in E else False,
                             "samples": [{"date": f"{E.at[i, 'first']:%Y-%m-%d}", "text_hash": E.at[i, "text_hash"]}
                                         for i in ends]})
        rows.sort(key=lambda r: (-r["months"], -r["entries"]))
        recurring[str(s)] = rows
    units_with = L.groupby("site")["text_hash"].nunique()
    out = {"mode": "list_match", "basis": "exact_id", "scope": cfg.get("scope", "problem"),
           "units_by_site": {str(k): int(v) for k, v in E["site"].value_counts().items()},
           "units_with_id_by_site": {str(k): int(units_with.get(k, 0)) for k in E["site"].unique()},
           "list_units_by_site": {str(k): 0 for k in E["site"].unique()},
           "recurring_ids_by_site": {k: len(v) for k, v in recurring.items()},
           "records_linked": int(L["record"].nunique()), "links": int(len(L)), "tags_linked": int(L["tag"].nunique()),
           "documents_linked": {k: int(v["record"].nunique()) for k, v in doc_links.items()},
           "documents_by_tag": {t: {k: int(v.loc[v["tag"] == t, "record"].nunique()) for k, v in doc_links.items()}
                                for t in sorted(set().union(*[set(v["tag"]) for v in doc_links.values()]) if doc_links else set())},
           "top": {k: v[:15] for k, v in recurring.items()}}
    if ctx.platform is not None and len(L):
        from ...protocol import Envelope
        from ..nodes import element_id
        env = Envelope(A5_equipment_ids.producer + "-list", ctx.run_id, "deterministic", "exact_id")
        st = eq["canonical_id"].astype(str).str.split(":").str[0]            # the element nodes' namespace
        ns = dict(zip(tags, st))
        pairs = list({(r, element_id(ns[t], t)) for r, t in zip(L["record"], L["tag"])})
        refs = dict(zip(L["record"], L["text_hash"]))
        out["graph"] = ctx.platform.assert_relations("mentions_element", "log_entry", "element_usage", pairs, env,
                                                     content_ref=refs)
        # documents: the schemas declare work_order targets_element and condition_report mentions
        for t_, rel in (("work_order", "targets_element"), ("condition_report", "mentions")):
            dl = doc_links.get(t_)
            if dl is not None and len(dl):
                dp = [(r, element_id(ns[t], t), {"unit": u} if isinstance(u, str) else {})
                      for r, t, u in zip(dl["record"], dl["tag"], dl["unit"])]
                out["graph"][t_] = ctx.platform.assert_relations(rel, t_, "element_usage", dp, env)
    return out


def _a5(ctx: Context) -> Dict[str, Any]:
    p, cfg = ctx.profile, ctx.profile["equipment_ids"]
    if cfg.get("mode") == "list_match":
        return _a5_list_match(ctx, cfg)
    E = ctx.data["problem_units"]
    mask_re = re.compile(p.re("date").pattern + "|" + p.re("time").pattern)
    shapes = [re.compile(s) for s in cfg["shapes"]]
    xref = re.compile(cfg["xref_token"])
    ids = E["text"].map(lambda t: _find_ids(t, mask_re, shapes, set(cfg["not_tag_prefixes"]), xref, cfg.get("skip_prefix_word")))
    listed = ids.map(len) > int(cfg["max_ids_per_entry"])
    ids = ids.where(~listed, other=pd.Series([set()] * len(ids), index=ids.index))
    ctx.data["equipment_ids"] = ids
    month = E["dates"].map(lambda d: {(x.year, x.month) for x in pd.to_datetime(d)})
    T = pd.DataFrame({"site": E["site"], "tag": ids}).explode("tag").dropna()
    # descriptions, with the esoms rules (a name, not a sentence)
    not_desc = re.compile(cfg["not_description_words"]) if cfg.get("not_description_words") else None
    recurring: Dict[str, List[Dict[str, Any]]] = {}
    for s, Ts in T.groupby("site"):
        rows = []
        for tag, g in Ts.groupby("tag"):
            docs = list(g.index)
            months = set().union(*month.loc[docs])
            if len(docs) >= int(cfg["min_entries"]) and len(months) >= int(cfg["min_months"]):
                days = sorted({x for d in E.loc[docs, "dates"] for x in d})
                ends = E.loc[docs].sort_values("first").index[[0, -1]].unique()
                rows.append({"tag": tag, "entries": len(docs), "months": len(months),
                             "first": f"{pd.Timestamp(days[0]):%b %Y}", "last": f"{pd.Timestamp(days[-1]):%b %Y}",
                             "description": _description(tag, E.loc[docs, "text"], shapes, not_desc),
                             "failures": _failure_terms(ctx, docs),
                             "monitored": bool(E.loc[docs, "monitoring"].mean() >= 0.5) if "monitoring" in E else False,
                             "samples": [{"date": f"{E.at[i, 'first']:%Y-%m-%d}", "text_hash": E.at[i, "text_hash"]}
                                         for i in ends]})
        rows.sort(key=lambda r: (-r["months"], -r["entries"]))
        recurring[str(s)] = rows
    out = {"units_by_site": {str(k): int(v) for k, v in E["site"].value_counts().items()},
           "units_with_id_by_site": {str(k): int(v) for k, v in (ids.map(len) > 0).groupby(E["site"]).sum().items()},
           "list_units_by_site": {str(k): int(v) for k, v in listed.groupby(E["site"]).sum().items()},
           "recurring_ids_by_site": {k: len(v) for k, v in recurring.items()},
           "top": {k: v[:15] for k, v in recurring.items()}}
    # write provisional equipment and mention relations for the recurring IDs (rule §2f-1)
    if ctx.platform is not None:
        out["graph"] = _write_equipment(ctx, E, ids, recurring)
    return out


def _failure_terms(ctx: Context, docs) -> List[str]:
    ents = ctx.data.get("entities")
    if ents is None:
        return []
    fl = ents[(ents["kind"] == "failure") & ents["doc"].isin(docs)]
    return list(fl["entity"].value_counts().head(3).index)


def _description(tag, texts, shapes, not_desc) -> str:
    rx = re.compile(re.escape(tag) + r"\s*[,(:]\s*['\"]?([A-Z0-9][A-Z0-9 /&#.\-]{3,60}?)\s*(?:[,)'\".:;]|\s-\s|$)")
    found = collections.Counter(m.group(1).strip() for t in texts.str.upper() for m in rx.finditer(t))
    found = {k: v for k, v in found.items() if re.search(r"\b[A-Z]{3,}\b", k)
             and not (not_desc and not_desc.search(k)) and not k.startswith(("AND ", "OR "))
             and not any(r.search(k) for r in shapes)}
    return max(found, key=found.get) if found else ""


def _write_equipment(ctx: Context, E, ids, recurring) -> Dict[str, int]:
    from ...protocol import Envelope
    plant = ctx.profile.get("plant", "plant")
    env = Envelope(A5_equipment_ids.producer, ctx.run_id, "deterministic", "tag_shape")
    keep = {(s, r["tag"]): r for s, rows in recurring.items() for r in rows}
    nodes = [{"id": f"{plant}:equipment:{s}:{t}", "tag": t, "site": s, "status": "provisional",
              "description": r["description"] or None} for (s, t), r in keep.items()]
    nodes = [{k: v for k, v in n.items() if v is not None} for n in nodes]
    if nodes:
        ctx.platform.persist_many("provisional_equipment", nodes, env)
    # every record whose (site, text) names a recurring ID gets the relation
    df = ctx.frame(LOG)
    unit_key = dict(zip(zip(E["site"], E["text"]), ids))
    pairs, refs = [], {}
    for rid, s, t, h in zip(df["canonical_id"], df["site"], df["text"], df["text_hash"]):
        for tag in unit_key.get((s, t), ()):
            if (s, tag) in keep:
                pairs.append((rid, f"{plant}:equipment:{s}:{tag}"))
                refs[rid] = h
    res = ctx.platform.assert_relations("mentions_equipment", "log_entry", "provisional_equipment",
                                        pairs, env, content_ref=refs) if pairs else {"edges": 0, "replaced": 0}
    return {"equipment_nodes": len(nodes), **res}


A5_equipment_ids = Method("A5", "equipment IDs", "ner-tagshape-v1",
                          ["method:A3", "method:A4", "profile:equipment_ids.shapes"], ["equipment_ids"], _a5, review=True)


# ============================================================================== A6 hedging, causes
def _a6(ctx: Context) -> Dict[str, Any]:
    nerp = ctx.profile["ner"]
    E = ctx.data["problem_units"]
    ents = ctx.data["entities"]
    L = E["text"].str.lower()
    hedged_d = E.index.isin(ents.loc[ents["kind"] == "hedge", "doc"])
    hedged = hedged_d | L.str.contains(re.compile(nerp["extra_hedges"])).values
    cause = L.str.contains(re.compile(nerp["cause"])).values
    E = E.assign(hedged=hedged, hedged_dackar=hedged_d, cause=cause)
    ctx.data["problem_units"] = E
    out = {}
    for s, g in E.groupby("site"):
        out[str(s)] = {"units": int(len(g)), "hedged": int(g["hedged"].sum()), "hedged_dackar": int(g["hedged_dackar"].sum()),
                       "cause": int(g["cause"].sum()), "cause_hedged": int((g["cause"] & g["hedged"]).sum())}
    return {"by_site": out, "cause_total": int(E["cause"].sum())}


A6_hedging_causes = Method("A6", "hedging and stated causes", "hedge-cause-v1",
                           ["method:A4", "profile:ner.cause"], ["hedge_flags"], _a6)


# ============================================================================== A12 co-occurrence
def _a12(ctx: Context) -> Dict[str, Any]:
    cfg = ctx.profile["cooccurrence"]
    E = ctx.data["problem_units"]
    ents = ctx.data["entities"].merge(E[["site"]], left_on="doc", right_index=True)
    month = E["dates"].map(lambda d: {(x.year, x.month) for x in pd.to_datetime(d)})
    out = {}
    for s, Es in E.groupby("site"):
        n = len(Es)
        es = ents[ents["site"] == s]
        eq, fl = es[es["kind"] == "equipment"], es[es["kind"] == "failure"]
        pe, pf = eq["entity"].value_counts() / n, fl["entity"].value_counts() / n
        grp = eq.merge(fl, on="doc", suffixes=("_e", "_f")).groupby(["entity_e", "entity_f"])["doc"].agg(list)
        pairs = []
        for (e, f), docs in grp.items():
            if len(docs) < int(cfg["min_pair"]):
                continue
            lift = float((len(docs) / n) / (pe[e] * pf[f]))
            months = len(set().union(*month.loc[docs]))
            if lift >= float(cfg["min_lift"]) and months >= int(cfg["min_months"]):
                pairs.append({"equipment": e, "failure": f, "n": len(docs), "months": months, "lift": round(lift, 1)})
        pairs.sort(key=lambda r: -r["n"])
        top = eq.groupby("entity")["doc"].nunique().sort_values(ascending=False).head(12)
        offenders = []
        for e, n_ in top.items():
            docs = list(set(eq.loc[eq["entity"] == e, "doc"]))
            offenders.append({"equipment": e, "entries": int(n_), "months": len(set().union(*month.loc[docs])),
                              "failures": [{"term": k, "n": int(v)} for k, v in
                                           fl[fl["doc"].isin(docs)]["entity"].value_counts().head(3).items()]})
        out[str(s)] = {"pairs": pairs[:15], "offenders": offenders, "entries": int(n),
                       "with_equipment": int(eq["doc"].nunique()), "with_failure": int(fl["doc"].nunique())}
    return {"by_site": out}


A12_cooccurrence = Method("A12", "equipment-failure pairs", "cooccur-v1",
                          ["method:A4", "profile:cooccurrence"], ["cooccurrence"], _a12)
