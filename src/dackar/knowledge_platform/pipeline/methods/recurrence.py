"""Issue methods for operator logs: A9 recurrence, A10 issue names, A11 stated causes, A7 threads.

- A9 groups problem entries that mean the same thing (``grouping.py``) and writes each issue as a
  **derived concept** (rule §2f-2): ``persist`` with an id minted from the producer and the sorted
  member records, plus ``member_of_issue`` edges.
- A10 asks the local language model for a short name per top issue and writes a review file (rule
  §2f-3); a person's edits go into the plant profile (``issue_names``, ``issue_excluded``) and win on
  rerun. Drafts are cached by issue and sample texts, so a rerun keeps the same wording.
- A11 reads the cause-stating entries inside issues with the local model (``nlp/causal.py``; only the
  entries not yet cached) and attaches the stated causes to issues.
- A7 follows the entries that cite each work order (``logs.py``) and writes threads of two or more
  distinct entries as derived concepts.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..runner import Context, Method
from .core import LOG


def _records_by_unit(ctx: Context) -> Dict[tuple, List[str]]:
    """(site, text) -> every canonical record id with that text, for writing membership edges."""
    if "records_by_unit" not in ctx.data:
        df = ctx.frame(LOG)
        ctx.data["records_by_unit"] = df.groupby(["site", "text"])["canonical_id"].agg(list).to_dict()
    return ctx.data["records_by_unit"]


# ================================================================================= A9 recurrence
def _a9(ctx: Context) -> Dict[str, Any]:
    from ...protocol import Envelope
    from ...protocol.intents import derived_id
    from .grouping import recurrence
    P = ctx.data["problem_units"]
    issue, R, settings = recurrence(P, ctx.profile, os.path.join(ctx.run_dir, "cache"))
    P = P.assign(issue=issue.values)
    ctx.data["problem_units"] = P
    ctx.data["issues"] = R
    hash_of = dict(zip(zip(P["site"], P["text"]), P["text_hash"]))
    wo_re = re.compile(ctx.profile["patterns"]["wo"]["pattern"]) if ctx.profile.has_pattern("wo") else None
    detail = {}
    for iss, g in P[P["issue"].notna()].groupby("issue"):
        dates = sorted({x for ds_ in g["dates"] for x in ds_})
        qs = pd.Series(1, index=pd.to_datetime(dates)).groupby(pd.Grouper(freq="QS")).sum()
        gs = g.sort_values("first")
        pick = gs.iloc[np.linspace(0, len(gs) - 1, min(3, len(gs))).astype(int)]
        detail[iss] = {"first": f"{pd.Timestamp(dates[0]):%b %Y}", "last": f"{pd.Timestamp(dates[-1]):%b %Y}",
                       "quarters": {f"{k:%Y-%m}": int(v) for k, v in qs.items()},
                       "wo": int(g["text"].str.upper().str.contains(wo_re).sum()) if wo_re else 0,
                       "samples": [{"date": f"{r.first:%Y-%m-%d}", "text_hash": hash_of[(r.site, r.text)]}
                                   for r in pick.itertuples()]}
    out_issues = []
    for r in R.itertuples():
        out_issues.append({"issue": r.issue, "site": r.site, "kind": r.kind, "texts": int(r.texts),
                           "months": int(r.distinct_months), "score": float(r.score),
                           "generic": bool(r.probably_generic), **detail.get(r.issue, {})})
    out = {"issue_list": out_issues, "issues": int(len(R)), "members": int(P["issue"].notna().sum()),
           "by_kind": {str(k): int(v) for k, v in R["kind"].value_counts().items()},
           "generic": int(R["probably_generic"].sum()),
           "threshold": settings["threshold"], "min_gap_days": settings["min_gap_days"], "links": settings["links"]}
    # issue ids depend only on the producer and the member records, so they are minted in every run:
    # reviewed names and cached drafts (A10) are keyed by them, with or without the stores
    by_unit = _records_by_unit(ctx)
    env = Envelope(A9_recurrence.producer, ctx.run_id, "deterministic", "similarity")
    nodes, pairs, refs, ids = [], [], {}, {}
    hash_of = dict(zip(zip(P["site"], P["text"]), P["text_hash"]))
    for iss, g in P[P["issue"].notna()].groupby("issue"):
        recs = sorted(r for s, t in zip(g["site"], g["text"]) for r in by_unit.get((s, t), []))
        cid = derived_id(A9_recurrence.producer, recs, prefix=f"{ctx.profile.get('plant', 'plant')}:issue")
        ids[iss] = cid
        r = R.set_index("issue").loc[iss]
        nodes.append({"id": cid, "kind": r["kind"].replace(" ", "_"), "members": len(recs),
                      "months": int(r["distinct_months"]), "site": str(r["site"]),
                      "generic": bool(r["probably_generic"]), "score": float(r["score"])})
        for s, t in zip(g["site"], g["text"]):
            for rid in by_unit.get((s, t), []):
                pairs.append((rid, cid))
                refs[rid] = hash_of[(s, t)]
    ctx.data["issue_ids"] = ids
    for x in out["issue_list"]:
        x["id"] = ids.get(x["issue"])
    ctx.data["issue_nodes"] = {n["id"]: n for n in nodes}
    if ctx.platform is None:
        return out
    ctx.platform.persist_many("issue_cluster", nodes, env)
    res = ctx.platform.assert_relations("member_of_issue", "log_entry", "issue_cluster", pairs, env, content_ref=refs)
    out["graph"] = {"issue_nodes": len(nodes), **res}
    return out


A9_recurrence = Method("A9", "recurrence", "recurrence-nomic-v1",
                       ["method:A3", "field:operator_log.date", "profile:recurrence.similarity"], ["issues"], _a9,
                       review=True)


# =============================================================================== A10 issue names
NAME_PROMPT = """You name a recurring problem in a nuclear plant's operator logs.
Below are log entries that describe the same recurring problem. Write a short name for it in English:
at most 8 words, plain words, naming the equipment and what keeps happening.
Use only what the entries say: do not judge whether it is normal or serious.
Return only JSON: {"name": "..."}"""

# A draft must be plain English text: the model sometimes answers in another language.
_NAME_OK = re.compile(r"^[A-Za-z0-9 .,/&()'#+\-]+$")


def _llm_name(llm, samples: List[str]) -> str:
    try:
        resp = llm.invoke([("system", NAME_PROMPT), ("human", "\n".join(f"- {s}" for s in samples))])
        name = re.sub(r"\s+", " ", str(json.loads(resp.content).get("name", "")).strip())[:90]
        return name if _NAME_OK.match(name) else ""         # rejected: left blank for review, never shown
    except Exception:  # noqa: BLE001 — a failed draft leaves the issue unnamed, never guessed
        return ""


def _start_llm(model: str = ""):
    """The local language model used for causal extraction, or None when it is not reachable."""
    from ...nlp import causal
    return causal.build_llm(model or causal.MODEL)


def _draft_key(cid: str, samples: List[str]) -> str:
    """Cache key for a draft name: stable across runs (Python's hash() of str is randomized)."""
    import hashlib
    return cid + "|" + hashlib.sha1("\x1f".join(samples).encode("utf-8")).hexdigest()[:12]


def _a10(ctx: Context) -> Dict[str, Any]:
    from ...protocol import Envelope
    from ..present import mask
    P, R = ctx.data["problem_units"], ctx.data["issues"]
    reviewed = ctx.profile.get("issue_names") or {}          # a person's edits, keyed by issue id
    top_n = int(ctx.profile.get_path("issue_naming.top_per_site_and_kind", 15))
    R = R[~R["probably_generic"].astype(bool)].sort_values("score", ascending=False)
    # excluded issues are not drafted, so their slots go to the next issues; reviewed issues are
    # always included (a reviewed name below the top-n still has to reach the graph and the page)
    excluded = ctx.profile.get("issue_excluded") or {}
    ids = ctx.data.get("issue_ids", {})
    R = R[~R["issue"].map(lambda i: ids.get(i, i) in excluded)]
    if R.empty:
        return {"named": 0, "chosen": 0, "human_confirmed": 0, "from_cache": 0, "llm_used": False,
                "review_file": None, "names": []}
    chosen = pd.concat([g.head(top_n) for _, g in R.groupby(["site", "kind"])])
    extra = R[R["issue"].map(lambda i: ids.get(i, i) in reviewed) & ~R["issue"].isin(chosen["issue"])]
    chosen = pd.concat([chosen, extra])
    plan = []
    for r in chosen.itertuples():
        cid = ctx.data.get("issue_ids", {}).get(r.issue, r.issue)
        texts = P.loc[P["issue"] == r.issue].sort_values("first")["text"]
        samples = [mask(t, 220) for t in texts.iloc[np.linspace(0, len(texts) - 1, min(8, len(texts))).astype(int)]]
        plan.append((r, cid, samples))
    # drafts are cached by issue id and sample texts, so a rerun keeps the same wording and the
    # reviewer is not shown a new draft for an issue that did not change
    cache_path = os.path.join(ctx.run_dir, "cache", "issue_name_drafts.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    need_llm = any(cid not in reviewed and _draft_key(cid, smp) not in cache for _, cid, smp in plan)
    llm = _start_llm() if need_llm else None
    rows, nodes, drafted_now = [], [], 0
    for r, cid, samples in plan:
        key = _draft_key(cid, samples)
        if cid in reviewed:
            name, basis = reviewed[cid], "human_confirmed"
        elif key in cache:
            name, basis = cache[key], "model_asserted"
        else:
            name, basis = (_llm_name(llm, samples) if llm else ""), "model_asserted"
            drafted_now += 1
            if name:
                cache[key] = name
        rows.append({"issue": cid, "site": r.site, "kind": r.kind, "entries": int(r.texts),
                     "months": int(r.distinct_months), "name": name, "name_basis": basis, "samples": samples})
        if name:
            nodes.append({"id": cid, "name": name, "name_basis": basis})
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as fh:
        json.dump(cache, fh, indent=1)
    # review file (rule §2f-3): local, holds sample text; edits go into the profile's issue_names
    review = {"how_to_review": "Edit names in the plant profile under issue_names: {<issue id>: <name>}; "
                               "they are kept on rerun as human_confirmed.", "issues": rows}
    path = None
    if ctx.platform is not None:
        path = ctx.platform.save_artifact("review/A10_issue_names.json", review)
        base = ctx.data.get("issue_nodes") or {}
        # excluded issues: the reviewer's decision goes on the node, and any earlier draft is cleared
        # (an upsert only adds properties, so a stale name would otherwise stay with a new envelope)
        excl = [{**base[c], "excluded": reason, "name": "", "name_basis": "human_confirmed"}
                for c, reason in excluded.items() if c in base]
        if excl:
            ctx.platform.persist_many("issue_cluster", excl,
                                      Envelope(A10_issue_names.producer, ctx.run_id, "human", "human_confirmed"))
        for basis in ("model_asserted", "human_confirmed"):
            full = [{**base[n["id"]], **n} for n in nodes if n["id"] in base and n["name_basis"] == basis]
            if full:                                   # A9's required fields plus the name
                origin = "human" if basis == "human_confirmed" else "model"
                ctx.platform.persist_many("issue_cluster", full,
                                          Envelope(A10_issue_names.producer, ctx.run_id, origin, basis))
    ctx.data["issue_names"] = {x["issue"]: x["name"] for x in rows}
    return {"named": sum(1 for x in rows if x["name"]), "chosen": len(rows),
            "human_confirmed": sum(1 for x in rows if x["name_basis"] == "human_confirmed"),
            "from_cache": sum(1 for x in rows if x["name_basis"] == "model_asserted") - drafted_now,
            "llm_used": llm is not None, "review_file": path,
            "names": [{"issue": x["issue"], "site": x["site"], "kind": x["kind"], "name": x["name"],
                       "basis": x["name_basis"]} for x in rows]}


A10_issue_names = Method("A10", "issue names", "names-qwen25-v1", ["method:A9"], ["issue_names"], _a10, review=True)


# ============================================================================== A11 stated causes
def _a11(ctx: Context) -> Dict[str, Any]:
    """Stated causes: read the cause-stating entries inside recurring issues with the local model
    (only those not yet cached), then group them by outcome and attach them to issues."""
    from ...nlp import causal
    P = ctx.data["problem_units"]
    cfg = ctx.profile.get("causes") or {}
    cache_dir = os.path.join(ctx.run_dir, "cache")
    scope = P[P["cause"] & P["issue"].notna()] if "issue" in P else P[P["cause"]]
    rank = ctx.data["issues"].set_index("issue")["score"] if "issues" in ctx.data else pd.Series(dtype=float)
    # entries behind the strongest issues first, so a stopped run has covered what matters most
    order = scope.assign(score=scope["issue"].map(rank).fillna(0)).sort_values("score", ascending=False)
    cache = causal.extract(order["text"].tolist(), cache_dir, model=cfg.get("model", causal.MODEL)) \
        if cfg.get("extract", True) else causal.load_cache(cache_dir, cfg.get("model", causal.MODEL))
    S = causal.summarize(P.assign(issue=P.get("issue")), cache, rules=cfg.get("outcome_rules"))
    by_issue = {k: v for s_ in S.values() for k, v in s_.pop("by_issue").items()}
    ctx.data["causes_by_issue"] = by_issue
    return {"read": int(sum(v["read"] for v in S.values())),
            "with_relation": int(sum(v["with_relation"] for v in S.values())),
            "hedged": int(sum(v["hedged"] for v in S.values())), "by_site": S, "scope": int(len(scope)),
            "by_issue": by_issue, "issues_with_causes": len(by_issue)}


A11_stated_causes = Method("A11", "stated causes", "causal-qwen25-v1", ["method:A6", "method:A9"],
                           ["causes"], _a11)


# ========================================================================== A7 work-order threads
def _a7(ctx: Context) -> Dict[str, Any]:
    from ...protocol import Envelope
    from ...protocol.intents import derived_id
    from .logs import threads, worked_example
    th, d = threads(ctx)
    out = {"threads": int(len(th)), "with_event": int((th["kind"] != "no event").sum()),
           "event_first": int((th["kind"] == "event first").sum()),
           "precursor_candidates": int((th["kind"] == "precursor candidate").sum()),
           "by_kind": {str(k): int(v) for k, v in th["kind"].value_counts().items()},
           "wo_texts": int(len(d["text"].unique()))}
    wx = ctx.profile.get("worked_example")
    if wx:
        out["worked_example"] = worked_example(d, wx)
    if ctx.platform is None:
        return out
    # threads of 2+ distinct entries become derived concepts; single-entry threads are not concepts
    by_unit = _records_by_unit(ctx)
    env = Envelope(A7_threads.producer, ctx.run_id, "deterministic", "exact_id")
    multi = th[th["n_distinct"] >= 2]
    nodes, pairs = [], []
    dd = d.set_index(["site", "wo"])
    for (site, wo), r in multi.iterrows():
        texts = dd.loc[[(site, wo)], "text"]
        recs = sorted(x for t in texts for x in by_unit.get((site, t), []))
        if len(recs) < 2:
            continue
        cid = derived_id(A7_threads.producer, recs, prefix=f"{ctx.profile.get('plant', 'plant')}:thread",
                         key=f"{site}:{wo}")                     # same entries may cite two work orders
        nodes.append({"id": cid, "work_order": str(wo), "members": len(recs), "site": site, "kind": str(r["kind"])})
        pairs += [(x, cid) for x in recs]
    ctx.platform.persist_many("work_order_thread", nodes, env)
    res = ctx.platform.assert_relations("member_of_thread", "log_entry", "work_order_thread", pairs, env)
    out["graph"] = {"thread_nodes": len(nodes), **res}
    return out


A7_threads = Method("A7", "work-order threads", "wothreads-v1",
                    ["type:operator_log", "field:operator_log.date", "profile:threads.patterns"],
                    ["threads"], _a7)
