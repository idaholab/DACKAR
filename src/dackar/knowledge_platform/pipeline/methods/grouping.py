"""Semantic recurrence: group problem entries that mean the same thing, logged at least a gap apart.

Steps (ported from the eSOMS recurrence notebook, cells rc07 to rc12, so results are unchanged):
1. **normalize** each entry: uppercase; dates, times, work orders and numbers masked; personnel ids
   removed; equipment tags masked when ``recurrence.mask_tags``; lowercase;
2. **embed** each distinct normalized text with the local embedding model, unit length; vectors are
   cached per run (``<run>/cache/vectors_<key>.npy`` and ``index_<key>.json``, keyed by the model and
   the masking setting; each text by the sha1 of its normalized form);
3. **link** two entries of one site when their cosine similarity is at least ``recurrence.similarity``
   (among each entry's ``top_k`` nearest) and their dates are at least ``min_gap_days`` apart;
4. **group** linked entries into connected components (issues) and describe each: entries, days,
   months, span, shares of event, symptom, monitoring and routine wording, work-order citations;
   kind = "monitored condition" when at least half are monitoring-plan entries, else "recurring
   problem"; score = sqrt(months) x (0.25 + max(event, symptom share)) x (1 - 0.6 x routine share).

These normalized vectors are a different space from the raw-text vectors in Chroma (A8); they stay in
the run cache, a private store used by this method only.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

OLLAMA_URL = "http://localhost:11434/api/embed"


def normalize(s: str, p, mask_tags: bool) -> str:
    s = s.upper()
    s = p.re("date").sub(" DATE ", s)
    s = p.re("time").sub(" TIME ", s)
    if p.has_pattern("wo"):
        s = p.re("wo").sub(" WORKORDER ", s)
    if p.has_pattern("person"):
        s = p.re("person").sub(" ", s)
    if mask_tags and p.has_pattern("tag"):
        s = p.re("tag").sub(" EQUIP ", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " N ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _post(model: str, chunk: List[str]) -> List[List[float]]:
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps({"model": model, "input": chunk, "truncate": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]


def _embed_batch(model: str, chunk: List[str], retries: int = 3) -> List:
    """Retry a failed batch with a growing pause; then embed one at a time; a text that still fails
    gets no vector (None), later a zero vector that links to nothing."""
    for attempt in range(retries):
        try:
            return _post(model, chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * (attempt + 1))
    out = []
    for t in chunk:
        try:
            out.extend(_post(model, [t]))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            out.append(None)
    return out


def vectors(texts: pd.Index, model: str, mask_tags: bool, cache_dir: str, batch: int = 128,
            save_every: int = 2000) -> np.ndarray:
    """One unit vector per text in ``texts``, from the run cache, embedding only what is missing."""
    key = hashlib.sha1((model + "|" + str(mask_tags) + "|").encode()).hexdigest()[:8]
    vec_path, idx_path = os.path.join(cache_dir, f"vectors_{key}.npy"), os.path.join(cache_dir, f"index_{key}.json")
    V, keys = (np.load(vec_path), json.load(open(idx_path))) if os.path.exists(vec_path) and os.path.exists(idx_path) \
        else (None, [])
    cached = {h: i for i, h in enumerate(keys)}
    hashes = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    todo = [i for i, h in enumerate(hashes) if h not in cached]
    if todo:
        os.makedirs(cache_dir, exist_ok=True)
        pend_v, pend_k, dim, done, t0 = [], [], None, 0, time.time()
        for b in range(0, len(todo), batch):
            idx = todo[b:b + batch]
            vecs = _embed_batch(model, [texts[i] for i in idx])
            dim = dim or next((len(v) for v in vecs if v is not None), None)
            for i, v in zip(idx, vecs):
                v = np.zeros(dim, "float32") if v is None else np.asarray(v, "float32")
                pend_v.append(v / (np.linalg.norm(v) + 1e-12))
                pend_k.append(hashes[i])
            done += len(idx)
            if len(pend_v) >= save_every or done == len(todo):            # resumable: saved as it goes
                block = np.vstack(pend_v)
                V = block if V is None else np.vstack([V, block])
                keys += pend_k
                pend_v, pend_k = [], []
                np.save(vec_path, V)
                json.dump(keys, open(idx_path, "w"))
                print(f"  recurrence: embedded {done:,}/{len(todo):,} ({done / max(1e-9, time.time() - t0):.0f}/s)", flush=True)
        cached = {h: i for i, h in enumerate(keys)}
    return V[[cached[h] for h in hashes]]


def links(E: pd.DataFrame, Vn: np.ndarray, top_k: int, threshold: float, min_gap_days: int) -> pd.DataFrame:
    """(site, i, j, sim) between distinct normalized texts ``i < j`` of one site."""
    import torch
    out = []
    for s in sorted(E["site"].unique()):
        sub = E[E["site"] == s]
        g = sub.groupby("vi")["dates"].agg(lambda x: sorted({d for ds_ in x for d in ds_}))
        vis = g.index.to_numpy()
        if len(vis) < 2:
            continue
        X = torch.from_numpy(Vn[vis])
        first, last = np.array([d[0] for d in g]), np.array([d[-1] for d in g])
        for a in range(0, len(vis), 4096):
            sim = X[a:a + 4096] @ X.T
            sim[torch.arange(sim.shape[0]), torch.arange(a, a + sim.shape[0])] = -1      # no self-links
            v, ix = torch.topk(sim, min(top_k, len(vis) - 1), dim=1)
            v, ix = v.numpy(), ix.numpy()
            for r in range(v.shape[0]):
                i = a + r
                for sv, j in zip(v[r], ix[r]):
                    if sv < threshold or j <= i:
                        continue
                    gap = max(abs((first[j] - last[i]) / np.timedelta64(1, "D")),
                              abs((first[i] - last[j]) / np.timedelta64(1, "D")))
                    if gap >= min_gap_days:
                        out.append((s, int(vis[i]), int(vis[j]), float(sv)))
    return pd.DataFrame(out, columns=["site", "i", "j", "sim"])


ISSUE_COLUMNS = ["issue", "site", "texts", "occurrence_days", "distinct_months", "first", "last", "span_months",
                 "share_event", "share_symptom", "share_monitoring", "share_routine", "entries_citing_wo",
                 "equipment_words", "probably_generic", "kind", "score"]


def group(E: pd.DataFrame, L: pd.DataFrame, p, max_cluster: int) -> Tuple[pd.Series, pd.DataFrame]:
    """Issue label per entry (missing when unlinked) and one description row per issue."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    issue = pd.Series(pd.NA, index=E.index, dtype="string")
    for s in sorted(E["site"].unique()):
        Ls = L[L["site"] == s]
        if Ls.empty:
            continue
        nodes = pd.Index(sorted(set(Ls["i"]) | set(Ls["j"])))
        a, b = nodes.get_indexer(Ls["i"]), nodes.get_indexer(Ls["j"])
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes),) * 2), directed=False)
        comp = pd.Series(lab, index=nodes)
        m = (E["site"] == s) & E["vi"].isin(nodes)
        issue.loc[m] = [f"{s}-{comp[v]}" for v in E.loc[m, "vi"]]
    mem = E[issue.notna()].assign(issue=issue[issue.notna()])
    wo_re = p.re("wo") if p.has_pattern("wo") else None
    noun_re = p.re("noun") if p.has_pattern("noun") else None
    mem = mem.assign(wo=mem["text"].str.upper().str.findall(wo_re).map(len) if wo_re else 0)

    def share(g, col):
        return round(g[col].mean(), 2) if col in g else 0.0

    rows = []
    for k, g in mem.groupby("issue"):
        d = sorted({x for ds_ in g["dates"] for x in ds_})
        months = {(x.year, x.month) for x in pd.to_datetime(d)}
        words = collections.Counter(w for t in g["text"].str.upper() for w in set(noun_re.findall(t))) if noun_re \
            else collections.Counter()
        rows.append({"issue": k, "site": g["site"].iloc[0], "texts": len(g), "occurrence_days": len(d),
                     "distinct_months": len(months), "first": d[0], "last": d[-1],
                     "span_months": round((d[-1] - d[0]) / np.timedelta64(1, "D") / 30.4, 1),
                     "share_event": share(g, "event"), "share_symptom": share(g, "symptom"),
                     "share_monitoring": share(g, "monitoring"), "share_routine": share(g, "routine"),
                     "entries_citing_wo": int((g["wo"] > 0).sum()),
                     "equipment_words": ", ".join(w for w, _ in words.most_common(3)), "probably_generic": len(g) > max_cluster})
    R = pd.DataFrame(rows, columns=ISSUE_COLUMNS[:-2])
    if R.empty:                       # nothing recurs: the same columns, so later methods need no special case
        return issue, pd.DataFrame(columns=ISSUE_COLUMNS)
    R["kind"] = np.where(R["share_monitoring"] >= 0.5, "monitored condition", "recurring problem")
    content = R[["share_event", "share_symptom"]].max(axis=1)
    R["score"] = np.sqrt(R["distinct_months"]) * (0.25 + content) * (1 - 0.6 * R["share_routine"])
    R = R.sort_values(["probably_generic", "kind", "score"], ascending=[True, False, False]).reset_index(drop=True)
    return issue, R


def recurrence(E: pd.DataFrame, p, cache_dir: str) -> Tuple[pd.Series, pd.DataFrame, Dict[str, Any]]:
    """Issue labels for the problem units ``E`` and the issue table, with the settings used."""
    cfg = p.get("recurrence") or {}
    model, mask_tags = cfg.get("embed_model", "nomic-embed-text"), bool(cfg.get("mask_tags", False))
    E = E.copy()
    E["norm"] = [normalize(s, p, mask_tags) for s in E["text"]]
    uniq = pd.Index(E["norm"].unique())
    Vn = vectors(uniq, model, mask_tags, cache_dir)
    E["vi"] = uniq.get_indexer(E["norm"])
    L = links(E, Vn, int(cfg.get("top_k", 10)), float(cfg.get("similarity", 0.9)), int(cfg.get("min_gap_days", 7)))
    issue, R = group(E, L, p, int(cfg.get("max_cluster", 500)))
    return issue, R, {"threshold": float(cfg.get("similarity", 0.9)), "min_gap_days": int(cfg.get("min_gap_days", 7)),
                      "links": int(len(L)), "distinct_normalized": int(len(uniq))}
