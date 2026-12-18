"""Semantic recurrence: group problem entries that mean the same thing, logged at least a gap apart.

Steps (ported from the first plant's recurrence analysis, so results are unchanged):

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
    """
    Normalized form of one entry, so entries that differ only in dates, numbers or ids compare equal.

    The text is uppercased; the profile patterns ``date`` and ``time`` become ``DATE`` and ``TIME``,
    ``wo`` (when present) becomes ``WORKORDER``, ``person`` (when present) is removed, and ``tag``
    becomes ``EQUIP`` when ``mask_tags`` is set and the pattern exists. Any remaining number becomes
    ``N``, runs of white space collapse to one space, and the result is lowercased.

    Args:
        s: str, the entry text
        p: Profile, the plant profile, read for its compiled patterns
        mask_tags: bool, whether equipment tags are masked too

    Returns:
        text: str, the normalized, lowercase text
    """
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
    """
    Embed a batch of texts with one call to the local Ollama embedding endpoint.

    Texts longer than the model's context are truncated by the server. Network errors are not caught.

    Args:
        model: str, the embedding model name
        chunk: list, the texts to embed

    Returns:
        embeddings: list, one list of floats per text, in order
    """
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps({"model": model, "input": chunk, "truncate": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]


def _embed_batch(model: str, chunk: List[str], retries: int = 3) -> List:
    """
    Embed a batch, retrying on network errors, then one text at a time.

    A failed batch is retried ``retries`` times with a pause of 5, 10, 15 seconds and so on. If it still
    fails, each text is embedded on its own; a text that still fails gets no vector (None), which
    ``vectors`` later turns into a zero vector that links to nothing.

    Args:
        model: str, the embedding model name
        chunk: list, the texts to embed
        retries: int, optional, how many times the whole batch is tried

    Returns:
        embeddings: list, one list of floats (or None for a text that failed) per text, in order
    """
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
    """
    One unit vector per text in ``texts``, from the run cache, embedding only what is missing.

    The cache files ``vectors_<key>.npy`` and ``index_<key>.json`` in ``cache_dir`` are keyed by the
    model and the masking setting; each text is found by the sha1 of the text. Missing texts are
    embedded in batches and the cache is saved every ``save_every`` new vectors and at the end, so a
    stopped run resumes. A text the model could not embed gets a zero vector.

    Args:
        texts: pd.Index, the distinct normalized texts
        model: str, the embedding model name
        mask_tags: bool, the masking setting the texts were normalized with (part of the cache key)
        cache_dir: str, the run's cache folder
        batch: int, optional, texts per embedding call
        save_every: int, optional, new vectors to collect before the cache is written

    Returns:
        V: np.ndarray, float32 array of shape (len(texts), dim), row i the unit vector of ``texts[i]``
    """
    key = hashlib.sha1((model + "|" + str(mask_tags) + "|").encode()).hexdigest()[:8]
    vec_path, idx_path = os.path.join(cache_dir, f"vectors_{key}.npy"), os.path.join(cache_dir, f"index_{key}.json")
    V, keys = (np.load(vec_path), json.load(open(idx_path, encoding="utf-8"))) if os.path.exists(vec_path) and os.path.exists(idx_path) \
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
                json.dump(keys, open(idx_path, "w", encoding="utf-8"))
                print(f"  recurrence: embedded {done:,}/{len(todo):,} ({done / max(1e-9, time.time() - t0):.0f}/s)", flush=True)
        cached = {h: i for i, h in enumerate(keys)}
    return V[[cached[h] for h in hashes]]


def links(E: pd.DataFrame, Vn: np.ndarray, top_k: int, threshold: float, min_gap_days: int) -> pd.DataFrame:
    """
    Links between distinct normalized texts of one site that mean the same thing and recur.

    For each site, each normalized text is compared with every other one of that site (cosine
    similarity, by matrix product of unit vectors, in blocks of 4096 rows) and its ``top_k`` nearest are
    kept. A pair is linked when its similarity is at least ``threshold`` and the larger of the two gaps
    between the first date of one and the last date of the other is at least ``min_gap_days``.

    Args:
        E: pd.DataFrame, the problem units with columns ``site``, ``vi`` (row in ``Vn``) and ``dates``
            (sorted list of dates for each unit)
        Vn: np.ndarray, float32 unit vectors, one row per distinct normalized text
        top_k: int, nearest neighbours considered per text
        threshold: float, the least cosine similarity for a link
        min_gap_days: int, the least gap in days between the two texts' dates

    Returns:
        links: pd.DataFrame, columns ``site``, ``i``, ``j`` (rows of ``Vn``, ``i < j``) and ``sim``
            (float cosine similarity), one row per link
    """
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
    """
    Issue label per entry (missing when unlinked) and one description row per issue.

    Within each site, linked texts form connected components; each component is an issue labelled
    ``<site>-<component number>``, and every entry whose normalized text is in it gets that label.
    Each issue is then described by its entries, dates and wording (``ISSUE_COLUMNS``). Its kind is
    "monitored condition" when at least half of its entries are monitoring entries, else "recurring
    problem"; its score is sqrt(distinct months) x (0.25 + the larger of the event and symptom shares)
    x (1 - 0.6 x the routine share). An issue with more than ``max_cluster`` entries is marked
    ``probably_generic``.

    Args:
        E: pd.DataFrame, the problem units with columns ``site``, ``vi``, ``dates`` and ``text``, and
            optionally the flags ``event``, ``symptom``, ``monitoring`` and ``routine``
        L: pd.DataFrame, the links from ``links``
        p: Profile, the plant profile, read for the patterns ``wo`` (work-order citations) and ``noun``
            (equipment words), each used only when present
        max_cluster: int, the most entries an issue can have before it is marked ``probably_generic``

    Returns:
        tuple: (issue, issues)

            - issue: pd.Series, string label per row of ``E`` (same index), missing when the entry is in no
              issue
            - issues: pd.DataFrame, columns ``ISSUE_COLUMNS``, one row per issue, sorted with specific issues
              first, then by kind and by score (highest first); empty with the same columns when nothing
              recurs
    """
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
        """
        Share of an issue's entries that carry a flag.

        Args:
            g: pd.DataFrame, the entries of one issue
            col: str, the flag column

        Returns:
            share: float, the mean of the flag rounded to 2 places, or 0.0 when the column is absent
        """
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
    """
    Issue labels for the problem units ``E`` and the issue table, with the settings used.

    Normalizes each entry, embeds the distinct normalized texts, links them and groups the links into
    issues. Settings come from the profile section ``recurrence``: ``embed_model`` (default
    ``nomic-embed-text``), ``mask_tags`` (False), ``top_k`` (10), ``similarity`` (0.9),
    ``min_gap_days`` (7) and ``max_cluster`` (500).

    Args:
        E: pd.DataFrame, the problem units, with at least ``site``, ``text`` and ``dates``
        p: Profile, the plant profile
        cache_dir: str, the run's cache folder, for the embedding vectors

    Returns:
        tuple: (issue, issues, settings)

            - issue: pd.Series, string issue label per row of ``E``, missing when the entry is in no issue
            - issues: pd.DataFrame, the issue table from ``group``
            - settings: dict, ``threshold``, ``min_gap_days``, ``links`` (number of links) and
              ``distinct_normalized`` (number of distinct normalized texts)
    """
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
