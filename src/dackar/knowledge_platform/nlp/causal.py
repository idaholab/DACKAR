"""Grounded cause-effect extraction with a local language model, for the platform.

For each record that states a cause, a local model (Ollama; temperature 0, JSON output; no text leaves
the machine) returns ``(component, cause, effect, conjecture)`` for each stated cause. A grounding
check drops any cause or effect not written in the record, and any component sharing no word with it.
Fabricated causal claims are worse than none, so this errs toward precision.

Results are cached per plant run (``<run>/cache/causal_<model>.jsonl``, keyed by the sha1 of the text),
so a stopped run resumes and a rerun reads the cache only.

Effects are grouped into outcomes by an ordered rule list (first match wins), from the plant profile
(``causes.outcome_rules``) or the defaults here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd

MODEL = "qwen2.5:14b"

PROMPT = """You extract cause->effect relations from a single industrial maintenance record.
Return ONLY a JSON object. No prose, no markdown.

RULES
- Use ONLY what the text states. Never infer, generalize, or add outside knowledge.
- A relation = {"component": str, "cause": str, "effect": str, "conjecture": bool}:
    component : the equipment/part the relation is about, named as in the text
    cause     : the condition or mechanism that led to something (short phrase, from the text)
    effect    : the resulting failure/state/action (short phrase, from the text)
    conjecture: true if the text hedges (may, might, suspected, likely, appears, possibly); else false
- Emit a relation ONLY when component, cause, AND effect are all explicitly present. If any is
  missing, do not emit that relation.
- Keep cause and effect close to the wording in the text (<= ~6 words each).
- If the text states no causal relation, return {"relations": []}.

OUTPUT SHAPE
{"relations": [{"component": "...", "cause": "...", "effect": "...", "conjecture": false}]}

EXAMPLES
TEXT: "The pump tripped due to high bearing temperature."
JSON: {"relations":[{"component":"pump","cause":"high bearing temperature","effect":"tripped","conjecture":false}]}

TEXT: "Seal leakage may have been caused by shaft misalignment."
JSON: {"relations":[{"component":"seal","cause":"shaft misalignment","effect":"leakage","conjecture":true}]}

TEXT: "Replaced the gasket during the outage."
JSON: {"relations":[]}"""

# Outcome groups for effects written in operator logs; first match wins, anything else is "other".
DEFAULT_OUTCOME_RULES = [
    [r"\btrip|\bscram|runback|lockout|locked out|forced outage", "trip"],
    [r"\bstopped|shut\s*down|\bsecured|loss of", "stopped or shut down"],
    [r"would not|will not|did not|fail(?:ed|s)? to|unable|inability|not rotating|not running|not started|not closing|"
     r"not lit|no .{0,20}\blit\b|malfunction|stick|stuck", "failed to operate"],
    [r"excess\w*\s+run|run\s+(?:time|excess)|short\s*cycl|cycling", "excessive running"],
    [r"\bleak|drip|weep", "leak"],
    [r"vibrat|noise|shak|squeal|spinning", "vibration / noise"],
    [r"alarm|annunciat|alert", "alarm"],
    [r"downscale|upscale|offscale|spik|erratic|fluctuat|drift|indicat|reading", "bad indication"],
    [r"out of service|\boos\b|inoperable|\binop\b|unavailable|isolat", "out of service"],
    [r"fail|fault|broke|damage|non-functional|not working|trouble|worn|plugged|hung|smoke|spray", "failure"],
    # the crew's response rather than an equipment outcome
    [r"swap|tag|remov|replac|vent|flush|bypass|cleared|reset|\bclosed|\bopen|started|in service|cap\b|\bmn\b|qim|rebuil",
     "operator action"],
    [r"high|low|\blo\b|\bhi\b|lo-lo|hi-hi|increas|decreas|rise|elevat|pressure|level|temp", "abnormal parameter"],
]


def text_key(text: str) -> str:
    """
    Cache key of one text.

    Args:
        text: str, the record text

    Returns:
        key: str, the sha1 hex digest of the text
    """
    return hashlib.sha1(text.encode()).hexdigest()


def _norm(s: str) -> str:
    """
    Lowercase text with runs of white space collapsed to one space, for the grounding check.

    Args:
        s: str, the text

    Returns:
        text: str, the normalized text
    """
    return " ".join(str(s).lower().split())


def grounded(rel: Dict[str, Any], text: str) -> bool:
    """
    Whether a relation is written in the text it was extracted from.

    Cause and effect must appear in the text (after lowercasing and collapsing white space). The
    component must share with the text at least one of its words longer than two letters (a component
    with no such word passes).

    Args:
        rel: dict, a relation with ``component``, ``cause`` and ``effect``
        text: str, the record text

    Returns:
        ok: bool, True when the relation is grounded in the text
    """
    t = _norm(text)
    if _norm(rel["cause"]) not in t or _norm(rel["effect"]) not in t:
        return False
    toks = [w for w in _norm(rel["component"]).split() if len(w) > 2]
    return not toks or any(w in t for w in toks)


def parse(content: str) -> List[Dict[str, Any]]:
    """
    The model's JSON as clean relations; component, cause and effect all required.

    Anything that is not valid JSON with a ``relations`` list gives an empty list; a relation missing
    any of component, cause or effect is dropped.

    Args:
        content: str, the model's answer

    Returns:
        relations: list, dicts with ``component``, ``cause``, ``effect`` (stripped str) and
            ``conjecture`` (bool)
    """
    try:
        data = json.loads(content)
    except Exception:  # noqa: BLE001
        return []
    rels = data.get("relations") if isinstance(data, dict) else None
    if not isinstance(rels, list):
        return []
    out = []
    for r in rels:
        if not isinstance(r, dict):
            continue
        comp, cause, effect = (str(r.get(k) or "").strip() for k in ("component", "cause", "effect"))
        if comp and cause and effect:
            out.append({"component": comp, "cause": cause, "effect": effect, "conjecture": bool(r.get("conjecture", False))})
    return out


def build_llm(model: str = MODEL):
    """
    A temperature-0, JSON-mode local model, or None when the server or model is unavailable.

    The model is called once with a short message to check that the server is reachable and the model
    is pulled.

    Args:
        model: str, optional, the Ollama model name

    Returns:
        llm: ChatOllama or None, the model, or None when it cannot be reached
    """
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=model, temperature=0, format="json", num_ctx=8192)
        llm.invoke([("human", "ok")])               # liveness probe: server reachable, model pulled
        return llm
    except Exception:  # noqa: BLE001
        return None


def extract_one(llm, text: str) -> List[Dict[str, Any]]:
    """
    The grounded cause-effect relations the model reads in one record.

    An empty text or a failed call gives no relations; relations that fail ``grounded`` are dropped.

    Args:
        llm: ChatOllama, the local model from ``build_llm``
        text: str, the record text

    Returns:
        relations: list, dicts with ``component``, ``cause``, ``effect`` and ``conjecture``
    """
    if not text or not text.strip():
        return []
    try:
        resp = llm.invoke([("system", PROMPT), ("human", text.strip())])
    except Exception:  # noqa: BLE001 — one failed call leaves this record without relations
        return []
    content = resp.content if hasattr(resp, "content") else str(resp)
    return [r for r in parse(content) if grounded(r, text)]


def _cache_path(cache_dir: str, model: str) -> str:
    """
    Path of the cache file for one model.

    Args:
        cache_dir: str, the run's cache folder
        model: str, the model name

    Returns:
        path: str, ``<cache_dir>/causal_<model>.jsonl``, the model name lowercased with every run of
            other characters than letters and digits replaced by ``_``
    """
    return os.path.join(cache_dir, f"causal_{re.sub(r'[^a-z0-9]+', '_', model.lower())}.jsonl")


def load_cache(cache_dir: str, model: str = MODEL) -> Dict[str, List[Dict[str, Any]]]:
    """
    The relations already read for one model, from the run cache.

    A line cut short by a stopped run is skipped.

    Args:
        cache_dir: str, the run's cache folder
        model: str, optional, the model name

    Returns:
        cache: dict, ``{text key: [relation, ...]}``, empty when there is no cache file
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    path = _cache_path(cache_dir, model)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:            # a line cut short by a stopped run
                    continue
                out[r["k"]] = r["rel"]
    return out


def extract(texts: List[str], cache_dir: str, model: str = MODEL, llm=None,
            progress_every: int = 100) -> Dict[str, List[Dict[str, Any]]]:
    """
    Read each text not yet cached; append each result to the cache as it comes.

    Each distinct text not in the cache is read once, in order. When no model is available, the texts
    are left unread and the cache is returned as it is.

    Args:
        texts: list, the record texts
        cache_dir: str, the run's cache folder
        model: str, optional, the Ollama model name
        llm: ChatOllama, optional, a model to use; None builds one with ``build_llm``
        progress_every: int, optional, texts between progress messages

    Returns:
        cache: dict, ``{text key: [relation, ...]}`` for every text read so far, cached or new
    """
    done = load_cache(cache_dir, model)
    todo = list(dict.fromkeys(t for t in texts if text_key(t) not in done))
    if not todo:
        return done
    llm = llm or build_llm(model)
    if llm is None:
        print(f"  causal: no local model available; {len(todo):,} texts left unread", flush=True)
        return done
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    with open(_cache_path(cache_dir, model), "a", encoding="utf-8") as fh:
        for i, t in enumerate(todo, 1):
            rel = extract_one(llm, t)
            fh.write(json.dumps({"k": text_key(t), "rel": rel}) + "\n")
            fh.flush()
            done[text_key(t)] = rel
            if i % progress_every == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  causal {i:,}/{len(todo):,}  {el / 60:.1f} min, about {el / i * (len(todo) - i) / 60:.0f} min left",
                      flush=True)
    return done


def outcome_family(effect: str, rules: Optional[List[List[str]]] = None) -> str:
    """
    The outcome group of an effect: the label of the first rule whose pattern matches.

    Args:
        effect: str, the effect phrase
        rules: list, optional, ``[pattern, label]`` pairs in order; None means ``DEFAULT_OUTCOME_RULES``

    Returns:
        outcome: str, the matching label, or "other" when no rule matches
    """
    e = str(effect).lower()
    for rx, label in rules or DEFAULT_OUTCOME_RULES:
        if re.search(rx, e):
            return label
    return "other"


def norm_phrase(s: str) -> str:
    """
    A component or cause phrase in a form that groups well.

    Lowercase; characters other than letters, digits, ``/``, ``&`` and ``-`` become spaces; a leading
    unit or panel number and leading single train letters are dropped; equipment ids are kept.

    Args:
        s: str, the phrase

    Returns:
        phrase: str, the normalized phrase
    """
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/&\- ]", " ", str(s).lower())).strip()
    s = re.sub(r"^(?:\d{3}-\d{3}\s+)?\d+[a-z]?\s+(?=[a-z])", "", s)
    return re.sub(r"^(?:[a-z]\s+)+", "", s)


def summarize(E: pd.DataFrame, cache: Dict[str, Any], rules=None, top_n: int = 12) -> Dict[str, Any]:
    """
    Per site: totals, outcome groups with their most frequent (component, cause), and the stated
    causes per issue.

    Only rows flagged ``cause`` whose text is in the cache count. Counts ``n`` are distinct entries;
    ``n_conj`` is how many of them are hedged.

    Args:
        E: pd.DataFrame, the entries, with ``site``, ``text``, ``cause`` (bool) and optionally ``issue``
        cache: dict, ``{text key: [relation, ...]}`` from ``extract`` or ``load_cache``
        rules: list, optional, outcome rules for ``outcome_family``; None means the defaults
        top_n: int, optional, the most outcome groups kept per site

    Returns:
        summary: dict, per site: ``read`` (entries read), ``with_relation`` (entries with a relation),
            ``relations``, ``hedged``, ``outcomes`` (list, largest first, of ``{"outcome", "n",
            "n_conj", "mechanisms"}``, mechanisms being the top five ``{"component", "cause", "n",
            "n_conj"}``) and ``by_issue`` (``{issue: top four {"component", "cause", "outcome", "n",
            "n_conj"}}``)
    """
    rows = []
    for idx, r in E[E["cause"]].iterrows():
        rels = cache.get(text_key(r["text"]))
        if rels is None:
            continue
        for rel in rels:
            rows.append({"doc": idx, "site": r["site"], "issue": r.get("issue"),
                         "component": norm_phrase(rel["component"]), "cause": norm_phrase(rel["cause"]),
                         "effect": rel["effect"], "outcome": outcome_family(rel["effect"], rules),
                         "conjecture": bool(rel["conjecture"])})
    R = pd.DataFrame(rows, columns=["doc", "site", "issue", "component", "cause", "effect", "outcome", "conjecture"])
    out = {}
    for s, Es in E.groupby("site"):
        read = Es[Es["cause"] & Es["text"].map(lambda t: text_key(t) in cache)]
        Rs = R[R["site"] == s]
        outcomes = []
        for o, g in Rs.groupby("outcome"):
            mech = (g.groupby(["component", "cause"]).agg(n=("doc", "nunique"), n_conj=("conjecture", "sum")).reset_index()
                     .sort_values(["n", "component"], ascending=[False, True]))
            outcomes.append({"outcome": o, "n": int(g["doc"].nunique()), "n_conj": int(g.groupby("doc")["conjecture"].any().sum()),
                             "mechanisms": [{"component": m.component, "cause": m.cause, "n": int(m.n),
                                             "n_conj": int(min(m.n, m.n_conj))} for m in mech.head(5).itertuples()]})
        outcomes.sort(key=lambda o: -o["n"])
        by_issue = {}
        for iss, g in Rs[Rs["issue"].notna()].groupby("issue"):
            c = (g.groupby(["component", "cause", "outcome"]).agg(n=("doc", "nunique"), n_conj=("conjecture", "sum"))
                  .reset_index().sort_values("n", ascending=False))
            by_issue[iss] = [{"component": x.component, "cause": x.cause, "outcome": x.outcome,
                              "n": int(x.n), "n_conj": int(min(x.n, x.n_conj))} for x in c.head(4).itertuples()]
        out[str(s)] = {"read": int(len(read)), "with_relation": int(Rs["doc"].nunique()), "relations": int(len(Rs)),
                       "hedged": int(Rs["conjecture"].sum()), "outcomes": outcomes[:top_n], "by_issue": by_issue}
    return out
