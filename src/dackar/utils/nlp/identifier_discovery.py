# Copyright 2024, Battelle Energy Alliance, LLC  ALL RIGHTS RESERVED
"""Discover how a plant writes its identifiers, from its own text, for a person to review.

A new plant often has no equipment list, and nobody has written down its tag conventions.
``discover_shapes`` reads the plant's text, groups identifier-like tokens by their written shape,
gathers the evidence that tells equipment IDs from work-order numbers, dates, quantities and other
look-alikes, and proposes a shape (a regular expression) and a type for each group. A person reviews
the proposals; ``to_config`` turns the accepted ones into an ``IdentifierConfig`` for
``dackar.utils.nlp.identifiers.find_ids``.

How tokens are grouped. Each token mixing letters and digits (or a long number) gets a
**signature**: letters become ``A``, digits ``9``, separators stay (``P-123A`` becomes ``A-9A``). A
**family** pools the signatures that differ only by a trailing letter suffix (``A-9`` and ``A-9A``),
so ``P-101`` and ``P-101A`` fall together. A family's regex spans the run lengths seen.

The evidence per family (and per prefix, for families that start with letters):

- **occurrences**, distinct tokens and texts;
- **recurrence**: the share of occurrences whose token is seen in two or more months (when dates
  are given); equipment comes back, one-off codes do not;
- **equipment context**: the share of occurrences with an equipment word (DACKAR's entity library)
  within a few words;
- **cue words**: the share carrying a document cue as its own prefix (``WO-12345``), or preceded by
  one ("WO", "CR", "PROC", "per"); the own prefix wins, being the more specific;
- **look-alikes**: the share shaped like a date, range, decimal, version or quantity with a unit;
- **prefixes**: how many distinct letter prefixes, and how concentrated (tags use a handful).

The tables include example tokens, which are plant data: keep them local.
"""
from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .identifiers import CUE_TAIL, PRESETS, TOKEN, IdentifierConfig, join_patterns, upper_same_length

# Cue words that mark a document identifier, by type. A plant can pass its own.
DEFAULT_CUES: Dict[str, List[str]] = {
    "work_order": ["WO", "W/O", "WR", "WORK ORDER", "WORK REQUEST"],
    "condition_report": ["CR", "NCR", "AR", "CAP", "CONDITION REPORT", "ACTION REQUEST"],
    "procedure": ["PROC", "PROCEDURE", "SOP", "OP", "SP", "TP"],
    "document_ref": ["PER", "IAW", "REF", "DWG", "DRAWING"],
}

# Shapes that are not identifiers whatever their evidence: dates, ranges, decimals, versions,
# times, and numbers with an engineering unit.
UNITS = ("VDC|VAC|KV|MV|V|A|MA|KA|KW|MW|KVA|MVA|HP|GPM|GPH|LPM|PSIG|PSID|PSIA|PSI|DEGF|DEGC|DEG|F|C|K|"
         "IN|FT|MM|CM|M|LB|LBS|KG|RPM|HZ|KHZ|PCT|PPM|PPB|MIL|MILS|SEC|MIN|HR|HRS|GAL|BBL")
LOOKALIKES = [re.compile(p) for p in (
    r"\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?",       # dates and date-like
    r"\d+-\d+",                                    # ranges
    r"\d+\.\d+(?:\.\d+)*",                         # decimals, versions
    r"\d{1,2}:\d{2}(?::\d{2})?",                   # times
    r"REV\d+[A-Z]?|R\d{1,2}",                      # revisions
    r"\d+(?:ST|ND|RD|TH)",                         # ordinals
    rf"\d+(?:\.\d+)?(?:{UNITS})",                  # quantities with a unit
)]


def equipment_words(xlsx: Optional[str] = None, prefixes: Sequence[str] = ("ast_", "comp_")) -> set:
    """
    Equipment words from DACKAR's entity keyword library.

    Single-word keywords are taken as they are; a multi-word keyword contributes its last word, its
    head noun ("wedge anchor" gives "anchor").

    Args:
        xlsx: str, optional, the keyword library (default: DACKAR's ``data/tag_keywords_lists.xlsx``)
        prefixes: list of str, optional, the label prefixes that mark equipment (default ``ast_``
            and ``comp_``)

    Returns:
        words: set of str, lowercase
    """
    from pathlib import Path
    from dackar.utils.tagKeywordListReader import entityLibrary
    xlsx = xlsx or str(Path(__file__).resolve().parents[4] / "data" / "tag_keywords_lists.xlsx")
    words = set()
    for p in entityLibrary(xlsx).patternCreator():
        if p["label"].startswith(tuple(prefixes)) and isinstance(p["pattern"], str):
            w = p["pattern"].strip().lower().split()
            if w and len(w[-1]) > 2:
                words.add(w[-1])
    return words


def _runs(tok: str) -> List[str]:
    """
    A token split into runs of letters, runs of digits and single other characters.

    Args:
        tok: str, the token (uppercase)

    Returns:
        runs: list of str, in order
    """
    return re.findall(r"[A-Z]+|\d+|[^A-Z\d]", tok)


def _family(runs: List[str]) -> tuple:
    """
    The family key of a token: its run types, with a trailing letter run after a digit run dropped
    when at least two runs remain (``P-101A`` joins ``P-101``; ``480VAC`` stays apart from plain
    numbers).

    Args:
        runs: list of str, the token's runs

    Returns:
        key: tuple, the run types (``A``, ``9`` or the separator itself)
    """
    kinds = tuple("A" if r.isalpha() else "9" if r.isdigit() else r for r in runs)
    if len(kinds) >= 3 and kinds[-1] == "A" and kinds[-2] == "9":
        kinds = kinds[:-1]
    return kinds


def _candidate(tok: str, min_digits: int) -> bool:
    """
    True when a token could be an identifier: it mixes letters and digits, or is a number with a
    separator, or a plain number of at least ``min_digits`` digits.

    Args:
        tok: str, the token
        min_digits: int, the shortest plain number kept

    Returns:
        candidate: bool, whether to consider the token
    """
    has_d = any(c.isdigit() for c in tok)
    if not has_d:
        return False
    if any(c.isalpha() for c in tok) or "-" in tok:
        return True
    return tok.isdigit() and len(tok) >= min_digits


@dataclass
class Discovery:
    """
    The result of ``discover_shapes``.

    Args:
        families: pd.DataFrame, one row per shape family, ranked (see ``discover_shapes``)
        prefixes: pd.DataFrame, one row per (family, letter prefix) with enough occurrences
        cues: dict, the cue words used, by type
        mask: list of str, the patterns blanked before reading
    """
    families: pd.DataFrame
    prefixes: pd.DataFrame
    cues: Dict[str, List[str]]
    mask: List[str]


def discover_shapes(texts: Iterable[str], dates: Optional[Sequence[Any]] = None, *,
                    words: Optional[set] = None, cues: Optional[Dict[str, List[str]]] = None,
                    mask: Optional[List[str]] = None, window: int = 3, min_count: int = 5,
                    min_digits: int = 5, min_distinct: int = 10, n_examples: int = 5,
                    lookalike_share: float = 0.5, cue_share: float = 0.5,
                    evidence_share: float = 0.2) -> Discovery:
    """
    Group the identifier-like tokens of a plant's text by shape, and propose a shape and type each.

    The suggested type follows these rules, in order (the shares are parameters):

    1. **plain numbers** (no letters) are never equipment: they take the type of their most
       frequent cue word when it occurs at least ``min_count`` times, else ``none``. In the
       configuration they then need that cue ("WO 4471230"), so readings and counts are never read
       as identifiers, and a cued "4471230-01" is a work order while an uncued "10-15" is not;
    2. ``none`` when at least ``lookalike_share`` of the occurrences look like dates, ranges,
       decimals, versions, times, ordinals or quantities;
    3. a document type (``work_order``, ``condition_report``, ...) when at least ``cue_share`` carry
       a cue word, the type of the most frequent cue;
    4. ``unclear`` for dotted families (section and step numbers) and families with fewer than
       ``min_distinct`` distinct tokens (prefix rows have no such minimum);
    5. ``equipment_id`` when the tokens recur over months, or sit next to equipment words, for at
       least ``evidence_share`` of the occurrences;
    6. ``unclear`` otherwise.

    The equipment suggestion is a ranking for review, not a decision: on terse operator logs the
    evidence separates equipment from other codes only weakly (tested on two plants), so which
    families and prefixes are equipment is for a person to confirm, or for an equipment list.

    Families are ranked by ``score`` = log(1 + distinct tokens) x (0.5 + equipment context share) x
    (0.5 + recurring share), over the families not suggested as ``none``.

    Args:
        texts: iterable of str, the texts (distinct texts are enough; each is read once)
        dates: sequence, optional, aligned with ``texts`` by position: a date, or several dates (a
            list, array or Series), per text; enables the recurrence evidence
        words: set of str, optional, lowercase equipment words (default: ``equipment_words()``;
            pass an empty set to skip the context evidence)
        cues: dict, optional, cue words by type (default ``DEFAULT_CUES``)
        mask: list of str, optional, patterns blanked before reading (default: the date and time
            patterns of the ``platform_default`` preset)
        window: int, optional, how many words on each side count as context (default 3)
        min_count: int, optional, the fewest occurrences for a family or prefix to be listed
            (default 5)
        min_digits: int, optional, the shortest plain number considered (default 5)
        min_distinct: int, optional, the fewest distinct tokens for an equipment suggestion (default 10)
        n_examples: int, optional, example tokens kept per row (default 5)
        lookalike_share: float, optional, see rule 1 (default 0.5)
        cue_share: float, optional, see rule 2 (default 0.5)
        evidence_share: float, optional, see rule 3 (default 0.2)

    Returns:
        discovery: Discovery, with ``families`` (columns ``family``, ``regex``, ``occurrences``,
            ``distinct``, ``texts``, ``recurring``, ``context``, ``cued``, ``top_cue``, ``lookalike``,
            ``prefixes``, ``top_prefix_share``, ``suggested``, ``score``, ``examples``) and ``prefixes``
            (``family``, ``prefix``, ``occurrences``, ``distinct``, ``context``, ``cued``, ``top_cue``,
            ``suggested``, ``examples``)
    """
    words = equipment_words() if words is None else {w.lower() for w in words}
    cues = cues or DEFAULT_CUES
    mask = list(mask if mask is not None else PRESETS["platform_default"]["mask"])
    mask_rx = join_patterns(mask) or re.compile(r"(?!)")
    cue_of = {c.upper(): t for t, cs in cues.items() for c in cs}
    cue_rx = re.compile(r"(?:^|[^A-Z0-9])(" + "|".join(re.escape(c) for c in sorted(cue_of, key=len, reverse=True))
                        + ")" + CUE_TAIL)
    cue_window = max(map(len, cue_of), default=0) + 16

    fam = collections.defaultdict(lambda: {"n": 0, "tokens": collections.Counter(), "texts": 0, "ctx": 0,
                                           "cued": 0, "cue": collections.Counter(), "look": 0,
                                           "lens": collections.defaultdict(set), "suffix": set(),
                                           "prefix": collections.defaultdict(lambda: {"n": 0, "tokens": collections.Counter(),
                                                                                      "ctx": 0, "cued": 0, "cue": collections.Counter()})})
    months = collections.defaultdict(set)              # token: months seen
    texts = list(texts)
    dates = list(dates) if dates is not None else None         # by position, whatever the index
    for k, text in enumerate(texts):
        if not isinstance(text, str) or not text:               # missing values
            continue
        u = mask_rx.sub(lambda m: " " * len(m.group(0)), upper_same_length(text))
        toks = [(m.start(), m.group(0).rstrip(".-_")) for m in TOKEN.finditer(u)]
        lowered = [t.lower() for _, t in toks]
        seen_fams = set()
        when = dates[k] if dates is not None else None
        if when is None or (np.isscalar(when) and pd.isna(when)):
            when = []
        elif isinstance(when, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
            when = list(when)
        else:
            when = [when]
        for i, (start, tok) in enumerate(toks):
            if not _candidate(tok, min_digits):
                continue
            runs = _runs(tok)
            key = _family(runs)
            f = fam[key]
            f["n"] += 1
            f["tokens"][tok] += 1
            seen_fams.add(key)
            for j, r in enumerate(runs[:len(key)]):
                f["lens"][j].add(len(r))
            f["suffix"].add(len(runs[-1]) if len(runs) > len(key) else 0)
            near = lowered[max(0, i - window):i] + lowered[i + 1:i + 1 + window]
            ctx = any(w in words for w in near)
            m = cue_rx.search(u[max(0, start - cue_window):start])
            own = runs[0] if runs[0].isalpha() and runs[0] in cue_of else None
            cue = own or (m.group(1) if m else None)         # the token's own prefix is the more specific cue
            look = any(rx.fullmatch(tok) for rx in LOOKALIKES)
            f["ctx"] += ctx
            f["cued"] += cue is not None
            f["look"] += look
            if cue:
                f["cue"][cue_of[cue]] += 1
            if runs[0].isalpha():
                pr = f["prefix"][runs[0]]
                pr["n"] += 1
                pr["tokens"][tok] += 1
                pr["ctx"] += ctx
                pr["cued"] += cue is not None
                if cue:
                    pr["cue"][cue_of[cue]] += 1
            for d in when:
                d = pd.Timestamp(d)
                if not pd.isna(d):
                    months[tok].add((d.year, d.month))
        for key in seen_fams:
            fam[key]["texts"] += 1

    def suggest(key, look, cued, top_cue, cue_n, recurring, ctx, distinct):
        letters, dotted = "A" in key, "." in key
        if not letters:                   # plain numbers: typed only by their cue words, never equipment
            return top_cue if top_cue and cue_n >= min_count else "none"
        if look >= lookalike_share:
            return "none"
        if cued >= cue_share and top_cue:
            return top_cue
        if dotted or distinct < min_distinct:
            return "unclear"              # section and step numbers; too little support
        if max(recurring if recurring == recurring else 0.0, ctx) >= evidence_share:
            return "equipment_id"
        return "unclear"

    def regex(key, lens, suffix):
        parts = []
        for j, kind in enumerate(key):
            lo, hi = min(lens[j]), max(lens[j])
            q = f"{{{lo}}}" if lo == hi else f"{{{lo},{hi}}}"
            if kind == "A":
                parts.append(("(" if j == 0 else "") + f"[A-Z]{q}" + (")" if j == 0 else ""))
            elif kind == "9":
                parts.append(rf"\d{q}")
            else:
                parts.append(re.escape(kind))
        hi = max(suffix)
        if hi:
            parts.append(f"[A-Z]{{{min(suffix)},{hi}}}" if min(suffix) else f"[A-Z]{{0,{hi}}}")
        return "".join(parts)

    rows, prows = [], []
    for key, f in fam.items():
        if f["n"] < min_count:
            continue
        distinct = len(f["tokens"])
        rec = (sum(n for t, n in f["tokens"].items() if len(months[t]) >= 2) / f["n"]) if dates is not None else float("nan")
        ctx, cued, look = f["ctx"] / f["n"], f["cued"] / f["n"], f["look"] / f["n"]
        top_cue = f["cue"].most_common(1)[0][0] if f["cue"] else None
        pref = collections.Counter({p: v["n"] for p, v in f["prefix"].items()})
        top5 = sum(n for _, n in pref.most_common(5)) / f["n"] if pref else float("nan")
        sug = suggest(key, look, cued, top_cue, f["cue"][top_cue] if top_cue else 0, rec, ctx, distinct)
        score = 0.0 if sug == "none" else math.log1p(distinct) * (0.5 + ctx) * (0.5 + (rec if rec == rec else 0.0))
        rows.append({"family": "".join(key), "regex": regex(key, f["lens"], f["suffix"]), "occurrences": f["n"],
                     "distinct": distinct, "texts": f["texts"], "recurring": rec, "context": ctx, "cued": cued,
                     "top_cue": top_cue, "lookalike": look, "prefixes": len(pref), "top_prefix_share": top5,
                     "cue_counts": dict(f["cue"]), "suggested": sug, "score": score,
                     "examples": [t for t, _ in f["tokens"].most_common(n_examples)]})
        for p, v in f["prefix"].items():
            if v["n"] < min_count:
                continue
            pc, pq = v["ctx"] / v["n"], v["cued"] / v["n"]
            ptop = v["cue"].most_common(1)[0][0] if v["cue"] else None
            prec = (sum(n for t, n in v["tokens"].items() if len(months[t]) >= 2) / v["n"]) if dates is not None else float("nan")
            prows.append({"family": "".join(key), "prefix": p, "occurrences": v["n"], "distinct": len(v["tokens"]),
                          "context": pc, "cued": pq, "top_cue": ptop, "recurring": prec,
                          # no minimum of distinct tokens here: a plant may have few pumps under one prefix
                          "suggested": suggest(key, 0.0, pq, ptop, v["cue"][ptop] if ptop else 0, prec, pc, min_distinct),
                          "examples": [t for t, _ in v["tokens"].most_common(n_examples)]})
    fcols = ["family", "regex", "occurrences", "distinct", "texts", "recurring", "context", "cued", "top_cue",
             "lookalike", "prefixes", "top_prefix_share", "cue_counts", "suggested", "score", "examples"]
    pcols = ["family", "prefix", "occurrences", "distinct", "context", "cued", "top_cue", "recurring", "suggested", "examples"]
    families = pd.DataFrame(rows, columns=fcols).sort_values(["score", "occurrences"], ascending=False).reset_index(drop=True)
    prefixes = pd.DataFrame(prows, columns=pcols).sort_values(["family", "occurrences"], ascending=[True, False]).reset_index(drop=True)
    return Discovery(families, prefixes, cues, mask)


def to_config(d: Discovery, accept: Optional[Dict[str, str]] = None, mode: str = "token",
              min_cue_count: int = 5) -> IdentifierConfig:
    """
    Turn reviewed proposals into an identifier configuration.

    Document types come first, so their numbers are never read as equipment; equipment comes last.
    In every accepted family that starts with letters, the prefixes suggested as a document type get
    a shape limited to them (``(WO|WR)-\\d{5}``), with no cue needed, since the prefix is the cue:
    ``WO-45101`` is a work order even though it shares the ``A-9`` shape with equipment. A document
    family of plain numbers needs one of its type's cue words before it ("WO 4471230"). In the
    equipment shapes, those document prefixes are ruled out (``not_prefixes``).

    The review is the two tables: change a row's ``suggested`` value (in ``d.families`` or
    ``d.prefixes``) before calling, or pass ``accept`` for the families.

    Args:
        d: Discovery, the result of ``discover_shapes``
        accept: dict, optional, family signature to the type it is accepted as (``equipment_id``,
            ``work_order``, ...); families not listed are left out. Default: every family whose
            suggestion is neither ``none`` nor ``unclear``, as suggested
        mode: str, optional, the matching mode of the configuration (default ``token``)
        min_cue_count: int, optional, an accepted plain-number family also gets a cued shape for
            every other document type whose cue precedes it at least this often (default 5), so
            numbers after "CR" are condition reports even in a family accepted as work orders

    Returns:
        config: IdentifierConfig, document types first (in the order of ``d.cues``), then
            ``equipment_id``
    """
    if accept is None:
        accept = {r.family: r.suggested for r in d.families.itertuples() if r.suggested not in ("none", "unclear")}
    regex = dict(zip(d.families["family"], d.families["regex"]))
    cue_counts = dict(zip(d.families["family"], d.families["cue_counts"]))
    pref = d.prefixes
    types: List[Dict[str, Any]] = []
    for typ in d.cues:
        prefixed, plain = [], []
        for fam_sig, t in accept.items():
            # this type's own prefixes in any accepted family: WO-45101 within the A-9 equipment shape
            own = sorted(pref.loc[(pref["family"] == fam_sig) & (pref["suggested"] == typ), "prefix"])
            if fam_sig.startswith("A") and own:
                prefixed.append(re.sub(r"^\(\[A-Z\]\{[^}]*\}\)", "(" + "|".join(map(re.escape, own)) + ")", regex[fam_sig]))
            elif t == typ or ("A" not in fam_sig and t in d.cues and cue_counts[fam_sig].get(typ, 0) >= min_cue_count):
                plain.append(regex[fam_sig])            # needs the type's cue word in the configuration
        if prefixed:
            types.append({"label": typ, "shapes": prefixed})
        if plain:
            types.append({"label": typ, "shapes": plain, "cue_words": d.cues[typ]})
    equip = [regex[f] for f, t in accept.items() if t == "equipment_id"]
    if equip:
        doc_prefixes = sorted(set(pref.loc[pref["family"].isin(accept) & pref["suggested"].isin(set(d.cues)), "prefix"]))
        types.append({"label": "equipment_id", "shapes": equip, "not_prefixes": doc_prefixes})
    return IdentifierConfig.from_dict({"mode": mode, "mask": d.mask, "types": types})
