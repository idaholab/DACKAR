# Copyright 2024, Battelle Energy Alliance, LLC  ALL RIGHTS RESERVED
"""Identifiers in free text, found by their written shape.

Records name things by identifier: equipment (``P-101``, ``CV-12345``), work orders, condition
reports, procedures and other documents. This module finds them in free text with a configuration
that holds everything plant-specific, so the same code serves any plant:

- **identifier types** (``IdentifierType``): each with a label (``equipment_id``, ``work_order``,
  ...), its shapes, prefixes that rule a match out, and optional cue words that must come right
  before it ("WO 12345", "CR# 12345");
- **how text is read** (``IdentifierConfig``): the matching mode, what is blanked before matching
  (dates, times), what is dropped after (date-like or range-like matches, document prefixes), and
  how matches are normalized and counted.

Types are tried in their configured order, so a token that fits two types is resolved by rule: a
plant that lists its work-order shape before its equipment shapes never reads a work-order number
as equipment.

Two matching modes:

- ``token``: the text is split into tokens, and the first type and shape that match a whole token
  decide. Suited to terse logs, where identifiers stand alone between spaces.
- ``search``: each shape is searched for anywhere in the text, shape by shape. Suited to documents,
  where identifiers sit inside longer strings.

``preset("rca_default")`` and ``preset("platform_default")`` reproduce, exactly, the finders that
the RCA NER adapter and the knowledge platform use today.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

# a token in ``token`` mode: starts with a letter or digit, then letters, digits, "_", "." or "-"
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")

# the text allowed between a cue word and its identifier: "#", "NO.", "NUMBER", then ":", "." or "-"
CUE_TAIL = r"\s*(?:#|NO\.?|NUMBER)?\s*[#:.\-]?\s*$"


def join_patterns(patterns: Sequence[str]) -> Optional[Pattern[str]]:
    """
    One regex matching any of several patterns, tried in order.

    A pattern that starts with a global inline flag (``(?i)``, ``(?x)``) has it turned into a scoped
    group (``(?i:...)``), since a global flag cannot stand inside an alternation.

    Args:
        patterns: list of str, the patterns

    Returns:
        regex: re.Pattern or None, the alternation; None when ``patterns`` is empty
    """
    parts = []
    for p in patterns:
        m = re.match(r"\(\?([aiLmsux]+)\)", p)
        parts.append(f"(?{m.group(1)}:{p[m.end():]})" if m else f"(?:{p})")
    return re.compile("|".join(parts)) if parts else None


def upper_same_length(text: str) -> str:
    """
    The text in capitals, with every character keeping its length, so character offsets stay valid.

    Plain ``str.upper`` is used when it keeps the length (almost always); otherwise characters whose
    capital form is longer (``ß`` becomes ``SS``) are left as they are.

    Args:
        text: str, the text

    Returns:
        upper: str, the uppercased text, as long as ``text``
    """
    u = text.upper()
    if len(u) == len(text):
        return u
    return "".join(c.upper() if len(c.upper()) == 1 else c for c in text)


@dataclass
class IdentifierType:
    """
    One kind of identifier and how it is written.

    Args:
        label: str, the type's label, used as the entity label (for example ``equipment_id``)
        shapes: list of str, regular expressions of the identifier; in ``token`` mode a shape must
            match a whole token, in ``search`` mode it is searched for. A shape's first capturing
            group, when it has one, is the identifier's prefix (and in ``search`` mode its text)
        not_prefixes: list of str, optional, prefixes (first capturing group) that mean the token is
            not an identifier at all; such a token is not tried against later types
        cue_words: list of str, optional, words one of which must come right before the identifier
            (optionally followed by ``#``, ``NO.`` or ``NUMBER``, and ``:``, ``.`` or ``-``), for example
            ``["WO", "W/O"]``; when the cue is missing the token is tried against the later types
    """
    label: str
    shapes: List[str]
    not_prefixes: List[str] = field(default_factory=list)
    cue_words: List[str] = field(default_factory=list)


@dataclass
class IdentifierConfig:
    """
    Everything plant-specific about finding identifiers.

    Args:
        types: list of IdentifierType, tried in this order
        mode: str, optional, ``token`` (default) or ``search`` (see the module docstring)
        uppercase: bool, optional, match on the uppercased text (default True); shapes are then
            written in capitals, and the list settings (prefixes, cue words, skip words) are
            uppercased when the configuration is built, so they may be written in any case
        mask: list of str, optional, patterns blanked before matching (dates, times)
        skip_after: list of str, optional, words whose next token is never an identifier
        reject: list of str, optional, patterns an identifier must not fully match (date-like,
            range-like); checked on the uppercased identifier
        reject_prefixes: list of str, optional, an identifier whose text before its first ``-`` is
            one of these is dropped (document references such as ``CR`` or ``WO``)
        normalize: bool, optional, normalize each identifier: strip surrounding punctuation, turn
            spaces and underscores into ``-``, collapse repeated ``-``, uppercase (default False)
        unique: bool, optional, keep each identifier once, at its first occurrence (default True)
        max_ids: int, optional, stop after this many identifiers (default: no limit)
        drop_contained: bool, optional, drop an identifier that is the trailing part of a longer
            one found in the same text, such as ``P-101`` within ``AFW-P-101`` (default False)
    """
    types: List[IdentifierType]
    mode: str = "token"
    uppercase: bool = True
    mask: List[str] = field(default_factory=list)
    skip_after: List[str] = field(default_factory=list)
    reject: List[str] = field(default_factory=list)
    reject_prefixes: List[str] = field(default_factory=list)
    normalize: bool = False
    unique: bool = True
    max_ids: Optional[int] = None
    drop_contained: bool = False

    def __post_init__(self):
        if self.mode not in ("token", "search"):
            raise ValueError(f"mode must be 'token' or 'search', not {self.mode!r}")
        if self.uppercase:                 # the text is matched in capitals, so are the list settings
            up = lambda xs: [x.upper() for x in xs]
            self.types = [replace(t, not_prefixes=up(t.not_prefixes), cue_words=up(t.cue_words)) for t in self.types]
            self.skip_after = up(self.skip_after)
        self.reject_prefixes = [x.upper() for x in self.reject_prefixes]     # compared with the uppercased identifier
        # (type position, type, shape index, regex); positions, not object identities, so a copied
        # or pickled configuration (spaCy's multiprocessing) keeps its cue requirements
        self._shapes: List[Tuple[int, IdentifierType, int, Pattern[str]]] = [
            (k, t, i, re.compile(s)) for k, t in enumerate(self.types) for i, s in enumerate(t.shapes)]
        self._mask = join_patterns(self.mask)
        self._skip = [re.compile(rf"\b{re.escape(w)}\s+\S+") for w in self.skip_after]
        self._reject = [re.compile(p) for p in self.reject]
        # one entry per type (a label may have two: prefixed shapes without a cue, plain numbers with one)
        self._cues = [re.compile(r"(?:^|[^A-Za-z0-9])(?:" + "|".join(re.escape(c) for c in t.cue_words) + ")" + CUE_TAIL,
                                 0 if self.uppercase else re.IGNORECASE) if t.cue_words else None
                      for t in self.types]
        # how far back a cue can start: the longest cue word and its tail
        self._cue_window = max([len(c) for t in self.types for c in t.cue_words] + [0]) + 16

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IdentifierConfig":
        """
        Build a configuration from plain data, for example a YAML section.

        Args:
            d: dict, the fields of ``IdentifierConfig``; ``types`` is a list of dicts with the
                fields of ``IdentifierType``

        Returns:
            config: IdentifierConfig, the configuration
        """
        d = dict(d)
        d["types"] = [t if isinstance(t, IdentifierType) else IdentifierType(**t) for t in d.get("types", [])]
        return cls(**d)

    def labels(self) -> List[str]:
        """
        The labels of the configured types, in order.

        Returns:
            labels: list of str, one per type
        """
        return [t.label for t in self.types]


@dataclass(frozen=True)
class Identifier:
    """
    One identifier found in a text.

    Args:
        label: str, its type's label
        text: str, the identifier as kept (uppercased in ``token`` mode with ``uppercase``,
            normalized with ``normalize``)
        raw: str, the identifier as written
        start: int, character offset in the original text
        end: int, end offset
        shape: int, the index of the matching shape within its type
    """
    label: str
    text: str
    raw: str
    start: int
    end: int
    shape: int


def _normalize(tag: str) -> str:
    """
    Normalize an identifier: strip, drop surrounding punctuation, use ``-`` as the separator, uppercase.

    Args:
        tag: str, the identifier as found

    Returns:
        tag: str, the normalized identifier
    """
    tag = tag.strip().strip(".,;:()[]{}<>\"'`")
    tag = re.sub(r"[_\s]+", "-", tag)
    tag = re.sub(r"-{2,}", "-", tag)
    return tag.upper()


def _blank(m: re.Match) -> str:
    """
    Blank a match with spaces of the same length, so character offsets stay valid.

    Args:
        m: re.Match, the match to blank

    Returns:
        blank: str, as many spaces as the match is long
    """
    return " " * len(m.group(0))


def _rejected(cfg: IdentifierConfig, tag: str) -> bool:
    """
    True when an identifier is ruled out by the ``reject`` patterns or the ``reject_prefixes``.

    Args:
        cfg: IdentifierConfig, the configuration
        tag: str, the identifier

    Returns:
        rejected: bool, whether to drop it
    """
    t = tag.upper()
    if any(r.fullmatch(t) for r in cfg._reject):
        return True
    return bool(cfg.reject_prefixes) and t.split("-")[0] in cfg.reject_prefixes


def _cued(cfg: IdentifierConfig, k: int, text: str, start: int) -> bool:
    """
    True when the type needs no cue word, or one of its cue words comes right before ``start``.

    Args:
        cfg: IdentifierConfig, the configuration
        k: int, the type's position in ``cfg.types``
        text: str, the text being read
        start: int, where the identifier starts in ``text``

    Returns:
        cued: bool, whether the cue condition holds
    """
    rx = cfg._cues[k]
    return rx is None or bool(rx.search(text[max(0, start - cfg._cue_window):start]))


def _token_mode(text: str, cfg: IdentifierConfig) -> List[Identifier]:
    """
    Identifiers in ``token`` mode: the first type and shape matching a whole token decide.

    Args:
        text: str, the text
        cfg: IdentifierConfig, the configuration

    Returns:
        ids: list of Identifier, in the order found
    """
    u = upper_same_length(text) if cfg.uppercase else text
    if cfg._mask is not None:
        u = cfg._mask.sub(_blank, u)
    for rx in cfg._skip:
        u = rx.sub(_blank, u)
    out = []
    for m in TOKEN.finditer(u):
        tok = m.group(0).rstrip(".-_")
        hit = None
        for k, t, i, rx in cfg._shapes:
            sm = rx.fullmatch(tok)
            if not sm:
                continue
            if sm.groups() and sm.group(1) in t.not_prefixes:
                break                                   # not an identifier of any type
            if not _cued(cfg, k, u, m.start()):
                continue                                # not this type without its cue; try the next
            hit = (t, i)
            break
        if hit is None:
            continue
        kept = _normalize(tok) if cfg.normalize else tok
        if _rejected(cfg, kept):
            continue
        s = m.start()
        out.append(Identifier(hit[0].label, kept, text[s:s + len(tok)], s, s + len(tok), hit[1]))
    return out


def _search_mode(text: str, cfg: IdentifierConfig) -> List[Identifier]:
    """
    Identifiers in ``search`` mode: each shape searched for in turn, its first non-empty group taken.

    A match overlapping a span already taken by an earlier type is dropped, so types resolve as in
    ``token`` mode; matches of the same type may overlap (``drop_contained`` deals with those).

    Args:
        text: str, the text
        cfg: IdentifierConfig, the configuration

    Returns:
        ids: list of Identifier, shape by shape, each in text order
    """
    u = upper_same_length(text) if cfg.uppercase else text
    out, taken = [], []                                 # taken: (start, end, type position)
    for k, t, i, rx in cfg._shapes:
        for m in rx.finditer(u):
            # the first non-empty group; a shape with groups none of which matched gives nothing
            g = next((k for k in range(1, len(m.groups()) + 1) if m.group(k)), None) if m.groups() else 0
            if g is None:
                continue
            raw = m.group(g)
            if not raw or not _cued(cfg, k, u, m.start(g)):
                continue
            kept = _normalize(raw) if cfg.normalize else raw
            if _rejected(cfg, kept):
                continue
            s, e = m.span(g)
            if any(tk != k and s < te and ts < e for ts, te, tk in taken):
                continue                                # claimed by an earlier type
            taken.append((s, e, k))
            out.append(Identifier(t.label, kept, text[s:e], s, e, i))
    return out


def find_ids(text: str, cfg: IdentifierConfig, labels: Optional[Sequence[str]] = None) -> List[Identifier]:
    """
    The identifiers in a text.

    Types are resolved before ``labels`` is applied, so a token claimed by an earlier type (a
    work-order number) is never returned as a later one (equipment), even when only the later type
    is asked for.

    Args:
        text: str, the text; empty, None or not a string (a missing value) gives no identifiers
        cfg: IdentifierConfig, the configuration
        labels: list of str, optional, keep only identifiers of these types (default: all)

    Returns:
        ids: list of Identifier, in the order found (``token`` mode: text order; ``search`` mode:
            shape by shape), each once when ``unique``, at most ``max_ids`` of the types asked for
    """
    if not isinstance(text, str) or not text:
        return []
    found = _token_mode(text, cfg) if cfg.mode == "token" else _search_mode(text, cfg)
    out, seen = [], set()
    for x in found:
        if labels is not None and x.label not in labels:
            continue
        if cfg.unique:
            if (x.label, x.text) in seen:
                continue
            seen.add((x.label, x.text))
        out.append(x)
        if cfg.max_ids is not None and len(out) >= cfg.max_ids:
            break
    if cfg.drop_contained:
        texts = {x.text for x in out}
        out = [x for x in out if not any(o != x.text and o.endswith("-" + x.text) for o in texts)]
    return out


# ============================================================================================ presets
# The finders in use before this module, as configurations. Their equivalence with the original
# code is tested (tests/utils/nlp/test_identifiers.py).

_RCA_SHAPES = [
    r"\b([A-Z]{1,6}-\d{1,6}[A-Z]{0,2})\b",            # P-101, MOV-204A, HX-10
    r"\b([A-Z]{2,6}-[A-Z]{1,6}-\d{1,6}[A-Z]{0,2})\b",  # AFW-P-101, RHR-MOV-204A
    r"\b([A-Z]{2,6}T-\d{1,6}[A-Z]{0,2})\b",            # PT-1102, TT-301, DPIT-12
    r"\b((?:M|A|F|P)?CV-\d{1,6}[A-Z]{0,2})\b",         # FCV-100, PCV-22
    r"\b((?:M|A)OV-\d{1,6}[A-Z]{0,2})\b",              # MOV-204A, AOV-10
    r"\b(BKR-\d{1,6}[A-Z]{0,2})\b",
    r"\b(RLY-\d{1,6}[A-Z]{0,2})\b",
]

PRESETS: Dict[str, Dict[str, Any]] = {
    # dackar.RCA.ner.equipment_ID_extractor.extract_equipment_ids, defaults
    "rca_default": {
        "mode": "search", "uppercase": False, "normalize": True, "unique": True, "max_ids": 500,
        "drop_contained": True,
        "types": [{"label": "equipment_id", "shapes": _RCA_SHAPES}],
        "reject": [r"\d{1,4}-\d{1,2}(?:-\d{1,2})?", r"\d{1,4}-\d{1,4}", r"[A-Z]-\d{1,2}"],
        "reject_prefixes": ["CR", "WO", "SOP", "ECA", "MR", "PM", "AR", "CAP", "PER", "ALM", "ANN"],
    },
    # knowledge platform A5, tag-shape mode, with the default plant profile
    "platform_default": {
        "mode": "token", "uppercase": True,
        "mask": [r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}-\d{1,2}-\d{4}\b",
                 r"\b\d{1,2}:\d{2}(?::\d{2})?\b"],
        "types": [{"label": "document_ref", "shapes": [r"(?:WO|WR|AR|MN)-?\d+"]},
                  {"label": "equipment_id", "not_prefixes": ["U"],
                   "shapes": [r"([A-Z]{1,3})-\d{1,5}[A-Z]{0,2}", r"\d[A-Z]{1,2}-\d{1,3}[A-Z]?", r"\d{2}[A-Z]-[A-Z]{2}"]}],
    },
}


def preset(name: str, **overrides) -> IdentifierConfig:
    """
    A named configuration from ``PRESETS``, with optional field overrides.

    Args:
        name: str, the preset's name (``rca_default`` or ``platform_default``)
        **overrides: Any, fields of ``IdentifierConfig`` to replace, for example ``max_ids=5``

    Returns:
        config: IdentifierConfig, the configuration

    Raises:
        KeyError: if there is no preset of that name
    """
    if name not in PRESETS:
        raise KeyError(f"no identifier preset {name!r}; known: {sorted(PRESETS)}")
    return IdentifierConfig.from_dict({**PRESETS[name], **overrides})
