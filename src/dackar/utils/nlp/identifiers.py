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
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

# a token in ``token`` mode: starts with a letter or digit, then letters, digits, "_", "." or "-"
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")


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
            written in capitals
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
        self._shapes: List[Tuple[IdentifierType, int, Pattern[str]]] = [
            (t, i, re.compile(s)) for t in self.types for i, s in enumerate(t.shapes)]
        self._mask = re.compile("|".join(f"(?:{p})" for p in self.mask)) if self.mask else None
        self._skip = [re.compile(rf"\b{re.escape(w)}\s+\S+") for w in self.skip_after]
        self._reject = [re.compile(p) for p in self.reject]
        # keyed by the type entry, not its label: a label may have two entries (prefixed shapes
        # without a cue, plain numbers with one)
        self._cues = {id(t): re.compile(r"(?:^|[^A-Za-z0-9])(?:" + "|".join(re.escape(c) for c in t.cue_words)
                                          + r")\s*(?:#|NO\.?|NUMBER)?\s*[#:.\-]?\s*$", 0 if self.uppercase else re.IGNORECASE)
                      for t in self.types if t.cue_words}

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
        start: int or None, character offset in the original text; None when uppercasing changed
            the text's length, so offsets cannot be trusted
        end: int or None, end offset, as ``start``
        shape: int, the index of the matching shape within its type
    """
    label: str
    text: str
    raw: str
    start: Optional[int]
    end: Optional[int]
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


def _cued(cfg: IdentifierConfig, t: IdentifierType, text: str, start: int) -> bool:
    """
    True when the type needs no cue word, or one of its cue words comes right before ``start``.

    Args:
        cfg: IdentifierConfig, the configuration
        t: IdentifierType, the type
        text: str, the text being read
        start: int, where the identifier starts in ``text``

    Returns:
        cued: bool, whether the cue condition holds
    """
    rx = cfg._cues.get(id(t))
    return rx is None or bool(rx.search(text[max(0, start - 24):start]))


def _token_mode(text: str, cfg: IdentifierConfig) -> List[Identifier]:
    """
    Identifiers in ``token`` mode: the first type and shape matching a whole token decide.

    Args:
        text: str, the text
        cfg: IdentifierConfig, the configuration

    Returns:
        ids: list of Identifier, in the order found
    """
    u = text.upper() if cfg.uppercase else text
    offsets = len(u) == len(text)
    if cfg._mask is not None:
        u = cfg._mask.sub(_blank, u)
    for rx in cfg._skip:
        u = rx.sub(_blank, u)
    out = []
    for m in TOKEN.finditer(u):
        tok = m.group(0).rstrip(".-_")
        hit = None
        for t, i, rx in cfg._shapes:
            sm = rx.fullmatch(tok)
            if not sm:
                continue
            if sm.groups() and sm.group(1) in t.not_prefixes:
                break                                   # not an identifier of any type
            if not _cued(cfg, t, u, m.start()):
                continue                                # not this type without its cue; try the next
            hit = (t, i)
            break
        if hit is None:
            continue
        kept = _normalize(tok) if cfg.normalize else tok
        if _rejected(cfg, kept):
            continue
        start = m.start() if offsets else None
        out.append(Identifier(hit[0].label, kept, text[m.start():m.start() + len(tok)] if offsets else tok,
                              start, start + len(tok) if offsets else None, hit[1]))
    return out


def _search_mode(text: str, cfg: IdentifierConfig) -> List[Identifier]:
    """
    Identifiers in ``search`` mode: each shape searched for in turn, its first non-empty group taken.

    Args:
        text: str, the text
        cfg: IdentifierConfig, the configuration

    Returns:
        ids: list of Identifier, shape by shape, each in text order
    """
    u = text.upper() if cfg.uppercase else text
    offsets = len(u) == len(text)
    out = []
    for t, i, rx in cfg._shapes:
        for m in rx.finditer(u):
            # the first non-empty group; a shape with groups none of which matched gives nothing
            g = next((k for k in range(1, len(m.groups()) + 1) if m.group(k)), None) if m.groups() else 0
            if g is None:
                continue
            raw = m.group(g)
            if not raw or not _cued(cfg, t, u, m.start(g)):
                continue
            kept = _normalize(raw) if cfg.normalize else raw
            if _rejected(cfg, kept):
                continue
            s, e = m.span(g)
            out.append(Identifier(t.label, kept, text[s:e] if offsets else raw,
                                  s if offsets else None, e if offsets else None, i))
    return out


def find_ids(text: str, cfg: IdentifierConfig, labels: Optional[Sequence[str]] = None) -> List[Identifier]:
    """
    The identifiers in a text.

    Types are resolved before ``labels`` is applied, so a token claimed by an earlier type (a
    work-order number) is never returned as a later one (equipment), even when only the later type
    is asked for.

    Args:
        text: str, the text; empty or None gives no identifiers
        cfg: IdentifierConfig, the configuration
        labels: list of str, optional, keep only identifiers of these types (default: all)

    Returns:
        ids: list of Identifier, in the order found (``token`` mode: text order; ``search`` mode:
            shape by shape), each once when ``unique``, at most ``max_ids``
    """
    if not text:
        return []
    found = _token_mode(text, cfg) if cfg.mode == "token" else _search_mode(text, cfg)
    out, seen = [], set()
    for x in found:
        if cfg.unique:
            if (x.label, x.text) in seen:
                continue
            seen.add((x.label, x.text))
        out.append(x)
        if cfg.max_ids is not None and len(out) >= cfg.max_ids:
            break
    if labels is not None:
        out = [x for x in out if x.label in labels]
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
