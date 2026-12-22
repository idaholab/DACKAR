"""Identifiers in free text (dackar.utils.nlp.identifiers).

The presets must reproduce the finders in use before the module exactly: the RCA extractor's own
tests are re-run through the ``rca_default`` preset, and both presets are compared with the
original code on generated texts. The texts are synthetic; no plant data.
"""
import random
import re
from pathlib import Path

import pytest
import yaml

from dackar.utils.nlp.identifiers import (PRESETS, IdentifierConfig, IdentifierType, find_ids, preset)

REPO = Path(__file__).resolve().parents[3]


def rca(text, **kw):
    """The ``rca_default`` preset, returning identifier texts as extract_equipment_ids does."""
    patterns = kw.pop("patterns", None)
    if patterns is not None:
        kw["types"] = [{"label": "equipment_id", "shapes": patterns}]
    return [x.text for x in find_ids(text, preset("rca_default", **kw))]


# ------------------------------------------------------- the RCA extractor's tests, through the preset
def test_rca_basic_extraction():
    assert "P-101" in rca("Pump P-101 tripped.")
    out = rca("MOV-204A failed to stroke; PT-1102 reading high.")
    assert "MOV-204A" in out and "PT-1102" in out
    assert rca("") == [] and rca(None) == []


def test_rca_case_sensitivity():
    assert "P-101" in rca("inspect P-101 today")
    assert rca("inspect p-101 and mov-204a today") == []
    out = rca("P-101 and p-102 both checked")
    assert "P-101" in out and "P-102" not in out


def test_rca_flags():
    assert "MOV-204A" in rca("valve (MOV-204A).")
    assert rca("P-101, then PT-1102, then P-101 again") == ["P-101", "PT-1102"]
    assert rca("P-101 and P-101", unique=False).count("P-101") == 2
    assert len(rca(" ".join(f"PT-{i:04d}" for i in range(1, 20)), max_ids=5)) == 5


def test_rca_false_positives_and_containment():
    out = rca("window 10-15 on 2024-01 covering P-101")
    assert "10-15" not in out and "2024-01" not in out and "P-101" in out
    out = rca("per CR-2026-00123 and WO-45101, replace P-101")
    assert not any(t.startswith(("CR-", "WO-")) for t in out) and "P-101" in out
    assert "A-1" not in rca("item A-1 in the list")
    out = rca("AFW-P-101 isolated")
    assert "AFW-P-101" in out and "P-101" not in out


def test_rca_custom_patterns():
    assert rca("BKR9 and P-101", patterns=[r"\b(BKR\d+)\b"]) == ["BKR9"]


# -------------------------------------------------------------- equivalence with the original code
def _corpus(n=3000, seed=7):
    """Generated texts mixing identifiers of many shapes with their look-alikes."""
    rnd = random.Random(seed)
    L = lambda k: "".join(rnd.choice("ABCDEFGHKLMPRSTUVWX") for _ in range(k))
    D = lambda k: "".join(rnd.choice("0123456789") for _ in range(k))
    makers = [
        lambda: f"{L(rnd.randint(1, 3))}-{D(rnd.randint(1, 5))}{L(rnd.randint(0, 2))}",   # P-101, CV-12345A
        lambda: f"{L(rnd.randint(2, 4))}-{L(rnd.randint(1, 3))}-{D(rnd.randint(1, 4))}",  # AFW-P-101
        lambda: f"{L(rnd.randint(1, 4))}T-{D(rnd.randint(1, 4))}",                       # PT-1102
        lambda: f"{rnd.choice(['', 'M', 'A', 'F', 'P'])}CV-{D(rnd.randint(1, 4))}{L(rnd.randint(0, 1))}",
        lambda: f"{rnd.choice(['M', 'A'])}OV-{D(3)}{L(rnd.randint(0, 1))}",
        lambda: f"{D(1)}{L(rnd.randint(1, 2))}-{D(rnd.randint(1, 3))}{L(rnd.randint(0, 1))}",  # 2R-34
        lambda: f"{D(2)}{L(1)}-{L(2)}",                                                  # 12B-AB
        lambda: f"U-{D(rnd.randint(1, 3))}",                                             # not a tag (prefix U)
        lambda: f"{L(1)}-{D(rnd.randint(1, 2))}",                                        # A-1
        lambda: f"{rnd.choice(['WO', 'WR', 'AR', 'MN'])}{rnd.choice(['', '-'])}{D(rnd.randint(5, 9))}",
        lambda: f"{rnd.choice(['CR', 'SOP', 'PM'])}-{D(4)}-{D(5)}",
        lambda: f"{D(2)}/{D(2)}/{D(4)}", lambda: f"{D(4)}-{D(2)}-{D(2)}", lambda: f"{D(2)}-{D(2)}",
        lambda: f"{D(2)}:{D(2)}", lambda: f"{D(1)}-{D(5)}-{L(1).lower()}{D(1)}",          # 1-12345-p1
        lambda: f"{L(1)}_{D(3)}", lambda: f"{L(2)}-{D(3)}".lower(),
        lambda: rnd.choice(["pump", "valve", "tripped", "leak", "per", "on", "and", "OPENED", "SEE"]),
    ]
    wrap = [lambda s: s, lambda s: f"({s})", lambda s: f"{s}.", lambda s: f"{s},", lambda s: f"{s}-", lambda s: f'"{s}"']
    return [" ".join(rnd.choice(wrap)(rnd.choice(makers)()) for _ in range(rnd.randint(1, 12))) for _ in range(n)]


def test_rca_preset_equals_the_rca_extractor():
    from dackar.RCA.ner.equipment_ID_extractor import extract_equipment_ids
    cfg = preset("rca_default")
    for t in _corpus():
        assert [x.text for x in find_ids(t, cfg)] == extract_equipment_ids(t), t
    for t in _corpus(500, seed=8):
        assert [x.text for x in find_ids(t, preset("rca_default", unique=False, max_ids=4))] == \
            extract_equipment_ids(t, unique=False, max_ids=4), t


def _platform_profile_cfg():
    prof = yaml.safe_load(open(REPO / "src/dackar/knowledge_platform/profiles/default.yaml"))
    return prof, prof["equipment_ids"]


def test_platform_preset_matches_the_default_profile():
    """The preset copies the default profile's settings; they must not drift apart."""
    prof, eq = _platform_profile_cfg()
    p = PRESETS["platform_default"]
    assert p["mask"] == [prof["patterns"]["date"]["pattern"], prof["patterns"]["time"]["pattern"]]
    doc, equip = p["types"]
    assert doc["shapes"] == [eq["xref_token"]]
    assert equip["shapes"] == eq["shapes"] and equip["not_prefixes"] == eq["not_tag_prefixes"]




# The knowledge platform's finder before it moved onto this module (pipeline/methods/core.py,
# removed when A5 switched over), kept here as the frozen reference for the platform preset.
def _legacy_platform_find_ids(text: str, mask_re, shapes, not_prefix, xref, skip_word) -> set:
    """
    Equipment IDs in one text, found by their written shape.

    The text is uppercased and dates and times are blanked. When ``skip_word`` is set, that word
    and the token after it are blanked too. Each remaining token (trailing ".", "-" and "_"
    removed) that is not a cross-reference (``xref``) is tested against the shapes in order; the
    first shape that matches the whole token decides, and the token is kept unless that shape's
    first group is one of ``not_prefix``.

    Args:
        text: str, the entry text
        mask_re: re.Pattern, the date and time patterns to blank
        shapes: list, compiled ID shapes (re.Pattern)
        not_prefix: set, first-group values that mark a token as not an ID
        xref: re.Pattern, the shape of a cross-reference token (work order and similar numbers)
        skip_word: str, a word whose following token is never an ID, or None

    Returns:
        ids: set, the IDs found, uppercased
    """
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


def test_platform_preset_equals_the_platform_finder():
    _find_ids = _legacy_platform_find_ids
    prof, eq = _platform_profile_cfg()
    mask = re.compile(prof["patterns"]["date"]["pattern"] + "|" + prof["patterns"]["time"]["pattern"])
    shapes = [re.compile(s) for s in eq["shapes"]]
    xref = re.compile(eq["xref_token"])
    cfg = preset("platform_default")
    for skip in (None, "SEE"):
        c = preset("platform_default", skip_after=[skip]) if skip else cfg
        for t in _corpus():
            old = _find_ids(t, mask, shapes, set(eq["not_tag_prefixes"]), xref, skip)
            assert {x.text for x in find_ids(t, c, labels=["equipment_id"])} == old, t


# ----------------------------------------------------------------------------- types and cue words
def _two_types(**kw):
    return IdentifierConfig.from_dict({"types": [
        {"label": "work_order", "shapes": [r"\d{6,9}"], "cue_words": ["WO", "W/O"]},
        {"label": "equipment_id", "shapes": [r"([A-Z]{1,3})-\d{2,5}[A-Z]?", r"\d{6,9}"], "not_prefixes": ["U"]}], **kw})


def test_an_earlier_type_claims_a_token_and_labels_filter_after():
    cfg = preset("platform_default")
    ids = find_ids("WO-123456 for P-101, see U-12", cfg)
    assert [(x.label, x.text) for x in ids] == [("document_ref", "WO-123456"), ("equipment_id", "P-101")]
    assert [x.text for x in find_ids("WO-123456 for P-101", cfg, labels=["equipment_id"])] == ["P-101"]


def test_cue_words_decide_the_type():
    cfg = _two_types()
    ids = find_ids("pump P-101 tripped, WO 4471230 written; W/O# 4471231; part 4471232", cfg)
    assert [(x.label, x.text) for x in ids] == [("equipment_id", "P-101"), ("work_order", "4471230"),
                                                ("work_order", "4471231"), ("equipment_id", "4471232")]
    # without a cue, a cue-only type never applies; the token falls to the next type
    assert [x.label for x in find_ids("4471232", cfg)] == ["equipment_id"]


def test_offsets_point_at_the_text_as_written():
    text = "Checked p-101 then (MOV-204A). WO 4471230."
    for cfg in (preset("platform_default"), _two_types()):
        for x in find_ids(text, cfg):
            assert text[x.start:x.end] == x.raw and x.raw.upper() == x.text
    for x in find_ids("valve (MOV-204A) and AFW-P-101", preset("rca_default")):
        assert "valve (MOV-204A) and AFW-P-101"[x.start:x.end].upper() == x.text


def test_search_mode_with_types():
    cfg = IdentifierConfig.from_dict({"mode": "search", "uppercase": False, "types": [
        {"label": "condition_report", "shapes": [r"\bCR[- ]?(\d{4}-\d{5})\b"]},
        {"label": "equipment_id", "shapes": [r"\b([A-Z]{1,4}-\d{2,5}[A-Z]?)\b"]}]})
    ids = find_ids("Per CR 2026-00123, replace P-101 and FCV-204A.", cfg)
    assert [(x.label, x.text) for x in ids] == [("condition_report", "2026-00123"),
                                                ("equipment_id", "P-101"), ("equipment_id", "FCV-204A")]


def test_bad_configuration_is_refused():
    with pytest.raises(ValueError, match="mode"):
        IdentifierConfig(types=[IdentifierType("x", ["A"])], mode="fuzzy")
    with pytest.raises(KeyError, match="no identifier preset"):
        preset("nope")


def test_from_dict_round_trip_from_yaml():
    cfg = IdentifierConfig.from_dict(yaml.safe_load("""
mode: token
types:
  - {label: equipment_id, shapes: ['([A-Z]{1,3})-\\d{1,5}'], not_prefixes: [U]}
"""))
    assert cfg.labels() == ["equipment_id"] and [x.text for x in find_ids("P-1 U-2", cfg)] == ["P-1"]


# ------------------------------------------------------------- regressions from the branch review
def test_search_mode_resolves_types_like_token_mode():
    cfg = IdentifierConfig.from_dict({"mode": "search", "types": [
        {"label": "work_order", "shapes": [r"(WO-\d+)"]}, {"label": "equipment_id", "shapes": [r"([A-Z]{1,3}-\d+)"]}]})
    assert [(x.label, x.text) for x in find_ids("WO-12345 and P-101", cfg)] == [("work_order", "WO-12345"), ("equipment_id", "P-101")]
    assert [x.text for x in find_ids("WO-12345", cfg, labels=["equipment_id"])] == []


def test_a_copied_or_pickled_configuration_keeps_its_cue_words():
    import copy
    import pickle
    cfg = IdentifierConfig.from_dict({"types": [{"label": "work_order", "shapes": [r"\d{7}"], "cue_words": ["WO"]}]})
    for c in (cfg, copy.deepcopy(cfg), pickle.loads(pickle.dumps(cfg))):
        assert find_ids("reading 4471230 gpm", c) == [] and [x.text for x in find_ids("WO 4471230", c)] == ["4471230"]


def test_list_settings_may_be_written_in_any_case():
    cfg = IdentifierConfig.from_dict({"reject_prefixes": ["cr"], "skip_after": ["tag"], "types": [
        {"label": "work_order", "shapes": [r"\d{7}"], "cue_words": ["wo"]},
        {"label": "equipment_id", "shapes": [r"([A-Z]{1,3})-\d+"], "not_prefixes": ["u"]}]})
    assert [x.text for x in find_ids("CR-123 tag P-1 U-2 P-3 wo 4471230", cfg)] == ["P-3", "4471230"]


def test_long_cue_phrases_are_found():
    cfg = IdentifierConfig.from_dict({"types": [{"label": "condition_report", "shapes": [r"\d{7}"], "cue_words": ["CONDITION REPORT"]}]})
    assert [x.text for x in find_ids("CONDITION REPORT NUMBER: 1234567", cfg)] == ["1234567"]


def test_max_ids_counts_only_the_types_asked_for():
    cfg = IdentifierConfig.from_dict({"max_ids": 3, "types": [
        {"label": "document_ref", "shapes": [r"WO-\d+"]}, {"label": "equipment_id", "shapes": [r"([A-Z])-\d+"]}]})
    assert [x.text for x in find_ids("WO-1 WO-2 WO-3 P-101 P-102", cfg, labels=["equipment_id"])] == ["P-101", "P-102"]


def test_mask_patterns_with_a_global_flag_still_join():
    cfg = IdentifierConfig.from_dict({"mask": [r"(?i)\b\d{1,2}-[a-z]{3}-\d{4}\b", r"\b\d{1,2}:\d{2}\b"],
                                      "types": [{"label": "equipment_id", "shapes": [r"([A-Z]{1,3})-\d+"]}]})
    assert [x.text for x in find_ids("on 12-mar-2024 at 10:30 P-101 tripped", cfg)] == ["P-101"]


def test_offsets_hold_when_uppercasing_would_change_the_length():
    text = "Pumpe P-101 außer Betrieb; WO-123456"
    ids = find_ids(text, preset("platform_default"))
    assert [(x.label, x.text) for x in ids] == [("equipment_id", "P-101"), ("document_ref", "WO-123456")]
    assert all(text[x.start:x.end] == x.raw for x in ids)


def test_missing_texts_give_no_identifiers():
    assert find_ids(float("nan"), preset("platform_default")) == [] and find_ids(None, preset("rca_default")) == []
