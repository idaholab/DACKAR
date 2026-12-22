"""Identifier shape discovery (dackar.utils.nlp.identifier_discovery), on a synthetic plant.

The generated logs plant equipment tags that recur over two years next to equipment words, work
orders written two ways, condition reports, and look-alikes (dates, ranges, decimals, quantities)
plus one-off codes. No plant data.
"""
import math
import random
import re

import pandas as pd
import pytest

from dackar.utils.nlp.identifier_discovery import discover_shapes, equipment_words, to_config
from dackar.utils.nlp.identifiers import find_ids

WORDS = {"pump", "valve", "fan", "motor"}


def synthetic_plant(n=1500, seed=3):
    """(texts, dates, planted) for a two-year synthetic log."""
    rnd = random.Random(seed)
    tags = [f"{p}-{rnd.randint(100, 9999)}{rnd.choice(['', '', 'A', 'B'])}" for p in ("P", "CV", "FCV", "MOV") for _ in range(6)]
    noun = {"P": "pump", "CV": "valve", "FCV": "valve", "MOV": "motor"}
    texts, dates, planted = [], [], {"equipment_id": set(), "work_order": set(), "condition_report": set()}
    start = pd.Timestamp("2021-01-01")
    for i in range(n):
        d = start + pd.Timedelta(days=rnd.randint(0, 729))
        t = rnd.choice(tags)
        planted["equipment_id"].add(t)
        parts = [f"{noun[t.split('-')[0]]} {t} {rnd.choice(['tripped', 'leaking', 'noisy', 'stroked'])}"]
        r = rnd.random()
        if r < 0.3:
            wo = str(rnd.randint(4000000, 4999999))
            parts.append(f"WO {wo} written")
            planted["work_order"].add(wo)
        elif r < 0.45:
            wo = f"WO-{rnd.randint(40000, 49999)}"
            parts.append(f"see {wo}")
            planted["work_order"].add(wo)
        elif r < 0.55:
            cr = f"CR-{rnd.randint(2021, 2022)}-{rnd.randint(10000, 99999)}"
            parts.append(f"per {cr}")
            planted["condition_report"].add(cr)
        parts.append(rnd.choice([f"bus at {rnd.choice([125, 250])}VDC", f"flow {rnd.randint(10, 90)}GPM",
                                 f"limits {rnd.randint(1, 9)}-{rnd.randint(10, 20)}", f"reading {rnd.randint(1, 9)}.{rnd.randint(0, 9)}",
                                 f"on {d:%m/%d/%Y}", "", ""]))
        if rnd.random() < 0.05:
            parts.append(f"note XQ{rnd.randint(10, 99)}-{rnd.randint(1, 9)}Z")         # one-off codes
        texts.append(", ".join(p for p in parts if p))
        dates.append(d)
    return texts, dates, planted


@pytest.fixture(scope="module")
def plant():
    return synthetic_plant()


@pytest.fixture(scope="module")
def found(plant):
    texts, dates, _ = plant
    return discover_shapes(texts, dates, words=WORDS)


def _row(found, family):
    return found.families.set_index("family").loc[family]


def test_equipment_family_is_found_and_ranked_first(found, plant):
    top = found.families.iloc[0]
    assert top["family"] == "A-9" and top["suggested"] == "equipment_id"
    assert top["context"] > 0.5 and top["recurring"] > 0.5
    rx = re.compile(top["regex"])
    assert all(rx.fullmatch(t) for t in plant[2]["equipment_id"])          # its regex covers every planted tag


def test_document_numbers_are_typed_by_their_cues(found):
    assert _row(found, "9")["suggested"] == "work_order"                     # "WO 4471230"
    assert _row(found, "A-9-9")["suggested"] == "condition_report"           # CR-2022-12345
    p = found.prefixes.set_index(["family", "prefix"])
    assert p.loc[("A-9", "WO"), "suggested"] == "work_order"                 # WO-45101 shares the A-9 shape
    assert p.loc[("A-9", "P"), "suggested"] == "equipment_id"


def test_lookalikes_are_ruled_out(found):
    fams = found.families.set_index("family")
    assert fams.loc["9A", "suggested"] == "none"                             # 480VAC, 50GPM
    assert fams.loc["9-9", "suggested"] == "none"                            # ranges
    assert "9/9/9" not in fams.index                                         # dates are blanked first


def test_rare_one_off_codes_do_not_pass_as_equipment(found):
    rows = found.families[found.families["family"] == "A9-9A"]
    assert rows.empty or rows.iloc[0]["suggested"] != "equipment_id"


def test_the_proposed_configuration_finds_the_planted_identifiers(found, plant):
    cfg = to_config(found)
    assert cfg.labels()[-1] == "equipment_id" and "work_order" in cfg.labels()
    texts, _, planted = plant
    got = {"equipment_id": set(), "work_order": set(), "condition_report": set()}
    for t in texts:
        for x in find_ids(t, cfg):
            got.setdefault(x.label, set()).add(x.text)
    assert got["equipment_id"] == planted["equipment_id"]
    assert got["work_order"] == planted["work_order"]
    assert got["condition_report"] == {c.upper() for c in planted["condition_report"]}
    assert set(got) <= {"equipment_id", "work_order", "condition_report"}


def test_a_review_decides_what_is_accepted(found):
    cfg = to_config(found, accept={"A-9": "equipment_id"})
    assert cfg.labels() == ["work_order", "equipment_id"]                  # WO, a prefix within A-9
    ids = find_ids("pump P-101 tripped, see WO-45101; WO 4471230", cfg)
    assert [(x.label, x.text) for x in ids] == [("equipment_id", "P-101"), ("work_order", "WO-45101")]
    # the plain-number family was not accepted, so "WO 4471230" is not found
    p = found.prefixes.copy()
    p.loc[p["prefix"] == "WO", "suggested"] = "unclear"                     # a reviewer's edit of the table
    from dackar.utils.nlp.identifier_discovery import Discovery
    cfg = to_config(Discovery(found.families, p, found.cues, found.mask), accept={"A-9": "equipment_id"})
    assert cfg.labels() == ["equipment_id"]
    assert [x.text for x in find_ids("pump P-101 tripped, see WO-45101", cfg)] == ["P-101", "WO-45101"]


def test_without_dates_recurrence_is_unknown_and_context_still_counts(plant):
    texts, _, _ = plant
    d = discover_shapes(texts, words=WORDS)
    row = d.families.set_index("family").loc["A-9"]
    assert math.isnan(row["recurring"]) and row["suggested"] == "equipment_id"


def test_equipment_words_come_from_dackars_library():
    w = equipment_words()
    assert {"pump", "valve"} <= w and all(x == x.lower() for x in w)


def test_plain_numbers_are_typed_only_by_their_cue(found):
    fams = found.families.set_index("family")
    assert fams.loc["9", "suggested"] == "work_order"
    cfg = to_config(found)
    ids = find_ids("WO NO. 4471230 and WO# 4471231-01; reading 4471232; limits 10-15", cfg)
    assert [(x.label, x.text) for x in ids if x.label != "equipment_id"] == [("work_order", "4471230")]


def test_lowercase_cues_carry_into_the_configuration():
    texts = [f"wo {4400000 + i} written for pump P-{100 + i % 7}" for i in range(60)]
    d = discover_shapes(texts, words={"pump"}, cues={"work_order": ["wo"]})
    assert [(x.label, x.text) for x in find_ids("WO 4471230", to_config(d))] == [("work_order", "4471230")]


def test_dates_by_position_from_pandas_and_missing_texts(plant):
    texts, dates, _ = plant
    idx = range(1000, 1000 + len(texts))
    s_texts, s_dates = pd.Series(texts, index=idx), pd.Series(dates, index=idx)
    a = discover_shapes(s_texts, s_dates, words=WORDS).families.set_index("family")
    b = discover_shapes(texts, dates, words=WORDS).families.set_index("family")
    assert a["recurring"].equals(b["recurring"])
    per_text = [pd.DatetimeIndex([d, d + pd.Timedelta(days=40)]) for d in dates]        # several dates per text
    assert discover_shapes(texts, per_text, words=WORDS).families.set_index("family").loc["A-9", "recurring"] >= \
        b.loc["A-9", "recurring"]
    with_nan = discover_shapes(list(texts) + [float("nan"), None], list(dates) + [pd.NaT, None], words=WORDS)
    assert with_nan.families.set_index("family").loc["A-9", "occurrences"] == b.loc["A-9", "occurrences"]
