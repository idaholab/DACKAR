"""
Reference-only labels on Stage E and Stage F (follow-up to the zero-analog
rule, D.5).

With no similar past jobs, Stage D keeps an estimate (so the schedule impact
can still be sized) but marks it ``reference_only``.  Stage G already labels
it; these tests check that Stage E's assessment and every Stage F option say
so too, and that nothing changes when there are similar past jobs.
"""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from .test_schedule_engine import _assess, _validate
from .test_stages_f_g import _analogs, _intake_result, _run_generate, _schedule_impact

SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"


def _reference_analogs(basis="planned_duration"):
    ha = _analogs(p50=4.0, p80=5.2, confidence_tier="low_confidence",
                  analog_count=0, fallback_used=True)
    ha["analogs"] = []
    ha["duration_distribution"].update(
        distribution_type="point_prior", p90_hours=6.0,
        reference_only=True, estimate_basis=basis)
    return ha


def _generate(analogs, schedule=None):
    from .test_stages_f_g import _gen
    ea = {"activity_id": "EA-RO", "outage_id": "O1", "plant_id": "P1"}
    temporal = {"summary": {"causal_posture": "insufficient_data"}, "chain_links": []}
    return _gen().generate(ea, _intake_result(), temporal, schedule or _schedule_impact(),
                           analogs, {"run_id": "R-RO", "started_at": "2026-01-01T00:00:00Z"})


def _validate_options(result):
    schema = json.loads((SCHEMAS / "insertion_options.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schema)


# ── Stage E ─────────────────────────────────────────────────────────────────

class TestStageE:

    def test_reference_only_is_carried_and_noted(self):
        result = _assess(None, analogs=_reference_analogs())
        de = result["duration_estimate"]
        assert de["reference_only"] is True and de["estimate_basis"] == "planned_duration"
        note = [n for n in result["notes"] if n.startswith("Duration estimate is reference only")]
        assert note == ["Duration estimate is reference only (no similar past jobs; based on "
                        "the planned duration): the schedule impact in this assessment is "
                        "sized from it and is indicative."]
        _validate(result)

    def test_unknown_basis_gives_no_basis_text(self):
        result = _assess(None, analogs=_reference_analogs(basis="none"))
        assert any(n.startswith("Duration estimate is reference only (no similar past jobs):")
                   for n in result["notes"])
        _validate(result)

    def test_no_estimate_at_all_gives_no_reference_note(self):
        analogs = _reference_analogs(basis="none")
        analogs["duration_distribution"].update(
            p50_hours=None, p80_hours=None, p90_hours=None, distribution_type="unknown")
        result = _assess(None, analogs=analogs)
        assert result["cp_impact"].get("cp_impact_unavailable")
        assert result["duration_estimate"]["reference_only"] is True
        assert not any("reference only" in n for n in result["notes"])
        _validate(result)

    def test_with_analogs_nothing_is_added(self):
        result = _assess(None)
        assert result["duration_estimate"]["reference_only"] is False
        assert result["duration_estimate"]["estimate_basis"] is None
        assert not any("reference only" in n for n in result["notes"])
        _validate(result)


# ── Stage F ─────────────────────────────────────────────────────────────────

class TestStageF:

    def test_every_option_is_flagged_with_an_assumption(self):
        result = _generate(_reference_analogs())
        assert result["options"]
        for o in result["options"]:
            assert o["duration_reference_only"] is True
            assert sum("reference-only estimate" in a for a in o["assumptions"]) == 1
            assert "based on the planned duration" in o["assumptions"][-1]
        _validate_options(result)

    def test_fallback_policy_basis(self):
        result = _generate(_reference_analogs(basis="fallback_policy"))
        assert all("based on the fallback policy" in o["assumptions"][-1]
                   for o in result["options"])

    def test_stage_e_flag_alone_is_enough(self):
        """Stage F also reads Stage E's copy, e.g. when Stage D's flag is lost."""
        analogs = _reference_analogs()
        del analogs["duration_distribution"]["reference_only"]
        schedule = _schedule_impact()
        schedule["duration_estimate"] = {"reference_only": True,
                                         "estimate_basis": "planned_duration"}
        result = _generate(analogs, schedule)
        assert all(o.get("duration_reference_only") for o in result["options"])

    def test_no_estimate_at_all_gives_no_assumption(self):
        analogs = _reference_analogs(basis="none")
        analogs["duration_distribution"].update(p50_hours=None, p80_hours=None, p90_hours=None)
        result = _generate(analogs)
        assert not any(o.get("duration_reference_only") for o in result["options"])

    def test_last_resort_escalation_is_labelled(self):
        """The escalation built when ranking filters out every option."""
        from .test_stages_f_g import _gen
        from dackar.outage.stages.stage_f_options import InsertionOptionConfig
        gen = _gen(InsertionOptionConfig(include_infeasible_options=False))
        gen._rank_options = lambda candidates: []
        ea = {"activity_id": "EA-RO", "outage_id": "O1", "plant_id": "P1"}
        temporal = {"summary": {"causal_posture": "insufficient_data"}, "chain_links": []}
        result = gen.generate(ea, _intake_result(), temporal, _schedule_impact(),
                              _reference_analogs(), {"run_id": "R", "started_at": ""})
        [only] = result["options"]
        assert only["option_type"] == "escalate_to_management"
        assert only["duration_reference_only"] is True
        _validate_options(result)

    def test_with_analogs_nothing_is_added(self):
        result = _run_generate(_intake_result(), _schedule_impact())
        for o in result["options"]:
            assert "duration_reference_only" not in o
            assert not any("reference-only" in a for a in o.get("assumptions") or [])
        _validate_options(result)

    def test_scores_and_ranking_are_unchanged(self):
        """The label is information only: same scores and order with or without it."""
        flagged = _generate(_reference_analogs())
        plain_analogs = _reference_analogs()
        del plain_analogs["duration_distribution"]["reference_only"]
        plain = _generate(plain_analogs)
        key = lambda r: [(o["option_type"], o["risk_score"]) for o in r["options"]]
        assert key(flagged) == key(plain)
        assert any("reference-only" in a for a in flagged["options"][0]["assumptions"])
