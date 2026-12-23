"""Tests for the DISCOVERY emergence category and the
defer-within-the-outage option.

DISCOVERY: Stage A names the unexpected-find category ``discovery``, the paper's
DISCOVERY.  The former name ``truly_unplanned`` and the paper's upper-case
labels are accepted as input and normalized.

Defer within the outage: Stage F offers ``defer_within_outage`` next to ``defer_to_post_outage``
(paper section 4.5): the work is still done in this outage, later, in the float
left on its path.  It is checked for downstream resource conflicts and for
hold-point conflicts, and Stage G maps it to DEFER with its own wording.
"""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from dackar.outage.stages.stage_a_intake import (
    EMERGENCE_TYPES,
    ActivityIntakeProcessor,
    normalize_emergence_type,
)
from dackar.outage.stages.stage_f_options import (
    InsertionOptionConfig,
    InsertionOptionGenerator,
    _make_option,
)
from dackar.outage.stages.stage_g_recommendation import RecommendationSynthesizer

_SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"


def _schema(name):
    return json.loads((_SCHEMAS / name).read_text(encoding="utf-8"))


START = "2025-04-08T00:00:00+00:00"


def _schedule(remaining_float=40.0, cp_drag=0.0, criticality="non_critical",
              conflicts=None, displaced=None, cp_unavailable=False,
              finish="2025-04-08T06:00:00+00:00"):
    return {
        "cp_impact": {
            "baseline_cp_hours": 200.0,
            "cp_drag_hours": cp_drag,
            "cp_impact_unavailable": cp_unavailable,
        },
        "float_analysis": {
            "criticality_label": criticality,
            "float_consumed_hours": 6.0,
            "available_float_before": (None if remaining_float is None
                                       else remaining_float + 6.0),
            "remaining_float_after": remaining_float,
            "is_critical_path_impact": criticality == "critical",
        },
        "insertion_point": {
            "after_task_id": "T10", "before_task_id": "T11",
            "proposed_start": START, "proposed_finish": finish,
        },
        "resource_conflicts": conflicts or [],
        "displaced_tasks": displaced or [],
    }


def _conflict(window_end="2025-04-08T06:00:00+00:00"):
    return {
        "resource_id": "MECHANIC", "resource_type": "crew",
        "conflict_type": "over_allocated", "skill_type": "MECHANIC",
        "required": 4, "available": 2, "shortfall": 2,
        "window_start": START, "window_end": window_end,
    }


def _intake(drivers=None, lco="not_applicable", regulatory=False,
            safety="unknown"):
    return {
        "has_regulatory_constraint": regulatory,
        "regulatory_drivers": drivers or [],
        "lco_clock_status": lco,
        "safety_classification": safety,
        "unknown_abbreviation_rate": 0.0,
    }


def _analogs(p50=6.0, p80=9.0, tier="data_supported", count=6):
    return {
        "duration_distribution": {"p50_hours": p50, "p80_hours": p80,
                                  "confidence_tier": tier, "sample_size": count},
        "retrieval_summary": {"analog_count": count, "outages_represented": 3,
                              "fallback_used": False},
        "analogs": [],
    }


def _generate(schedule, intake=None, analogs=None, posture="not_assessed",
              config=None):
    gen = InsertionOptionGenerator(config=config)
    return gen.generate(
        {"activity_id": "EA-1", "outage_id": "RF-22"},
        intake or _intake(),
        {"summary": {"causal_posture": posture}, "chain_links": []},
        schedule,
        analogs or _analogs(),
        {"run_id": "R1", "started_at": START},
    )


def _within(result):
    found = [o for o in result["options"]
             if o["option_type"] == "defer_within_outage"]
    assert len(found) == 1
    return found[0]


# ===========================================================================
# DISCOVERY
# ===========================================================================

class TestNormalizeEmergenceType:

    @pytest.mark.parametrize("value, expected", [
        ("discovery", "discovery"),
        ("DISCOVERY", "discovery"),
        ("truly_unplanned", "discovery"),
        ("TRULY_UNPLANNED", "discovery"),
        ("SCOPE EXPANSION", "scope_expansion"),
        ("regulatory-driven", "regulatory_driven"),
        ("Schedule Optimization", "schedule_optimization"),
        ("REGULATORY", "regulatory_driven"),
        ("OPTIMIZATION", "schedule_optimization"),
        ("unknown", "unknown"),
        ("  scope_expansion ", "scope_expansion"),
    ])
    def test_recognized(self, value, expected):
        assert normalize_emergence_type(value) == expected

    @pytest.mark.parametrize("value", [None, "", "   ", "degradation_escalation", 3])
    def test_unrecognized_is_none(self, value):
        assert normalize_emergence_type(value) is None

    def test_types_match_the_intake_schema(self):
        # The schemas also accept the deprecated former name, so stored
        # artifacts still validate; Stage A never writes it.
        enum = _schema("activity_intake_result.json")["properties"]["emergence_type"]["enum"]
        assert set(enum) == set(EMERGENCE_TYPES) | {"truly_unplanned"}
        assert "truly_unplanned" not in EMERGENCE_TYPES

    def test_analog_schema_accepts_the_deprecated_name(self):
        prop = (_schema("historical_analogs.json")["properties"]["analogs"]["items"]
                ["properties"]["emergence_type"])
        assert {"discovery", "truly_unplanned", None} <= set(prop["enum"])

    @pytest.mark.parametrize("given", ["REGULATORY", "truly_unplanned", None])
    def test_input_record_with_emergence_type_is_schema_valid(self, given):
        record = {"activity_id": "EA-9", "outage_id": "RF-22", "plant_id": "MB",
                  "raw_description": "Pump seal leak found during walkdown",
                  "detection_timestamp": START, "source_system": "manual",
                  "emergence_type": given}
        jsonschema.validate(record, _schema("emergent_activity.json"))


class TestStageAEmitsDiscovery:

    def _classify(self, activity, text):
        return ActivityIntakeProcessor()._classify_emergence_type(activity, [], text)

    def test_degradation_language_is_discovery(self):
        et, conf, _ = self._classify({}, "unexpected vibration detected on pump bearing")
        assert et == "discovery"
        assert conf >= 0.75

    def test_default_is_discovery(self):
        et, conf, why = self._classify({}, "perform work on component")
        assert et == "discovery"
        assert conf < 0.60
        assert "discovery" in why

    @pytest.mark.parametrize("given, expected", [
        ("truly_unplanned", "discovery"),
        ("DISCOVERY", "discovery"),
        ("REGULATORY", "regulatory_driven"),
        ("OPTIMIZATION", "schedule_optimization"),
    ])
    def test_old_and_paper_names_are_normalized(self, given, expected):
        et, conf, why = self._classify({"emergence_type": given}, "perform work")
        assert et == expected
        assert conf == 1.0
        assert repr(given) in why

    def test_canonical_explicit_value_needs_no_note(self):
        et, _, why = self._classify({"emergence_type": "scope_expansion"}, "perform work")
        assert et == "scope_expansion"
        assert why == "explicitly provided in intake record"

    def test_unrecognized_explicit_value_falls_back_to_rules(self, caplog):
        with caplog.at_level("WARNING"):
            et, _, _ = self._classify({"emergence_type": "bogus"},
                                      "pump seal leaking")
        assert et == "discovery"
        assert "unrecognized emergence_type" in caplog.text

    def test_explicit_unknown_still_classifies(self):
        et, _, _ = self._classify({"emergence_type": "unknown"},
                                  "reschedule to pull forward the window")
        assert et == "schedule_optimization"

    def test_full_intake_result_is_schema_valid(self):
        result = ActivityIntakeProcessor().process(
            {"activity_id": "EA-9", "outage_id": "RF-22",
             "description_raw": "Pump seal leak found during walkdown",
             "detection_timestamp": START, "emergence_type": "truly_unplanned"},
            {"run_id": "R9", "started_at": START},
        )
        assert result["emergence_type"] == "discovery"
        jsonschema.validate(result, _schema("activity_intake_result.json"))


# ===========================================================================
# Defer within the outage
# ===========================================================================

class TestDeferWithinOutageFeasibility:

    def test_generated_alongside_post_outage_deferral(self):
        types = [o["option_type"] for o in _generate(_schedule())["options"]]
        assert "defer_within_outage" in types
        assert "defer_to_post_outage" in types

    def test_feasible_with_float_and_no_cp_impact(self):
        opt = _within(_generate(_schedule(remaining_float=40.0)))
        assert opt["feasible"] and opt["regulatory_cleared"]
        assert opt["cp_impact_hours"] == 0.0
        assert opt["criticality_label"] == "non_critical"
        assert "40.0 h of float" in opt["rationale"]
        assert any("before restart" in a for a in opt["assumptions"])

    def test_small_float_reads_near_critical(self):
        opt = _within(_generate(_schedule(remaining_float=5.0)))
        assert opt["feasible"]
        assert opt["criticality_label"] == "near_critical"

    @pytest.mark.parametrize("remaining", [0.0, -3.0])
    def test_no_float_is_infeasible(self, remaining):
        opt = _within(_generate(_schedule(remaining_float=remaining, cp_drag=3.0,
                                          criticality="critical")))
        assert not opt["feasible"]
        assert "No float is left" in opt["infeasibility_reason"]

    def test_unknown_float_is_infeasible(self):
        opt = _within(_generate(_schedule(remaining_float=None)))
        assert not opt["feasible"]
        assert "unknown" in opt["infeasibility_reason"]

    def test_cp_impact_unavailable_is_infeasible(self):
        opt = _within(_generate(_schedule(remaining_float=40.0, cp_unavailable=True)))
        assert not opt["feasible"]

    @pytest.mark.parametrize("lco", ["normal", "urgent", "unknown"])
    def test_running_lco_clock_is_infeasible(self, lco):
        opt = _within(_generate(_schedule(), intake=_intake(lco=lco, regulatory=True)))
        assert not opt["feasible"]
        assert "LCO" in opt["infeasibility_reason"]

    def test_stage_e_critical_despite_float_is_infeasible(self):
        """The resource-constrained engine can raise criticality with float left."""
        opt = _within(_generate(_schedule(remaining_float=30.0, cp_drag=5.0,
                                          criticality="critical")))
        assert not opt["feasible"]
        assert "extends the outage even with float" in opt["infeasibility_reason"]
        assert opt["cp_impact_hours"] == 5.0
        assert opt["criticality_label"] == "critical"

    def test_never_less_impact_than_stage_e(self):
        """A near-critical label and a drag from Stage E carry over."""
        opt = _within(_generate(_schedule(remaining_float=30.0, cp_drag=2.0,
                                          criticality="near_critical")))
        assert opt["feasible"]
        assert opt["cp_impact_hours"] == 2.0
        assert opt["criticality_label"] == "near_critical"
        assert "2.0 h critical-path impact, as for inserting now" in opt["rationale"]

    def test_safety_related_work_can_still_wait_within_the_outage(self):
        result = _generate(_schedule(), intake=_intake(safety="safety_related"))
        post = next(o for o in result["options"]
                    if o["option_type"] == "defer_to_post_outage")
        assert not post["feasible"]
        assert _within(result)["feasible"]


class TestDeferWithinOutageResourceConflicts:

    def test_conflict_cleared_when_float_covers_the_window(self):
        opt = _within(_generate(_schedule(remaining_float=40.0,
                                          conflicts=[_conflict()])))
        assert opt["feasible"]
        assert opt["resource_conflicts"] == []
        assert "at least 6.0 h later" in opt["rationale"]
        assert any("start moved by 6.0 h" in a for a in opt["assumptions"])

    def test_conflict_kept_when_float_is_too_short(self):
        opt = _within(_generate(_schedule(remaining_float=4.0,
                                          conflicts=[_conflict()])))
        assert opt["feasible"]
        assert len(opt["resource_conflicts"]) == 1
        assert "not enough" in opt["rationale"]

    def test_latest_conflict_window_sets_the_shift(self):
        conflicts = [_conflict("2025-04-08T03:00:00+00:00"),
                     _conflict("2025-04-08T10:00:00+00:00")]
        opt = _within(_generate(_schedule(remaining_float=40.0, conflicts=conflicts)))
        assert "at least 10.0 h later" in opt["rationale"]

    @pytest.mark.parametrize("ends", [[None], ["not a date"],
                                      ["2025-04-08T03:00:00+00:00", None]])
    def test_conflict_kept_when_a_window_end_cannot_be_read(self, ends):
        # An unreadable end could last past any later start, so the
        # conflicts are not cleared on a guess.
        opt = _within(_generate(_schedule(remaining_float=40.0,
                                          conflicts=[_conflict(e) for e in ends])))
        assert opt["feasible"]
        assert len(opt["resource_conflicts"]) == len(ends)
        assert "cannot be read" in opt["rationale"]
        assert "at least" not in opt["rationale"]

    def test_remaining_float_after_the_shift_sets_criticality(self):
        opt = _within(_generate(_schedule(remaining_float=12.0,
                                          conflicts=[_conflict("2025-04-08T10:00:00+00:00")])))
        assert opt["resource_conflicts"] == []
        assert opt["criticality_label"] == "near_critical"   # 2 h left

    def test_beats_insert_now_when_it_clears_a_conflict(self):
        """Insert now carries the conflict; deferring within float clears it."""
        result = _generate(_schedule(remaining_float=40.0, conflicts=[_conflict()]))
        scores = {o["option_type"]: o["risk_score"] for o in result["options"]}
        assert scores["defer_within_outage"] < scores["insert_now"]

    def test_ties_with_insert_now_go_to_insert_now(self):
        """With nothing to gain, doing the work now ranks first."""
        result = _generate(_schedule(remaining_float=40.0))
        types = [o["option_type"] for o in result["options"]]
        scores = {o["option_type"]: o["risk_score"] for o in result["options"]}
        assert scores["defer_within_outage"] == scores["insert_now"]
        assert types.index("insert_now") < types.index("defer_within_outage")

    @pytest.mark.parametrize("posture", [
        "supported", "partial", "weak", "insufficient_data", "not_assessed"])
    def test_urgency_treats_it_like_inserting_now(self, posture):
        # The work is still done in this outage, so a low-urgency
        # posture must not reward waiting (it is scored as an action).  With
        # no conflict to clear it scores the same as insert_now, and the tie
        # goes to insert_now.
        result = _generate(_schedule(remaining_float=40.0), posture=posture)
        scores = {o["option_type"]: o["risk_score"] for o in result["options"]}
        assert scores["defer_within_outage"] == pytest.approx(scores["insert_now"])
        rid = result["recommended_option_id"]
        assert next(o for o in result["options"] if o["option_id"] == rid)[
            "option_type"] != "defer_within_outage"


class TestDeferWithinOutageHoldPoints:

    def test_hold_point_driver_blocks(self):
        drivers = [{"driver_type": "hold_point", "defer_prohibited": True}]
        opt = _within(_generate(_schedule(), intake=_intake(drivers=drivers)))
        assert opt["regulatory_cleared"] is False
        assert "hold point" in opt["regulatory_block_reason"]

    @pytest.mark.parametrize("driver_type", [
        "ts_surveillance", "nrc_commitment", "license_basis_inspection",
    ])
    def test_complete_this_outage_constraints_do_not_block(self, driver_type):
        """These block post-outage deferral, not a later window in this outage."""
        drivers = [{"driver_type": driver_type, "defer_prohibited": True}]
        result = _generate(_schedule(), intake=_intake(drivers=drivers))
        post = next(o for o in result["options"]
                    if o["option_type"] == "defer_to_post_outage")
        assert post["regulatory_cleared"] is False
        assert _within(result)["regulatory_cleared"] is True

    def test_displaced_regulatory_task_blocks(self):
        displaced = [
            {"task_id": "T11", "delay_hours": 2.0, "has_regulatory_constraint": True},
            {"task_id": "T12", "delay_hours": 2.0, "has_regulatory_constraint": False},
        ]
        opt = _within(_generate(_schedule(displaced=displaced)))
        assert opt["regulatory_cleared"] is False
        assert "Hold-point conflict" in opt["regulatory_block_reason"]
        assert "T11" in opt["regulatory_block_reason"]
        assert "T12" not in opt["regulatory_block_reason"]

    def test_unconstrained_displaced_tasks_do_not_block(self):
        displaced = [{"task_id": "T12", "delay_hours": 2.0,
                      "has_regulatory_constraint": False}]
        assert _within(_generate(_schedule(displaced=displaced)))["regulatory_cleared"]

    def test_no_schedule_passed_means_no_displaced_check(self):
        gen = InsertionOptionGenerator()
        opt = _make_option(
            activity_id="EA-1", option_type="defer_within_outage", rationale="x",
            feasible=True, infeasibility_reason=None, cp_impact_hours=0.0,
            criticality_label="non_critical", confidence=0.8, resource_conflicts=[])
        assert gen._check_regulatory_clearance(opt, []) == (True, None)


class TestDeferWithinOutageCostAndSelection:

    def test_cost_is_the_in_outage_work(self):
        result = _generate(_schedule(), analogs=_analogs(p50=8.0, p80=12.0))
        by_type = {o["option_type"]: o for o in result["options"]}
        within = by_type["defer_within_outage"]["cost_estimate"]
        now = by_type["insert_now"]["cost_estimate"]
        assert within["labor_cost_usd"] == now["labor_cost_usd"] > 0
        assert within["deferred_labor_cost_usd"] == 0.0

    def test_not_recommended_under_fail_closed(self):
        """Fail-closed recommends only post-outage deferral or escalation."""
        drivers = [{"driver_type": "nrc_commitment", "defer_prohibited": False}]
        schedule = _schedule(remaining_float=40.0, conflicts=[_conflict()])
        result = _generate(schedule, intake=_intake(drivers=drivers, regulatory=True),
                           posture="weak")
        rec = next(o for o in result["options"]
                   if o["option_id"] == result["recommended_option_id"])
        assert rec["option_type"] in ("defer_to_post_outage", "escalate_to_management")

    def test_every_built_in_type_survives_default_truncation(self):
        result = _generate(_schedule(cp_drag=30.0, remaining_float=0.0,
                                     criticality="critical"))
        types = {o["option_type"] for o in result["options"]}
        assert InsertionOptionConfig().max_options == 7
        assert {"insert_now", "defer_to_post_outage", "defer_within_outage",
                "add_contingency_buffer", "scope_reduction",
                "escalate_to_management"} <= types

    def test_artifact_is_schema_valid(self):
        for schedule in (_schedule(), _schedule(remaining_float=0.0),
                         _schedule(conflicts=[_conflict()])):
            jsonschema.validate(_generate(schedule), _schema("insertion_options.json"))


class TestStageGMapsDeferWithinOutage:

    def _option(self):
        opt = _make_option(
            activity_id="EA-1", option_type="defer_within_outage", rationale="x",
            feasible=True, infeasibility_reason=None, cp_impact_hours=0.0,
            criticality_label="non_critical", confidence=0.85, resource_conflicts=[])
        opt["regulatory_cleared"] = True
        return opt

    def test_decision_is_defer(self):
        status = RecommendationSynthesizer()._determine_decision_status(
            self._option(), _intake(), _analogs(), {},
            schedule_impact_assessment=_schedule())
        assert status == "DEFER"

    def test_fail_closed_escalates(self):
        status = RecommendationSynthesizer()._determine_decision_status(
            self._option(), _intake(regulatory=True), _analogs(), {},
            schedule_impact_assessment=_schedule())
        assert status == "ESCALATE"

    def test_zero_analogs_monitors(self):
        status = RecommendationSynthesizer()._determine_decision_status(
            self._option(), _intake(), _analogs(count=0, tier="low_confidence"), {},
            schedule_impact_assessment=_schedule())
        assert status == "MONITOR"

    def test_conclusion_says_within_the_outage(self):
        summary = RecommendationSynthesizer()._build_executive_summary(
            "DEFER", self._option(), "data_supported", [], _analogs(), _schedule())
        text = summary["primary_conclusion"]
        assert text.startswith("Defer within the outage")
        assert "post-outage" not in text

    def test_post_outage_conclusion_unchanged(self):
        opt = self._option()
        opt["option_type"] = "defer_to_post_outage"
        summary = RecommendationSynthesizer()._build_executive_summary(
            "DEFER", opt, "data_supported", [], _analogs(), _schedule())
        assert summary["primary_conclusion"].startswith("Defer to post-outage")

    def test_recommendation_schema_accepts_the_type(self):
        enum = (_schema("outage_activity_recommendation.json")["properties"]
                ["primary_recommendation"]["properties"]["option_type"]["enum"])
        assert "defer_within_outage" in enum
