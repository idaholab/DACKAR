"""Stage F options read the P80 / P90 delay, not only the median.

A job can have no critical-path impact at the median and still delay the
outage in a fifth or a tenth of the samples (the LOGOS case study's AFW drain
valve leak: P50 at the 240 h baseline, P80 and P90 at 319 h).  Option texts
must not then say "no critical-path impact", and deferring within the outage
cannot be shown to avoid the extension.

Also: a displaced task counts as non-critical only when Stage E labels it so,
and the plan's START / END milestones are never offered as work to run in
parallel with.
"""
from __future__ import annotations

import pytest

from dackar.outage.stages.stage_f_options import (
    InsertionOptionGenerator,
    _impact_clause,
    _tail_delays,
)

START = "2025-04-08T00:00:00+00:00"
RC = "resource_constrained_monte_carlo"


def _schedule(p50=240.0, p80=240.0, p90=240.0, drag=0.0, label="non_critical",
              method=RC, remaining_float=208.0, displaced=None):
    return {
        "cp_impact": {
            "method": method,
            "baseline_cp_hours": 240.0,
            "estimated_new_cp_hours": p50,
            "p80_cp_hours": p80,
            "p90_cp_hours": p90,
            "cp_drag_hours": drag,
            "cp_impact_unavailable": False,
        },
        "float_analysis": {
            "criticality_label": label,
            "float_consumed_hours": 4.0,
            "available_float_before": remaining_float + 4.0,
            "remaining_float_after": remaining_float,
            "is_critical_path_impact": label == "critical",
        },
        "insertion_point": {"after_task_id": "T36", "before_task_id": "T38",
                            "proposed_start": START, "proposed_finish": START},
        "resource_conflicts": [],
        "displaced_tasks": displaced or [],
    }


def _options(schedule, discipline="mechanical"):
    result = InsertionOptionGenerator().generate(
        {"activity_id": "EA-1", "outage_id": "RF-22", "discipline": discipline},
        {"has_regulatory_constraint": False, "regulatory_drivers": [],
         "lco_clock_status": "not_applicable", "safety_classification": "unknown",
         "unknown_abbreviation_rate": 0.0},
        {"summary": {"causal_posture": "not_assessed"}, "chain_links": []},
        schedule,
        {"duration_distribution": {"p50_hours": 4.0, "p80_hours": 6.0,
                                   "confidence_tier": "data_supported", "sample_size": 6},
         "retrieval_summary": {"analog_count": 6, "outages_represented": 3,
                               "fallback_used": False},
         "analogs": []},
        {"run_id": "R1", "started_at": START},
    )
    return {o["option_type"]: o for o in result["options"]}


class TestTailDelays:

    def test_delays_over_the_baseline(self):
        assert _tail_delays(_schedule(p80=250.0, p90=319.0)["cp_impact"]) == (10.0, 79.0)

    def test_missing_values_are_none(self):
        cp = _schedule(p90=None)["cp_impact"]
        assert _tail_delays(cp) == (0.0, None)
        assert _tail_delays({"p80_cp_hours": 250.0}) == (None, None)

    @pytest.mark.parametrize("p80,p90,drag,expected", [
        (240.0, 240.0, 0.0, "no critical-path impact"),
        (240.0, 319.0, 0.0, "no critical-path impact at the median, but up to 79.0 h at P90"),
        (319.0, 319.0, 0.0,
         "no critical-path impact at the median, but up to 79.0 h at P80 and 79.0 h at P90"),
        (250.0, 250.0, 10.0, "10.0 h critical-path impact"),
        (250.0, 260.0, 10.0, "10.0 h critical-path impact at the median, but up to 20.0 h at P90"),
    ])
    def test_impact_clause(self, p80, p90, drag, expected):
        assert _impact_clause(_schedule(p80=p80, p90=p90, drag=drag)["cp_impact"], drag) == expected

    def test_an_unreached_p90_is_stated(self):
        clause = _impact_clause(_schedule(p90=None)["cp_impact"], 0.0)
        assert "P90 finish was not reached" in clause


class TestDeferWithinTheOutage:

    def test_no_tail_keeps_the_option(self):
        o = _options(_schedule())["defer_within_outage"]
        assert o["feasible"]
        assert "no critical-path impact" in o["rationale"]
        assert "float on the unconstrained network" in o["rationale"]

    def test_a_p80_delay_rules_it_out(self):
        # The AFW case: no delay at the median, 79 h at P80 and P90.
        o = _options(_schedule(p80=319.0, p90=319.0, label="near_critical"))["defer_within_outage"]
        assert not o["feasible"]
        assert "79.0 h at P80" in o["infeasibility_reason"]
        assert "no critical-path impact;" not in o["rationale"]

    def test_a_p90_only_delay_is_near_critical_and_stated(self):
        o = _options(_schedule(p90=300.0))["defer_within_outage"]
        assert o["feasible"]
        assert o["criticality_label"] == "near_critical"
        assert "up to 60.0 h at P90" in o["rationale"]

    def test_an_unreached_p90_is_near_critical(self):
        o = _options(_schedule(p90=None))["defer_within_outage"]
        assert o["feasible"] and o["criticality_label"] == "near_critical"
        assert "tail is unknown" in o["rationale"]

    def test_the_cpm_path_says_plain_float(self):
        o = _options(_schedule(method="cpm_monte_carlo"))["defer_within_outage"]
        assert "of float left on its path" in o["rationale"]
        assert "unconstrained network" not in o["rationale"]


class TestInsertNowAndParallel:

    def test_insert_now_states_the_tail(self):
        o = _options(_schedule(p80=319.0, p90=319.0, label="near_critical"))["insert_now"]
        assert "float on the unconstrained network consumed" in o["rationale"]
        assert "up to 79.0 h at P80" in o["rationale"]

    def test_insert_now_without_a_tail_is_unchanged(self):
        o = _options(_schedule(method="cpm_monte_carlo"))["insert_now"]
        assert o["rationale"].endswith("float consumed, no CP drag anticipated.")

    def test_parallel_states_the_tail(self):
        o = _options(_schedule(p90=319.0, label="near_critical"))["parallel_execution"]
        assert "float on the unconstrained network absorbs" in o["rationale"]
        assert "up to 79.0 h at P90" in o["rationale"]

    def test_end_is_not_a_task_to_run_in_parallel_with(self):
        # The RCP-1 seal leak: critical, and the only displaced task is END.
        opts = _options(_schedule(p50=290.0, p80=291.5, p90=291.5, drag=50.0, label="critical",
                                  remaining_float=0.0,
                                  displaced=[{"task_id": "END", "delay_hours": 50.0}]))
        assert "parallel_execution" not in opts

    @pytest.mark.parametrize("milestone", ["END", "START", "end"])
    def test_plan_milestones_are_never_parallel_work_even_when_labelled(self, milestone):
        opts = _options(_schedule(drag=50.0, label="critical", remaining_float=0.0,
                                  displaced=[{"task_id": milestone, "criticality_label": "non_critical",
                                              "discipline": "electrical"}]))
        assert "parallel_execution" not in opts

    def test_an_unlabelled_task_is_not_taken_as_non_critical(self):
        opts = _options(_schedule(drag=50.0, label="critical", remaining_float=0.0,
                                  displaced=[{"task_id": "T38", "delay_hours": 50.0}]))
        assert "parallel_execution" not in opts

    def test_a_labelled_non_critical_task_still_qualifies(self):
        opts = _options(_schedule(drag=50.0, label="critical", remaining_float=0.0,
                                  displaced=[{"task_id": "T38", "task_name": "Valve stroke",
                                              "criticality_label": "non_critical",
                                              "discipline": "electrical"}]))
        assert "Valve stroke" in opts["parallel_execution"]["rationale"]
