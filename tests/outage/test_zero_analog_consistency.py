"""
Zero-analog rule: consistency between the evidence, the decision and the wording.

- The decision and the presentation use one test: no analog retained, or
  Stage D's estimate is reference-only (analogs found, none with a recorded
  duration).  Before, the decision read the analog count and the
  presentation read the flag, so they could contradict.
- A running LCO clock (even 'normal') escalates a zero-analog case: Stage F
  rules out both deferrals, so "no action is recommended" would be wrong.
- The defer-within-the-outage conclusion is worded from the option's own
  critical-path impact.
- An explicit escalation decides before the zero-analog rule, so its reason
  is the escalation, not the rule.
"""
from __future__ import annotations

import pytest

from dackar.outage import policy

from .test_stages_f_g import _analogs, _intake_result, _option, _schedule_impact, _synth


def _found_without_durations():
    """Stage D retained 3 analogs, none with a recorded duration."""
    ha = _analogs(p50=4.0, p80=5.2, confidence_tier="low_confidence", analog_count=3)
    ha["duration_distribution"].update(
        distribution_type="point_prior", reference_only=True, estimate_basis="planned_duration")
    return ha


def _zero_analogs_without_flag():
    """An older or precomputed artifact: no analogs, no reference_only flag."""
    return _analogs(p50=4.0, p80=5.2, confidence_tier="low_confidence", analog_count=0)


def _decide(ha, option_type="insert_now", criticality_label="non_critical", **intake):
    return _synth()._determine_decision_status(
        _option(option_type), _intake_result(**intake), ha, {},
        schedule_impact_assessment=_schedule_impact(criticality_label=criticality_label))


class TestOnePredicate:

    @pytest.mark.parametrize("option_type", ["insert_now", "defer_to_post_outage"])
    def test_analogs_without_durations_never_proceed_or_defer(self, option_type):
        assert _decide(_found_without_durations(), option_type) == "MONITOR"
        assert _decide(_found_without_durations(), option_type,
                       criticality_label="critical") == "ESCALATE"

    def test_analogs_without_durations_are_named_as_such(self):
        ha = _found_without_durations()
        summary = _synth()._build_executive_summary(
            "MONITOR", _option("insert_now"), "low_confidence", [], ha,
            _schedule_impact(), intake_result=_intake_result())
        assert "no similar past jobs with a recorded duration" in summary["primary_conclusion"]
        assert summary["duration_p50_hours"] is None and summary["duration_reference_only"]
        block = _synth()._build_primary_recommendation(
            _option("insert_now"), decision_status="MONITOR", zero_analogs=True,
            no_analogs_phrase="no similar past jobs with a recorded duration")
        assert block["decision_note"].startswith(
            "Not recommended: no similar past jobs with a recorded duration")

    def test_zero_analogs_without_the_flag_still_withhold_the_estimate(self):
        ha = _zero_analogs_without_flag()
        synth = _synth()
        summary = synth._build_executive_summary(
            "MONITOR", _option("insert_now"), "low_confidence", [], ha,
            _schedule_impact(), intake_result=_intake_result())
        history = synth._build_history_summary(ha, {}, decision_status="MONITOR")
        assert summary["duration_p50_hours"] is None and summary["duration_reference_only"]
        assert history["duration_p80_hours"] is None and history["duration_reference_only"]
        assert "no similar past jobs and" in summary["primary_conclusion"]

    def test_analogs_with_durations_are_unaffected(self):
        ha = _analogs(analog_count=5)
        assert _decide(ha) == "PROCEED"
        summary = _synth()._build_executive_summary(
            "PROCEED", _option("insert_now"), "data_supported", [], ha,
            _schedule_impact(), intake_result=_intake_result())
        assert summary["duration_p50_hours"] == 6.0
        assert "duration_reference_only" not in summary


class TestRunningLcoClock:

    @pytest.mark.parametrize("status", ["normal", "urgent", "critical", "expired", "unknown"])
    def test_any_running_clock_escalates(self, status):
        assert _decide(_zero_analogs_without_flag(), lco_clock_status=status) == "ESCALATE"

    @pytest.mark.parametrize("status", ["not_applicable", ""])
    def test_no_clock_still_monitors(self, status):
        assert _decide(_zero_analogs_without_flag(), lco_clock_status=status) == "MONITOR"

    def test_reason_names_the_clock(self):
        intake = _intake_result(lco_clock_status="normal")
        reason = policy.escalation_reason(intake, _schedule_impact(),
                                          option_type="insert_now", zero_analogs=True)
        assert reason == "lco_clock_normal"
        summary = _synth()._build_executive_summary(
            "ESCALATE", _option("insert_now"), "low_confidence", [],
            _zero_analogs_without_flag(), _schedule_impact(), intake_result=intake)
        conclusion = summary["primary_conclusion"]
        assert "an LCO action-level clock is running ('normal')" in conclusion
        assert "cannot simply be watched" in conclusion
        assert "requires licensing review" not in conclusion
        assert "No similar past jobs exist." in conclusion

    @pytest.mark.parametrize("status", ["urgent", "critical", "expired", "unknown"])
    def test_a_fail_closed_clock_keeps_the_licensing_text(self, status):
        text = policy.escalation_reason_text(f"lco_clock_{status}")
        assert text == f"the LCO action-level clock is '{status}' and requires licensing review"

    def test_with_analogs_a_normal_clock_is_unchanged(self):
        # Outside the zero-analog rule a 'normal' clock does not fail closed.
        assert _decide(_analogs(analog_count=5), lco_clock_status="normal") == "PROCEED"


class TestDeferWithinConclusion:

    def _conclusion(self, cp_impact_hours):
        return _synth()._build_executive_summary(
            "DEFER", _option("defer_within_outage", cp_impact_hours=cp_impact_hours),
            "data_supported", [], _analogs(analog_count=5), _schedule_impact(),
            intake_result=_intake_result())["primary_conclusion"]

    def test_no_impact(self):
        assert "so the critical path is not extended" in self._conclusion(0.0)

    def test_impact_is_stated(self):
        text = self._conclusion(2.0)
        assert "critical path is still extended by about 2.0 h" in text
        assert "not extended" not in text


class TestExplicitEscalationReason:
    """An explicit escalate option is never attributed to the zero-analog rule."""

    def _conclusion(self, ha, criticality_label="non_critical"):
        return _synth()._build_executive_summary(
            "ESCALATE", _option("escalate_to_management"), "low_confidence", [],
            ha, _schedule_impact(criticality_label=criticality_label),
            intake_result=_intake_result())["primary_conclusion"]

    def test_names_the_escalation_not_the_rule(self):
        text = self._conclusion(_zero_analogs_without_flag())
        assert policy.escalation_reason_text("escalate_option") in text
        assert "not clearly off the critical path" not in text
        # The missing evidence is still stated.
        assert "No similar past jobs exist." in text
        assert "reference estimate only" in text

    def test_rule_still_named_when_it_decided(self):
        text = _synth()._build_executive_summary(
            "ESCALATE", _option("insert_now"), "low_confidence", [],
            _zero_analogs_without_flag(), _schedule_impact(criticality_label="critical"),
            intake_result=_intake_result())["primary_conclusion"]
        assert "not clearly off the critical path" in text


class TestZeroAnalogReasonWording:
    """The escalation states which zero-analog case it is, in Stage G's words."""

    def _conclusion(self, ha):
        summary = _synth()._build_executive_summary(
            "ESCALATE", _option("insert_now"), "low_confidence", [], ha,
            _schedule_impact(criticality_label="critical"), intake_result=_intake_result())
        return summary["primary_conclusion"]

    def test_none_found(self):
        conclusion = self._conclusion(_zero_analogs_without_flag())
        assert "No similar past jobs exist." in conclusion
        assert "recorded duration" not in conclusion

    def test_found_without_durations(self):
        conclusion = self._conclusion(_found_without_durations())
        assert "No similar past jobs with a recorded duration exist." in conclusion
