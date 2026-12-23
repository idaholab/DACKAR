"""
Schedule-engine responses that Stage E cannot use, and how it reports them.

- A response that cannot be used (wrong type, not finite, out of range,
  inconsistent) makes Stage E fall back to its CPM calculation with a
  note, instead of crashing past the fallback or breaking the output
  schema.  Usable but odd responses are kept, with a note.
- Percentiles the engine could not reach raise the criticality label.
- When the impact is unavailable because samples could not finish, the
  texts say so instead of "unknown duration".
"""
from __future__ import annotations

import pytest

from dackar.outage import policy
from dackar.outage import schedule_engine as engine

from .test_schedule_engine import _FakeEngine, _assess, _engine_response, _validate
from .test_stages_f_g import _analogs, _intake_result, _option, _run_generate, _schedule_impact, _synth

_FINISH = {"p50": 306.0, "p80": 311.0, "p90": 315.0}

UNUSABLE = {
    "baseline_null": dict(baseline_finish_hours=None),
    "baseline_text": dict(baseline_finish_hours="300"),
    "baseline_negative": dict(baseline_finish_hours=-1.0),
    "p50_nan": dict(finish_hours={**_FINISH, "p50": float("nan")}),
    "p90_infinite": dict(finish_hours={**_FINISH, "p90": float("inf")}),
    "p50_negative": dict(finish_hours={**_FINISH, "p50": -5.0}),
    "percentiles_out_of_order": dict(finish_hours={"p50": 320.0, "p80": 311.0, "p90": 315.0}),
    "reached_after_null": dict(finish_hours={"p50": None, "p80": 311.0, "p90": 315.0}),
    "finish_not_mapping": dict(finish_hours=[306.0, 311.0, 315.0]),
    "criticality_text": dict(emergent_criticality="high"),
    "criticality_above_one": dict(emergent_criticality=1.7),
    "probability_above_one": dict(probability_of_meeting_baseline=2.0),
    "incomplete_above_samples": dict(n_incomplete=300),
    "zero_samples": dict(n_samples=0, n_incomplete=0),
    "fractional_samples": dict(n_samples=200.5),
    "unknown_method": dict(method="magic"),
    "notes_string": dict(notes="engine note"),
    "engine_not_string": dict(engine=None),
}


class TestUnusableResponsesFallBack:

    @pytest.mark.parametrize("case", list(UNUSABLE))
    def test_falls_back_to_cpm_with_a_note(self, case):
        result = _assess(_FakeEngine(_engine_response(**UNUSABLE[case])))
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        assert result["float_analysis"]["criticality_basis"] == "cpm_float"
        assert any("schedule engine failed" in n for n in result["notes"])
        _validate(result)

    @pytest.mark.parametrize("case", list(UNUSABLE))
    def test_the_check_itself_rejects_it(self, case):
        with pytest.raises(ValueError):
            engine.validate_response(_engine_response(**UNUSABLE[case]))

    def test_response_that_is_not_a_mapping(self):
        result = _assess(_FakeEngine(response=[1, 2, 3]))
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        _validate(result)

    def test_error_while_mapping_falls_back(self, monkeypatch):
        from dackar.outage.stages.stage_e_schedule import ScheduleImpactAssessor

        def boom(*a, **k):
            raise RuntimeError("mapping failed")
        monkeypatch.setattr(ScheduleImpactAssessor, "_cp_metrics_from_engine", staticmethod(boom))
        result = _assess(_FakeEngine())
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        assert any("mapping failed" in n for n in result["notes"])

    def test_valid_response_passes_with_no_warning(self):
        assert engine.validate_response(_engine_response(), n_samples_requested=200,
                                        cpm_baseline_hours=200.0) == []
        result = _assess(_FakeEngine())
        assert result["cp_impact"]["method"] == "resource_constrained_monte_carlo"
        _validate(result)


class TestUsableButOddResponses:

    def test_fewer_samples_than_requested_is_noted(self):
        result = _assess(_FakeEngine(_engine_response(n_samples=150)))
        assert result["cp_impact"]["method"] == "resource_constrained_monte_carlo"
        assert any("fewer than the 200 requested" in n for n in result["notes"])
        _validate(result)

    def test_baseline_below_the_critical_path_is_noted(self):
        resp = _engine_response(baseline_finish_hours=150.0, planned_finish_hours=156.0,
                                finish_hours={"p50": 156.0, "p80": 160.0, "p90": 162.0})
        result = _assess(_FakeEngine(resp))
        assert result["cp_impact"]["method"] == "resource_constrained_monte_carlo"
        assert any("shorter than the unconstrained critical path" in n for n in result["notes"])
        _validate(result)


class TestUnreachedPercentiles:

    def test_unreached_p80_and_p90_are_near_critical(self):
        # 45 of 200 incomplete: enough to leave the P80 (top 20%) unreached.
        resp = _engine_response(finish_hours={"p50": 300.0, "p80": None, "p90": None},
                                n_incomplete=45)
        result = _assess(_FakeEngine(resp))
        fa = result["float_analysis"]
        assert fa["criticality_label"] == "near_critical"
        assert fa["criticality_basis"] == "resource_constrained"
        _validate(result)

    def test_unreached_p50_is_unknown_and_unavailable(self):
        resp = _engine_response(finish_hours={"p50": None, "p80": None, "p90": None},
                                n_incomplete=150, probability_of_meeting_baseline=0.0)
        result = _assess(_FakeEngine(resp))
        assert result["float_analysis"]["criticality_label"] == "unknown"
        cp = result["cp_impact"]
        assert cp["cp_impact_unavailable"] is True
        assert cp["cp_impact_unavailable_reason"] == "resource_constrained_samples_incomplete"
        _validate(result)

    def test_all_reached_with_no_move_stays_non_critical(self):
        resp = _engine_response(finish_hours={"p50": 300.0, "p80": 300.0, "p90": 300.0},
                                planned_finish_hours=300.0)
        result = _assess(_FakeEngine(resp))
        assert result["float_analysis"]["criticality_label"] == "non_critical"


def _unavailable(reason):
    schedule = _schedule_impact()
    schedule["cp_impact"].update(cp_impact_unavailable=True, cp_drag_hours=None,
                                 cp_impact_unavailable_reason=reason)
    return schedule


class TestUnavailableCauseTexts:

    def test_policy_cause(self):
        assert policy.cp_unavailable_cause(None) == "unknown duration"
        assert policy.cp_unavailable_cause(
            _unavailable("duration_distribution_unknown")) == "unknown duration"
        assert "could not finish" in policy.cp_unavailable_cause(
            _unavailable("resource_constrained_samples_incomplete"))

    def test_stage_f_note(self):
        result = _run_generate(_intake_result(),
                               _unavailable("resource_constrained_samples_incomplete"))
        insert = next(o for o in result["options"] if o["option_type"] == "insert_now")
        assert "could not finish" in insert["rationale"]
        assert "unknown duration" not in insert["rationale"]

    def test_stage_g_conclusion_and_review(self):
        schedule = _unavailable("resource_constrained_samples_incomplete")
        synth = _synth()
        summary = synth._build_executive_summary(
            "ESCALATE", _option("insert_now"), "sme_informed", [], _analogs(), schedule,
            intake_result=_intake_result())
        assert "could not finish" in summary["primary_conclusion"]
        assert "unknown duration" not in summary["primary_conclusion"]
        review = synth._determine_analyst_review(
            "ESCALATE", _intake_result(), _analogs(), {"options": []},
            ["cp_impact_unavailable"], schedule_impact_assessment=schedule)
        assert any("could not finish" in r for r in review["reason"].split("; "))

    def test_unknown_duration_keeps_its_wording(self):
        summary = _synth()._build_executive_summary(
            "ESCALATE", _option("insert_now"), "sme_informed", [], _analogs(),
            _unavailable("duration_distribution_unknown"), intake_result=_intake_result())
        assert "(unknown duration)" in summary["primary_conclusion"]
