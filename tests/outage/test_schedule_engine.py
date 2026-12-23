"""
Tests for the Stage E schedule-engine interface.

Covers:
    schedule_engine helpers   — sampling distributions chosen by sample size,
                                rebuilt from percentiles, sampled, crew mapping
    Stage D                   — sampling_distribution written next to the
                                reported percentiles
    Stage E with an engine    — request contents, cp_impact from the engine,
                                criticality raised by a resource-constrained
                                finish, incomplete samples, fallback when the
                                engine fails, schema validity
    Stage E without an engine — unchanged CPM path, now labelled with its method

DACKAR never imports a scheduler, so the engine here is a fake that records
the request; the LOGOS implementation (CPM.dackar_adapter) is tested in LOGOS.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pytest

from dackar.outage import schedule_engine as eng
from dackar.outage.stages.stage_d_analogs import HistoricalAnalogRetriever
from dackar.outage.stages.stage_e_schedule import (
    ScheduleImpactAssessor,
    ScheduleImpactConfig,
    _ScheduleNetwork,
)

SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"


# ===========================================================================
# Helpers: distributions
# ===========================================================================

class TestSamplingDistributionFromAnalogs:

    def test_ten_or_more_is_empirical_with_normalized_weights(self):
        durs = [float(x) for x in range(1, 11)]
        sd = eng.sampling_distribution_from_analogs(durs, [2.0] * 10)
        assert sd["type"] == "empirical"
        assert sd["values"] == durs
        assert sum(sd["weights"]) == pytest.approx(1.0)
        assert sd["n_observations"] == 10 and sd["source"] == "historical_analogs"

    def test_three_to_nine_is_weighted_three_point_swanson(self):
        sd = eng.sampling_distribution_from_analogs([4.0, 6.0, 8.0, 10.0, 30.0],
                                                    [1, 1, 1, 1, 1])
        assert sd["type"] == "three_point"
        assert (sd["low"], sd["mid"], sd["high"]) == (4.0, 8.0, 30.0)
        assert sd["probabilities"] == [0.3, 0.4, 0.3]
        assert sd["n_observations"] == 5

    def test_three_point_uses_reported_percentiles(self):
        sd = eng.sampling_distribution_from_analogs([10.0, 12.0, 14.0, 20.0, 40.0], None,
                                                    p50=13.29, p90=36.92)
        assert (sd["low"], sd["mid"], sd["high"]) == (10.0, 13.29, 36.92)

    def test_reported_percentiles_keep_the_order(self):
        sd = eng.sampling_distribution_from_analogs([10.0, 12.0, 14.0], None, p50=9.0, p90=8.0)
        assert sd["low"] <= sd["mid"] <= sd["high"]
        assert (sd["low"], sd["mid"], sd["high"]) == (9.0, 9.0, 9.0)

    def test_weights_move_the_three_point(self):
        heavy_low = eng.sampling_distribution_from_analogs([4.0, 8.0, 12.0], [10, 1, 1])
        assert heavy_low["mid"] == 4.0

    def test_fewer_than_three_gives_none(self):
        assert eng.sampling_distribution_from_analogs([5.0, 7.0], None) is None
        assert eng.sampling_distribution_from_analogs([], None) is None

    def test_thresholds_are_configurable(self):
        sd = eng.sampling_distribution_from_analogs([1.0, 2.0, 3.0], None, empirical_min=3)
        assert sd["type"] == "empirical"

    def test_bad_weights_fall_back_to_equal(self):
        sd = eng.sampling_distribution_from_analogs([1.0, 2.0, 3.0], [0, 0, 0])
        assert sd["mid"] == 2.0


class TestSamplingDistributionFromPercentiles:

    def test_lognormal_through_p50_p80(self):
        sd = eng.sampling_distribution_from_percentiles(
            {"p50_hours": 4.0, "p80_hours": 5.2, "distribution_type": "point_prior",
             "sample_size": 0})
        assert sd == {"type": "lognormal", "p50": 4.0, "p80": 5.2,
                      "source": "stage_d_percentiles:point_prior", "n_observations": 0}

    def test_point_when_no_spread(self):
        sd = eng.sampling_distribution_from_percentiles({"p50_hours": 6.0, "p80_hours": 6.0})
        assert sd["type"] == "three_point" and sd["low"] == sd["mid"] == sd["high"] == 6.0

    @pytest.mark.parametrize("p50", [None, 0.0, -1.0])
    def test_unknown_duration_gives_none(self, p50):
        assert eng.sampling_distribution_from_percentiles({"p50_hours": p50}) is None

    def test_stage_d_distribution_wins(self):
        sd = {"type": "three_point", "low": 1, "mid": 2, "high": 3}
        assert eng.sampling_distribution_for(
            {"p50_hours": 9.0, "p80_hours": 12.0, "sampling_distribution": sd}) == sd


class TestMakeSampler:

    def test_empirical_draws_only_observed_values(self):
        draw = eng.make_sampler({"type": "empirical", "values": [3.0, 9.0],
                                 "weights": [0.75, 0.25]}, np.random.default_rng(0))
        xs = [draw() for _ in range(4000)]
        assert set(xs) == {3.0, 9.0}
        assert np.mean(np.asarray(xs) == 3.0) == pytest.approx(0.75, abs=0.03)

    def test_three_point_uses_its_probabilities(self):
        draw = eng.make_sampler({"type": "three_point", "low": 1, "mid": 2, "high": 3,
                                 "probabilities": [0.3, 0.4, 0.3]}, np.random.default_rng(1))
        xs = np.asarray([draw() for _ in range(5000)])
        assert np.mean(xs == 2.0) == pytest.approx(0.4, abs=0.03)

    def test_lognormal_from_percentiles_hits_its_median_and_p80(self):
        draw = eng.make_sampler({"type": "lognormal", "p50": 10.0, "p80": 14.0},
                                np.random.default_rng(2))
        xs = np.asarray([draw() for _ in range(20000)])
        assert np.median(xs) == pytest.approx(10.0, rel=0.03)
        assert np.percentile(xs, 80) == pytest.approx(14.0, rel=0.03)

    def test_lognormal_median_sigma_form(self):
        draw = eng.make_sampler({"type": "lognormal", "median": 5.0, "sigma": 0.0},
                                np.random.default_rng(3))
        assert draw() == pytest.approx(5.0)

    def test_seeded_draws_repeat(self):
        sd = {"type": "three_point", "low": 1, "mid": 2, "high": 3}
        a = eng.make_sampler(sd, np.random.default_rng(7))
        b = eng.make_sampler(sd, np.random.default_rng(7))
        assert [a() for _ in range(20)] == [b() for _ in range(20)]

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            eng.make_sampler({"type": "beta"}, np.random.default_rng(0))


class TestRequiredResources:

    def test_structured_list_wins(self):
        ea = {"required_resources": [{"skill_type": "WELDER", "crew_count": 2}],
              "discipline": "MECH", "crew_size": 4}
        assert eng.required_resources(ea) == [{"skill_type": "WELDER", "crew_count": 2}]

    def test_discipline_and_crew_size(self):
        assert eng.required_resources({"discipline": "mech", "crew_size": 3}) == [
            {"skill_type": "MECH", "crew_count": 3}]

    def test_discipline_alone_is_one_worker(self):
        assert eng.required_resources({"discipline": "ELEC"}) == [
            {"skill_type": "ELEC", "crew_count": 1}]

    def test_nothing_known(self):
        assert eng.required_resources({}) == []


class TestValidateResponse:

    def test_missing_keys_raise(self):
        with pytest.raises(ValueError, match="missing"):
            eng.validate_response({"engine": "x"})

    def test_finish_needs_three_percentiles(self):
        resp = _engine_response()
        resp["finish_hours"] = {"p50": 1.0}
        with pytest.raises(ValueError, match="p50, p80 and p90"):
            eng.validate_response(resp)

    def test_valid_response_passes(self):
        eng.validate_response(_engine_response())

    def test_fake_engine_satisfies_the_protocol(self):
        assert isinstance(_FakeEngine(), eng.ScheduleImpactEngine)


# ===========================================================================
# Stage D: sampling_distribution next to the percentiles
# ===========================================================================

def _analog(hours, weight=1.0):
    return {"actual_duration_hours": hours, "relevance_weight": weight}


class TestStageDSamplingDistribution:

    def _sd(self, analogs, dist=None):
        return HistoricalAnalogRetriever()._sampling_distribution(
            analogs, dist or {"p50_hours": 5.0, "p80_hours": 6.5,
                              "distribution_type": "empirical"})

    def test_many_analogs_are_empirical(self):
        assert self._sd([_analog(float(h)) for h in range(1, 13)])["type"] == "empirical"

    def test_few_analogs_are_three_point(self):
        assert self._sd([_analog(h) for h in (3.0, 5.0, 9.0)])["type"] == "three_point"

    def test_three_point_matches_the_reported_percentiles(self):
        stage = HistoricalAnalogRetriever()
        rows = [_analog(d, w) for d, w in zip([10, 12, 14, 20, 40], [1, .9, .8, .7, .6])]
        dist, _ = stage._fit_duration_distribution(rows, None)
        sd = stage._sampling_distribution(rows, dist)
        assert sd["type"] == "three_point"
        assert sd["mid"] == dist["p50_hours"] and sd["high"] == dist["p90_hours"]
        assert sd["low"] <= sd["mid"]

    def test_single_analog_uses_its_percentiles_and_says_so(self):
        sd = self._sd([_analog(4.0)], {"p50_hours": 4.0, "p80_hours": 5.2,
                                       "distribution_type": "single_analog_prior"})
        assert sd["type"] == "lognormal"
        assert sd["source"] == "stage_d_percentiles:single_analog_prior"

    def test_zero_analogs_label_their_basis(self):
        sd = self._sd([], {"p50_hours": 4.0, "p80_hours": 5.2,
                           "distribution_type": "point_prior",
                           "estimate_basis": "planned_duration"})
        assert sd["source"] == "stage_d_percentiles:planned_duration"

    def test_unknown_duration_has_no_sampling_distribution(self):
        assert self._sd([], {"p50_hours": None, "distribution_type": "unknown"}) is None

    def test_analogs_without_durations_are_ignored(self):
        rows = [_analog(None)] * 5 + [_analog(h) for h in (3.0, 5.0, 9.0)]
        sd = self._sd(rows)
        assert sd["type"] == "three_point" and sd["n_observations"] == 3

    def test_output_is_schema_valid(self):
        schema = json.loads((SCHEMAS / "historical_analogs.json").read_text(encoding="utf-8"))
        sub = schema["properties"]["duration_distribution"]["properties"]["sampling_distribution"]
        for rows in ([_analog(float(h)) for h in range(1, 13)],
                     [_analog(h) for h in (3.0, 5.0, 9.0)], [_analog(4.0)]):
            jsonschema.validate(self._sd(rows), sub)


# ===========================================================================
# Stage E with a schedule engine
# ===========================================================================

class _Act:
    def __init__(self, name):
        self.name = name
        self.description = name

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, _Act) and self.name == other.name


class _Pert:
    """CPM stub: inserting a job after T01 keeps 100 h of float."""

    def __init__(self):
        self.t01, self.t02 = _Act("T01"), _Act("T02")
        self.task_to_activity = {"T01": self.t01, "T02": self.t02}
        self.infoDict = {
            self.t01: {"es": 0.0, "ef": 24.0, "ls": 0.0, "lf": 24.0, "slack": 100.0},
            self.t02: {"es": 24.0, "ef": 48.0, "ls": 24.0, "lf": 48.0, "slack": 100.0},
        }
        self.forwardDict = {self.t01: [self.t02], self.t02: []}
        self.startTime = datetime(2026, 4, 1, tzinfo=timezone.utc)
        self._extra = 0.0

    def generateInfo(self):
        pass

    def resetInfo(self):
        pass

    def getProjectDuration(self):
        return 200.0 + self._extra

    def clone_for_analysis(self):
        return copy.deepcopy(self)

    def insert_task(self, task_dict, after_task_id=None, before_task_id=None):
        act = _Act(task_dict["task_id"])
        self.task_to_activity[act.name] = act
        self.infoDict[act] = {"es": 24.0, "ef": 24.0 + task_dict["duration"],
                              "ls": 24.0, "lf": 124.0, "slack": 100.0}
        self.forwardDict[act] = []

    def set_durations(self, durations):
        pass


def _engine_response(**over):
    resp = {
        "engine": "fake.engine", "method": "resource_constrained_monte_carlo",
        "baseline_finish_hours": 300.0, "planned_finish_hours": 305.0,
        "finish_hours": {"p50": 306.0, "p80": 311.0, "p90": 315.0},
        "probability_of_meeting_baseline": 0.1, "emergent_criticality": 0.9,
        "n_samples": 200, "n_incomplete": 0, "notes": ["fake note"],
    }
    resp.update(over)
    return resp


class _FakeEngine:
    def __init__(self, response=None, error=None):
        self.requests: List[Dict] = []
        self.response = response or _engine_response()
        self.error = error

    def assess_insertion(self, request):
        self.requests.append(copy.deepcopy(dict(request)))
        if self.error:
            raise self.error
        return copy.deepcopy(self.response)


def _assess(engine=None, *, analogs=None, flags=None, ea_extra=None, **cfg):
    pert = _Pert()
    builder = MagicMock()
    builder.build.return_value = pert
    cfg.setdefault("monte_carlo_runs", 200)
    config = ScheduleImpactConfig(baseline_schedule_version="", random_seed=11, **cfg)
    stage = ScheduleImpactAssessor(
        config=config,
        schedule_loader=lambda *a, **kw: MagicMock(outage_config={"version_id": "V1"}),
        schedule_graph_builder=builder,
        schedule_engine=engine,
    )
    # The activity's own planned duration (9 h) differs from Stage D's P50
    # (6 h), so the tests can tell which one the request carries.
    ea = {"activity_id": "EA1", "outage_id": "RF-22", "planned_duration_hours": 9.0,
          "outage_phase": "maintenance", "discipline": "MECH", "crew_size": 2,
          "raw_description": "Repack valve", **(ea_extra or {})}
    intake = {"outage_phase": "maintenance", "execution_mode_flags": flags or {}}
    if analogs is None:
        analogs = {"duration_distribution": {
            "p50_hours": 6.0, "p80_hours": 8.0, "p90_hours": 10.0,
            "confidence_tier": "sme_informed", "distribution_type": "empirical",
            "sample_size": 4,
            "sampling_distribution": {"type": "three_point", "low": 4.0, "mid": 6.0,
                                      "high": 10.0, "probabilities": [0.3, 0.4, 0.3],
                                      "source": "historical_analogs", "n_observations": 4},
        }}
    return stage.assess(ea, intake, analogs, {"run_id": "R1", "started_at": "2026-04-01T00:00:00Z"})


def _validate(result):
    schema = json.loads((SCHEMAS / "schedule_impact_assessment.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schema)


class TestStageEWithEngine:

    def test_request_carries_the_stage_d_distribution_unchanged(self):
        engine = _FakeEngine()
        _assess(engine)
        (req,) = engine.requests
        assert req["outage_id"] == "RF-22" and req["schedule_version"] == "working"
        task = req["emergent_task"]
        assert task["task_id"] == "EA::EA1"
        assert task["duration_distribution"]["type"] == "three_point"
        assert task["duration_distribution"]["high"] == 10.0
        assert task["planned_duration_hours"] == 6.0   # Stage D's P50, not the 9 h planned
        assert task["required_resources"] == [{"skill_type": "MECH", "crew_count": 2}]
        assert req["insertion"]["after_task_id"] == "T01"
        assert req["insertion"]["lead_hours"] == 0.0
        assert req["n_samples"] == 200 and req["seed"] == 11

    def test_request_duration_is_the_p80_with_use_p80_for_float_analysis(self):
        engine = _FakeEngine()
        _assess(engine, use_p80_for_float_analysis=True)
        assert engine.requests[0]["emergent_task"]["planned_duration_hours"] == 8.0

    def test_request_without_stage_d_distribution_rebuilds_from_percentiles(self):
        engine = _FakeEngine()
        _assess(engine, analogs={"duration_distribution": {
            "p50_hours": 6.0, "p80_hours": 8.0, "p90_hours": 10.0,
            "confidence_tier": "sme_informed", "distribution_type": "empirical"}})
        sd = engine.requests[0]["emergent_task"]["duration_distribution"]
        assert sd["type"] == "lognormal" and sd["p50"] == 6.0 and sd["p80"] == 8.0

    def test_permit_lead_time_is_passed_not_added_to_the_distribution(self):
        engine = _FakeEngine()
        _assess(engine, flags={"has_rp_hold": True})
        req = engine.requests[0]
        assert req["insertion"]["lead_hours"] == pytest.approx(4.0)
        assert req["emergent_task"]["duration_distribution"]["mid"] == 6.0

    def test_cp_impact_comes_from_the_engine(self):
        cp = _assess(_FakeEngine())["cp_impact"]
        assert cp["method"] == "resource_constrained_monte_carlo"
        assert cp["baseline_cp_hours"] == 300.0
        assert cp["cpm_baseline_cp_hours"] == 200.0
        assert cp["estimated_new_cp_hours"] == 306.0
        assert cp["cp_drag_hours"] == 6.0
        assert (cp["p80_cp_hours"], cp["p90_cp_hours"]) == (311.0, 315.0)
        assert cp["cp_sensitivity_score"] == 0.9
        assert cp["planned_new_cp_hours"] == 305.0
        assert cp["n_incomplete_samples"] == 0
        assert cp["probability_of_meeting_baseline"] == 0.1
        assert "locked_baseline_cp_hours" not in cp

    def test_resource_constrained_finish_raises_criticality(self):
        result = _assess(_FakeEngine())
        fa = result["float_analysis"]
        # CPM float alone says non-critical (100 h of slack).
        assert fa["criticality_label"] == "critical"
        assert fa["criticality_basis"] == "resource_constrained"
        assert fa["is_critical_path_impact"] is True

    def test_only_p90_moving_is_near_critical(self):
        resp = _engine_response(finish_hours={"p50": 300.0, "p80": 300.0, "p90": 304.0},
                                planned_finish_hours=300.0)
        fa = _assess(_FakeEngine(resp))["float_analysis"]
        assert fa["criticality_label"] == "near_critical"
        assert fa["criticality_basis"] == "resource_constrained"
        assert fa["is_critical_path_impact"] is False

    def test_no_resource_constrained_move_keeps_the_cpm_label(self):
        resp = _engine_response(finish_hours={"p50": 300.0, "p80": 300.0, "p90": 300.0},
                                planned_finish_hours=300.0, emergent_criticality=0.0)
        result = _assess(_FakeEngine(resp))
        assert result["float_analysis"]["criticality_label"] == "non_critical"
        assert result["float_analysis"]["criticality_basis"] == "cpm_float"
        assert result["cp_impact"]["cp_drag_hours"] == 0.0

    def test_incomplete_samples_at_the_median_make_impact_unavailable(self):
        resp = _engine_response(finish_hours={"p50": None, "p80": None, "p90": None},
                                n_incomplete=150)
        cp = _assess(_FakeEngine(resp))["cp_impact"]
        assert cp["cp_impact_unavailable"] is True
        assert cp["cp_impact_unavailable_reason"] == "resource_constrained_samples_incomplete"
        assert cp["cp_drag_hours"] is None and cp["estimated_new_cp_hours"] is None
        assert cp["n_incomplete_samples"] == 150

    def test_notes_and_provenance_name_the_engine(self):
        result = _assess(_FakeEngine())
        assert result["provenance"]["schedule_engine"] == "fake.engine"
        assert "resource-constrained schedule engine" in result["notes"][0]
        assert "fake note" in result["notes"]
        sd = result["duration_estimate"]["sampling_distribution"]
        assert sd["type"] == "three_point"

    @pytest.mark.parametrize("resp", [
        _engine_response(),
        _engine_response(finish_hours={"p50": None, "p80": None, "p90": None}, n_incomplete=200),
    ])
    def test_output_is_schema_valid(self, resp):
        _validate(_assess(_FakeEngine(resp)))

    def test_engine_failure_falls_back_to_cpm_and_says_so(self):
        result = _assess(_FakeEngine(error=RuntimeError("plan not found")))
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        assert result["cp_impact"]["baseline_cp_hours"] == 200.0
        assert any("plan not found" in n for n in result["notes"])
        assert result["provenance"]["schedule_engine"] is None
        _validate(result)

    def test_malformed_response_falls_back(self):
        result = _assess(_FakeEngine({"engine": "broken"}))
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        assert any("missing" in n for n in result["notes"])

    def test_engine_gets_a_minimum_number_of_samples(self):
        engine = _FakeEngine()
        result = _assess(engine, monte_carlo_runs=3)
        assert engine.requests[0]["n_samples"] == 100
        assert result["cp_impact"]["method"] == "resource_constrained_monte_carlo"

    def test_engine_can_be_switched_off(self):
        engine = _FakeEngine()
        result = _assess(engine, use_schedule_engine=False)
        assert engine.requests == []
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"

    def test_unknown_duration_never_calls_the_engine(self):
        engine = _FakeEngine()
        result = _assess(engine, analogs={"duration_distribution": {
            "p50_hours": None, "p80_hours": None, "p90_hours": None,
            "confidence_tier": "low_confidence", "distribution_type": "unknown"}})
        assert engine.requests == []
        assert result["cp_impact"]["cp_impact_unavailable_reason"] == "duration_distribution_unknown"


class _EndPert(_Pert):
    """CPM stub: T01 -> END; a job inserted before END keeps 50 h of its own float."""

    def __init__(self, job_slack=50.0):
        super().__init__()
        self.end = _Act("END")
        self.task_to_activity["END"] = self.end
        self.infoDict[self.end] = {"es": 200.0, "ef": 200.0, "ls": 200.0, "lf": 200.0,
                                   "slack": 0.0}
        self.forwardDict[self.t01] = [self.end]
        self.forwardDict[self.end] = []
        self.job_slack = job_slack

    def insert_task(self, task_dict, after_task_id=None, before_task_id=None):
        if self.job_slack is None:  # the job never appears in the network
            return
        super().insert_task(task_dict, after_task_id, before_task_id)
        self.infoDict[self.task_to_activity[task_dict["task_id"]]]["slack"] = self.job_slack


class TestFloatAnalysisUsesTheJobsOwnFloat:
    """Remaining float is the inserted job's slack, not its successor's.

    The END milestone always has zero slack, so reading the successor made every
    insertion before END look critical.
    """

    @staticmethod
    def _float(pert, **cfg):
        stage = ScheduleImpactAssessor(config=ScheduleImpactConfig(baseline_schedule_version="",
                                                                   **cfg))
        net = _ScheduleNetwork(pert=pert, baseline_cp_hours=200.0)
        ip = {"emergent_task_id": "EA::JOB", "after_task_id": "T01", "before_task_id": "END"}
        return stage._compute_float_analysis(net, ip, 6.0)

    def test_job_with_float_before_end_is_not_critical(self):
        fa = self._float(_EndPert(job_slack=50.0), near_critical_float_threshold_hours=8.0)
        assert fa["remaining_float_after"] == pytest.approx(50.0)
        assert fa["criticality_label"] == "non_critical"
        assert fa["is_critical_path_impact"] is False

    def test_job_without_float_is_critical(self):
        fa = self._float(_EndPert(job_slack=0.0))
        assert fa["criticality_label"] == "critical" and fa["is_critical_path_impact"] is True

    def test_missing_job_falls_back_to_the_successor(self):
        fa = self._float(_EndPert(job_slack=None))
        assert fa["remaining_float_after"] == pytest.approx(0.0)
        assert fa["criticality_label"] == "critical"


class TestStageEWithoutEngine:

    def test_cpm_path_is_labelled(self):
        result = _assess(None)
        assert result["cp_impact"]["method"] == "cpm_monte_carlo"
        assert result["float_analysis"]["criticality_basis"] == "cpm_float"
        assert result["provenance"]["schedule_engine"] is None
        _validate(result)

    def test_three_scenario_proxy_is_labelled(self):
        assert _assess(None, monte_carlo_runs=3)["cp_impact"]["method"] == "cpm_3scenario"

    def test_cpm_monte_carlo_samples_the_stage_d_distribution(self):
        stage = ScheduleImpactAssessor()
        sd = {"type": "three_point", "low": 2.0, "mid": 5.0, "high": 9.0}
        draw = stage._build_duration_sampler({"p50_hours": 5.0, "p80_hours": 50.0,
                                              "sampling_distribution": sd}, 1.0, seed=0)
        assert {draw() for _ in range(300)} == {3.0, 6.0, 10.0}

    def test_lognormal_fit_is_kept_for_reproduction(self):
        stage = ScheduleImpactAssessor(ScheduleImpactConfig(duration_sampling="lognormal_fit"))
        sd = {"type": "three_point", "low": 2.0, "mid": 5.0, "high": 9.0}
        draw = stage._build_duration_sampler({"p50_hours": 5.0, "p80_hours": 7.0,
                                              "sampling_distribution": sd}, 0.0, seed=0)
        assert len({round(draw(), 6) for _ in range(50)}) > 3

    def test_invalid_sampling_mode_is_rejected(self):
        with pytest.raises(ValueError, match="duration_sampling"):
            ScheduleImpactAssessor(ScheduleImpactConfig(duration_sampling="beta"))


# ===========================================================================
# What was sampled is what is reported
# ===========================================================================

_THREE_POINT = {"type": "three_point", "low": 4.0, "mid": 6.0, "high": 10.0,
                "probabilities": [0.3, 0.4, 0.3], "source": "historical_analogs",
                "n_observations": 4}


def _dist(**over):
    d = {"p50_hours": 6.0, "p80_hours": 8.0, "p90_hours": 10.0,
         "confidence_tier": "sme_informed", "distribution_type": "empirical",
         "sample_size": 4, "sampling_distribution": dict(_THREE_POINT)}
    d.update(over)
    return {"duration_distribution": {k: v for k, v in d.items() if v is not None}}


class TestSampledDistributionIsReported:

    def test_engine_path_reports_what_was_sent(self):
        engine = _FakeEngine()
        result = _assess(engine)
        sent = engine.requests[0]["emergent_task"]["duration_distribution"]
        assert result["duration_estimate"]["sampling_distribution"] == sent
        _validate(result)

    def test_cpm_path_reports_stage_ds_distribution_and_names_it(self):
        result = _assess(None)
        assert result["duration_estimate"]["sampling_distribution"] == _THREE_POINT
        note = result["notes"][0]
        assert "200-sample unconstrained CPM Monte Carlo" in note
        assert "three-point estimate of 4 similar past jobs" in note
        assert "lognormal" not in note
        _validate(result)

    def test_lognormal_fit_reports_the_fit(self):
        result = _assess(None, duration_sampling="lognormal_fit")
        sd = result["duration_estimate"]["sampling_distribution"]
        assert sd["type"] == "lognormal" and sd["source"] == "stage_e_lognormal_fit:p50_p80"
        assert sd["median"] == pytest.approx(6.0)
        assert "lognormal fitted to Stage D's p50 p80" in result["notes"][0]
        _validate(result)

    def test_mean_and_std_without_a_distribution_sample_what_is_reported(self):
        # Mean 9 / std 3 and no percentile above P50: the spread is kept as a
        # lognormal with that mean and std (not a point at P50), and what is
        # reported is what is drawn.
        analogs = _dist(p80_hours=None, p90_hours=None, sampling_distribution=None,
                        mean_hours=9.0, std_hours=3.0)
        stage = ScheduleImpactAssessor(ScheduleImpactConfig(baseline_schedule_version=""))
        dist = analogs["duration_distribution"]
        reported = stage._sampled_distribution(dist)
        assert reported["type"] == "lognormal" and reported["source"].endswith(":mean_std")
        draw = stage._build_duration_sampler(dist, seed=0)
        draws = np.array([draw() for _ in range(4000)])
        assert abs(draws.mean() - 9.0) < 0.2 and abs(draws.std() - 3.0) < 0.3

    def test_three_scenario_proxy_samples_nothing(self):
        result = _assess(None, monte_carlo_runs=3)
        assert result["duration_estimate"]["sampling_distribution"] is None
        assert "3-scenario deterministic proxy" in result["notes"][0]
        assert result["provenance"]["monte_carlo_runs"] == 3
        _validate(result)

    def test_unsampleable_stage_d_distribution_falls_back_to_the_fit(self, caplog):
        bad = {"type": "three_point", "low": 4.0, "mid": 6.0}   # no high
        with caplog.at_level("WARNING"):
            result = _assess(None, analogs=_dist(sampling_distribution=bad))
        assert "cannot be sampled" in caplog.text
        assert result["duration_estimate"]["sampling_distribution"]["source"].startswith(
            "stage_e_lognormal_fit:")


class TestEngineStatusAndSampleCount:

    @pytest.mark.parametrize("kwargs, status", [
        (dict(engine=None), "not_configured"),
        (dict(engine="fake", use_schedule_engine=False), "disabled"),
        (dict(engine="fake"), "used"),
        (dict(engine="error"), "failed"),
    ])
    def test_status_is_recorded(self, kwargs, status):
        engine = kwargs.pop("engine")
        engine = (_FakeEngine() if engine == "fake"
                  else _FakeEngine(error=RuntimeError("boom")) if engine == "error" else None)
        result = _assess(engine, **kwargs)
        prov = result["provenance"]
        assert prov["schedule_engine_status"] == status
        assert (prov["schedule_engine_error"] == "RuntimeError: boom") is (status == "failed")
        _validate(result)

    def test_unknown_duration_is_recorded(self):
        result = _assess(_FakeEngine(), analogs=_dist(p50_hours=None, distribution_type="unknown",
                                                      sampling_distribution=None))
        assert result["provenance"]["schedule_engine_status"] == "skipped_unknown_duration"
        assert result["provenance"]["monte_carlo_runs"] == 0

    def test_engine_sample_count_is_credited(self):
        # monte_carlo_runs=3 alone would be the 3-scenario proxy; the engine
        # gets at least engine_min_samples and ran 200.
        with_engine = _assess(_FakeEngine(), monte_carlo_runs=3)
        proxy = _assess(None, monte_carlo_runs=3)
        assert with_engine["provenance"]["monte_carlo_runs"] == 200
        assert with_engine["confidence"] > proxy["confidence"]

    def test_request_building_errors_are_not_engine_failures(self, monkeypatch):
        def broken(*a, **kw):
            raise KeyError("outage_id")
        monkeypatch.setattr(ScheduleImpactAssessor, "_build_engine_request", broken)
        with pytest.raises(KeyError):
            _assess(_FakeEngine())


# ===========================================================================
# Bad inputs to the sampling helpers
# ===========================================================================

class TestSamplingGuards:

    def test_quantile_ignores_non_finite_and_non_positive_values(self):
        assert eng.weighted_quantile([5.0, float("nan"), -2.0, 0.0, 7.0], None, 0.5) == 5.0

    def test_nan_weight_falls_back_to_equal_weights(self):
        assert eng.weighted_quantile([1.0, 2.0, 3.0], [float("nan"), 1.0, 1.0], 0.5) == 2.0

    def test_quantile_needs_a_value(self):
        with pytest.raises(ValueError):
            eng.weighted_quantile([float("nan")], None, 0.5)

    def test_bad_durations_are_dropped_before_choosing_the_form(self):
        sd = eng.sampling_distribution_from_analogs(
            [4.0, float("nan"), -1.0, 5.0, 9.0], [1.0, 1.0, 1.0, float("nan"), 1.0])
        assert sd["type"] == "three_point" and sd["n_observations"] == 3
        assert min(sd["low"], sd["mid"], sd["high"]) > 0

    @pytest.mark.parametrize("sd, match", [
        ({"type": "empirical", "values": []}, "at least one value"),
        ({"type": "empirical", "values": [1.0, 2.0], "weights": [0.0, 0.0]}, "weights"),
        ({"type": "empirical", "values": [1.0, float("nan")]}, "finite"),
        ({"type": "three_point", "low": 1.0, "mid": 2.0}, "'high'"),
        ({"type": "three_point", "low": 1.0, "mid": 2.0, "high": 3.0,
          "probabilities": [0.5, float("nan"), 0.5]}, "weights"),
        ({"type": "lognormal", "p50": 0.0, "p80": 5.0}, "'p50'"),
        ({"type": "lognormal", "median": 4.0}, "'sigma'"),
        ({"type": "lognormal", "median": 4.0, "sigma": -1.0}, "'sigma'"),
    ])
    def test_make_sampler_rejects_what_cannot_be_sampled(self, sd, match):
        with pytest.raises(ValueError, match=match):
            eng.make_sampler(sd, np.random.default_rng(0))

    def test_zero_three_point_values_are_allowed(self):
        draw = eng.make_sampler({"type": "three_point", "low": 0.0, "mid": 2.0, "high": 3.0},
                                np.random.default_rng(0))
        assert {draw() for _ in range(200)} == {0.0, 2.0, 3.0}

    @pytest.mark.parametrize("schema_file, path", [
        ("historical_analogs.json", ("duration_distribution", "sampling_distribution")),
        ("schedule_impact_assessment.json", ("duration_estimate", "sampling_distribution")),
    ])
    @pytest.mark.parametrize("sd", [
        {"type": "empirical"}, {"type": "empirical", "values": []},
        {"type": "three_point", "low": 1.0, "mid": 2.0},
        {"type": "lognormal", "p50": 4.0}, {"type": "lognormal", "median": 4.0},
    ])
    def test_schemas_reject_incomplete_distributions(self, schema_file, path, sd):
        schema = json.loads((SCHEMAS / schema_file).read_text(encoding="utf-8"))
        sub = schema["properties"][path[0]]["properties"][path[1]]
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(sd, sub)

    def test_stage_d_retrieve_writes_a_schema_valid_distribution(self):
        # Through Stage D's full retrieve() (the Millbrook Unit 2 case runs
        # the real retriever over its history), not only its helper.
        import millbrook_u2_case as u2
        schema = json.loads((SCHEMAS / "historical_analogs.json").read_text(encoding="utf-8"))
        kinds = set()
        for name in u2.SCENARIO_SPECS:
            analogs = u2.run_scenario(name)["analogs"]
            jsonschema.validate(analogs, schema)
            sd = analogs["duration_distribution"].get("sampling_distribution")
            assert sd is not None
            kinds.add(sd["type"])
        assert len(kinds) >= 2   # more than one form is exercised


# ===========================================================================
# Defer within the outage reads the corrected float
# ===========================================================================

def _assess_before_end(job_slack):
    """Real Stage E on a job inserted before END that keeps ``job_slack`` h."""
    pert = _EndPert(job_slack=job_slack)
    builder = MagicMock()
    builder.build.return_value = pert
    stage = ScheduleImpactAssessor(
        config=ScheduleImpactConfig(baseline_schedule_version="", random_seed=1,
                                    monte_carlo_runs=20),
        schedule_loader=lambda *a, **kw: MagicMock(outage_config={"version_id": "V1"}),
        schedule_graph_builder=builder,
    )
    ea = {"activity_id": "EA1", "outage_id": "RF-22", "outage_phase": "maintenance",
          "raw_description": "Repack AFW drain valve"}
    analogs = _dist()
    schedule = stage.assess(ea, {"outage_phase": "maintenance", "execution_mode_flags": {}},
                            analogs, {"run_id": "R1", "started_at": "2026-04-01T00:00:00Z"})
    return ea, analogs, schedule


@pytest.mark.parametrize("job_slack, feasible", [(50.0, True), (0.0, False)])
def test_defer_within_outage_uses_the_jobs_own_float(job_slack, feasible):
    """The AFW drain valve case: work inserted before END keeps float of its
    own.  Reading END's zero slack instead ruled out deferring within the
    outage for every such job.  Runs where Stage F has that option (once the
    zero-analog-rule branch is merged); skipped otherwise."""
    from dackar.outage.stages.stage_f_options import InsertionOptionGenerator

    ea, analogs, schedule = _assess_before_end(job_slack)
    assert schedule["insertion_point"]["before_task_id"] == "END"
    assert schedule["float_analysis"]["remaining_float_after"] == pytest.approx(job_slack)
    intake = {"has_regulatory_constraint": False, "regulatory_drivers": [],
              "lco_clock_status": "not_applicable", "safety_classification": "unknown",
              "unknown_abbreviation_rate": 0.0}
    chain = {"summary": {"causal_posture": "not_assessed"}, "chain_links": []}
    options = InsertionOptionGenerator().generate(
        ea, intake, chain, schedule, analogs,
        {"run_id": "R1", "started_at": "2026-04-01T00:00:00Z"})["options"]
    within = [o for o in options if o["option_type"] == "defer_within_outage"]
    if not within:
        pytest.skip("Stage F has no defer_within_outage option on this branch")
    (opt,) = within
    assert opt["feasible"] is feasible
    if feasible:
        assert f"{job_slack:.1f} h of float" in opt["rationale"]
