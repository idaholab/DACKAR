"""
Stage E: when the job can start, what is actually sampled, and displaced-task labels.

Covers:
    earliest start      — the request carries ``insertion.earliest_start_hours``
                          (actual start, else detection time, clamped at 0) and
                          ``contract_version``; the CPM figures say when they
                          start the job before it can start
    after the finish    — a job that can only start at or after the planned
                          finish is inserted after the plan's last task and
                          flagged, in Stage E and in the pre-pass determiner
    sampled percentiles — the exact P50 / P80 / P90 of each distribution form,
                          and Stage E's flag when they differ from Stage D's
    displaced tasks     — START / END never listed; each carries a criticality
                          label from its float and a discipline from its crews
    contract version    — a different major version in a response is noted
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pytest

from dackar.outage import schedule_engine as eng
from dackar.outage.stages.insertion_point_determiner import InsertionPointDeterminer
from dackar.outage.stages.stage_e_schedule import (
    ScheduleImpactAssessor,
    ScheduleImpactConfig,
    _ScheduleNetwork,
    _task_discipline,
)

from .test_schedule_engine import _Act, _EndPert, _FakeEngine, _Pert, _engine_response

SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"
T0 = "2026-04-01T00:00:00+00:00"


def _at(hours: float) -> str:
    """ISO time ``hours`` after the stub plans' start (2026-04-01 00:00 UTC)."""
    from datetime import datetime, timedelta, timezone
    return (datetime(2026, 4, 1, tzinfo=timezone.utc) + timedelta(hours=hours)).isoformat()


class _LowFloatT02(_Pert):
    """T01 (ends 24 h, 100 h float) is the most-float task; T02 has 50 h."""

    def __init__(self):
        super().__init__()
        self.infoDict[self.t02]["slack"] = 50.0


class _GapPert(_Pert):
    """T01 runs 0-24 h and T02 40-64 h: nothing runs from 24 h to 40 h."""

    def __init__(self):
        super().__init__()
        self.infoDict[self.t02].update(es=40.0, ef=64.0, ls=40.0, lf=64.0)


def _stage(pert, engine=None, **cfg):
    builder = MagicMock()
    builder.build.return_value = pert
    cfg.setdefault("monte_carlo_runs", 50)
    config = ScheduleImpactConfig(baseline_schedule_version="", random_seed=3, **cfg)
    return ScheduleImpactAssessor(
        config=config,
        schedule_loader=lambda *a, **kw: MagicMock(outage_config={"version_id": "V1"}),
        schedule_graph_builder=builder,
        schedule_engine=engine,
    )


def _analogs(**over):
    dd = {"p50_hours": 6.0, "p80_hours": 8.0, "p90_hours": 10.0,
          "confidence_tier": "sme_informed", "distribution_type": "empirical",
          "sample_size": 4,
          "sampling_distribution": {"type": "three_point", "low": 4.0, "mid": 6.0,
                                    "high": 10.0, "probabilities": [0.3, 0.4, 0.3],
                                    "source": "historical_analogs", "n_observations": 4}}
    dd.update(over)
    return {"duration_distribution": dd}


def _run(pert=None, engine=None, *, ea_extra=None, analogs=None, schedule_context=None, **cfg):
    stage = _stage(pert if pert is not None else _Pert(), engine, **cfg)
    ea = {"activity_id": "EA1", "outage_id": "RF-22", "planned_duration_hours": 9.0,
          "outage_phase": "maintenance", "discipline": "mechanical", "crew_size": 2,
          "raw_description": "Repack valve", **(ea_extra or {})}
    intake = {"outage_phase": "maintenance", "execution_mode_flags": {}}
    return stage.assess(ea, intake, analogs or _analogs(),
                        {"run_id": "R1", "started_at": T0},
                        schedule_context=schedule_context)


def _validate(result):
    schema = json.loads((SCHEMAS / "schedule_impact_assessment.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schema)


# ===========================================================================
# Earliest start in the request
# ===========================================================================

class TestEarliestStart:

    def test_request_carries_the_detection_time_and_contract_version(self):
        engine = _FakeEngine()
        result = _run(engine=engine, ea_extra={"detection_timestamp": _at(30.0)})
        req = engine.requests[0]
        assert req["contract_version"] == eng.CONTRACT_VERSION
        assert req["insertion"]["earliest_start_hours"] == pytest.approx(30.0)
        assert result["insertion_point"]["earliest_start_hours"] == pytest.approx(30.0)
        _validate(result)

    def test_actual_start_wins_over_detection(self):
        engine = _FakeEngine()
        _run(engine=engine, ea_extra={"detection_timestamp": _at(5.0),
                                      "actual_start": _at(12.0)})
        assert engine.requests[0]["insertion"]["earliest_start_hours"] == pytest.approx(12.0)

    def test_found_before_the_outage_starts_at_zero(self):
        engine = _FakeEngine()
        _run(engine=engine, ea_extra={"detection_timestamp": _at(-48.0)})
        assert engine.requests[0]["insertion"]["earliest_start_hours"] == 0.0

    def test_absent_when_no_time_is_known(self):
        engine = _FakeEngine()
        result = _run(engine=engine)
        assert "earliest_start_hours" not in engine.requests[0]["insertion"]
        assert result["insertion_point"]["earliest_start_hours"] is None
        assert result["insertion_point"]["starts_after_planned_finish"] is False
        _validate(result)

    def test_cpm_figures_say_they_start_the_job_too_early(self):
        # Found at 30 h, between T01 (ends 24 h) and T02 (starts 40 h): it
        # follows T01, so the critical path starts it 6 h too early.
        result = _run(_GapPert(), ea_extra={"detection_timestamp": _at(30.0)})
        assert result["insertion_point"]["after_task_id"] == "T01"
        notes = " ".join(result["notes"])
        assert "cannot start before 30.0 h" in notes
        assert "understate the impact by up to 6.0 h" in notes
        fa = result["float_analysis"]
        assert fa["earliest_start_wait_hours"] == 6.0
        assert fa["remaining_float_after"] == 94.0 and fa["available_float_before"] == 94.0

    def test_no_such_note_with_an_engine(self):
        result = _run(_LowFloatT02(), _FakeEngine(),
                      ea_extra={"detection_timestamp": _at(30.0)})
        assert "cannot start before" not in " ".join(result["notes"])

    def test_no_such_note_when_found_before_the_predecessor_finishes(self):
        result = _run(_LowFloatT02(), ea_extra={"detection_timestamp": _at(10.0)})
        assert "cannot start before" not in " ".join(result["notes"])


# ===========================================================================
# Found after the planned finish
# ===========================================================================

class TestAfterThePlannedFinish:
    """The stub plans' baseline critical path is 200 h."""

    def test_inserted_after_the_last_task_and_flagged(self):
        result = _run(_EndPert(job_slack=0.0), ea_extra={"detection_timestamp": _at(216.0)})
        ip = result["insertion_point"]
        assert ip["starts_after_planned_finish"] is True
        assert (ip["after_task_id"], ip["before_task_id"]) == ("T01", "END")
        assert ip["earliest_start_hours"] == pytest.approx(216.0)
        assert ip["proposed_start"].startswith("2026-04-10T00:00")  # 216 h, not 24 h
        assert "at or after the planned finish (200.0 h, critical-path schedule)" in " ".join(result["notes"])
        _validate(result)

    def test_not_the_most_float_task(self):
        # Before the finish the same plan picks by float; after it, never.
        before = _run(_LowFloatT02(), ea_extra={"detection_timestamp": _at(100.0)})
        after = _run(_LowFloatT02(), ea_extra={"detection_timestamp": _at(240.0)})
        assert before["insertion_point"]["starts_after_planned_finish"] is False
        assert after["insertion_point"]["starts_after_planned_finish"] is True
        # T02 is a sink; T01 is the last task that still has a successor.
        assert after["insertion_point"]["after_task_id"] == "T01"

    def test_stage_e_ignores_the_most_float_task(self):
        pert = _EndPert(job_slack=0.0)
        pert.infoDict[pert.t02]["slack"] = 500.0  # the most-float task
        early = _run(pert, ea_extra={"detection_timestamp": _at(100.0)})
        pert = _EndPert(job_slack=0.0)
        pert.infoDict[pert.t02]["slack"] = 500.0
        late = _run(pert, ea_extra={"detection_timestamp": _at(216.0)})
        assert early["insertion_point"]["after_task_id"] == "T02"
        assert late["insertion_point"]["after_task_id"] == "T01"

    def test_actual_start_after_the_finish_counts_too(self):
        result = _run(_EndPert(job_slack=0.0), ea_extra={"actual_start": _at(205.0)})
        assert result["insertion_point"]["starts_after_planned_finish"] is True

    def test_request_holds_the_job_until_then(self):
        engine = _FakeEngine()
        _run(_EndPert(job_slack=0.0), engine, ea_extra={"detection_timestamp": _at(216.0)})
        ins = engine.requests[0]["insertion"]
        assert (ins["after_task_id"], ins["before_task_id"]) == ("T01", "END")
        assert ins["earliest_start_hours"] == pytest.approx(216.0)

    def test_pre_pass_insertion_point_gets_the_fields(self):
        ctx = MagicMock()
        ctx.to_insertion_point.return_value = {
            "emergent_task_id": "EA::EA1", "after_task_id": "T01", "before_task_id": "END",
            "outage_phase": "maintenance", "proposed_start": None, "proposed_finish": None,
        }
        result = _run(_EndPert(job_slack=0.0), schedule_context=ctx,
                      ea_extra={"detection_timestamp": _at(216.0)})
        assert result["insertion_point"]["earliest_start_hours"] == pytest.approx(216.0)
        assert result["insertion_point"]["starts_after_planned_finish"] is True
        _validate(result)

    def test_pre_pass_determiner_picks_the_last_task(self):
        pert = _EndPert(job_slack=0.0)
        pert.infoDict[pert.t02]["slack"] = 500.0  # the most-float task
        det = InsertionPointDeterminer()
        late = det._find_after_task(pert, {"detection_timestamp": _at(216.0)}, "maintenance")
        early = det._find_after_task(pert, {"detection_timestamp": _at(100.0)}, "maintenance")
        assert late.name == "T01"
        assert early.name == "T02"


# ===========================================================================
# What the distributions actually produce
# ===========================================================================

class TestSampledPercentiles:

    def test_empirical_is_the_weighted_quantile(self):
        sd = {"type": "empirical", "values": [2.0, 4.0, 6.0, 8.0, 10.0],
              "weights": [1, 1, 1, 1, 6]}
        got = eng.sampled_percentiles(sd)
        for key, q in (("p50", 0.5), ("p80", 0.8), ("p90", 0.9)):
            assert got[key] == eng.weighted_quantile(sd["values"], sd["weights"], q)

    def test_three_point_p80_is_its_high_value(self):
        got = eng.sampled_percentiles({"type": "three_point", "low": 4.0, "mid": 6.0,
                                       "high": 10.0})
        assert got == {"p50": 6.0, "p80": 10.0, "p90": 10.0}

    def test_three_point_with_other_probabilities(self):
        got = eng.sampled_percentiles({"type": "three_point", "low": 1.0, "mid": 2.0,
                                       "high": 3.0, "probabilities": [0.6, 0.3, 0.1]})
        assert got == {"p50": 1.0, "p80": 2.0, "p90": 2.0}

    def test_lognormal_through_p50_p80(self):
        got = eng.sampled_percentiles({"type": "lognormal", "p50": 10.0, "p80": 14.0})
        assert got["p50"] == pytest.approx(10.0) and got["p80"] == pytest.approx(14.0)
        sigma = math.log(1.4) / eng.Z80
        assert got["p90"] == pytest.approx(10.0 * math.exp(eng.Z90 * sigma))

    def test_lognormal_median_sigma(self):
        got = eng.sampled_percentiles({"type": "lognormal", "median": 5.0, "sigma": 0.2})
        assert got["p80"] == pytest.approx(5.0 * math.exp(eng.Z80 * 0.2))

    @pytest.mark.parametrize("sd", [
        {"type": "empirical", "values": []},
        {"type": "three_point", "low": 1.0, "mid": 2.0},
        {"type": "lognormal", "median": 5.0},
        {"type": "gamma"},
    ])
    def test_rejects_what_the_sampler_rejects(self, sd):
        with pytest.raises(ValueError):
            eng.sampled_percentiles(sd)

    @pytest.mark.parametrize("sd", [
        # Cumulative weights 0.45 / 0.70 / 0.95: no percentile sits on a step.
        {"type": "empirical", "values": [3.0, 5.0, 9.0, 20.0], "weights": [4.5, 2.5, 2.5, 0.5]},
        {"type": "three_point", "low": 4.0, "mid": 6.0, "high": 10.0},
        {"type": "lognormal", "p50": 8.0, "p80": 11.0},
    ])
    def test_matches_the_draws(self, sd):
        draw = eng.make_sampler(sd, np.random.default_rng(7))
        xs = np.asarray([draw() for _ in range(20000)])
        got = eng.sampled_percentiles(sd)
        for key, q in (("p50", 50), ("p80", 80), ("p90", 90)):
            empirical = float(np.percentile(xs, q, method="inverted_cdf"))
            assert empirical == pytest.approx(got[key], rel=0.03)


class TestStageESampledPercentileFlag:

    def test_three_point_p80_is_flagged(self):
        result = _run()  # three-point 4 / 6 / 10 against Stage D's P80 of 8 h
        de = result["duration_estimate"]
        assert de["sampled_percentiles"] == {"p50": 6.0, "p80": 10.0, "p90": 10.0}
        assert de["sampled_percentiles_differ"] is True
        note = [n for n in result["notes"] if "does not reproduce" in n]
        assert note and "P80 10.0 h against 8.0 h" in note[0]
        assert "P50 6.0 h against" not in note[0] and "P90 10.0 h against" not in note[0]
        _validate(result)

    def test_engine_path_is_checked_too(self):
        result = _run(engine=_FakeEngine())
        assert result["duration_estimate"]["sampled_percentiles_differ"] is True

    def test_matching_distribution_is_not_flagged(self):
        sigma = math.log(8.0 / 6.0) / eng.Z80
        p90 = 6.0 * math.exp(eng.Z90 * sigma)
        result = _run(analogs=_analogs(
            p90_hours=round(p90, 3),
            sampling_distribution={"type": "lognormal", "p50": 6.0, "p80": 8.0}))
        de = result["duration_estimate"]
        assert de["sampled_percentiles_differ"] is False
        assert not [n for n in result["notes"] if "does not reproduce" in n]
        _validate(result)

    def test_small_gaps_are_not_flagged(self):
        result = _run(analogs=_analogs(
            p80_hours=9.8,
            sampling_distribution={"type": "three_point", "low": 4.0, "mid": 6.0,
                                   "high": 10.0}))
        assert result["duration_estimate"]["sampled_percentiles_differ"] is False

    def test_gaps_under_a_tenth_of_an_hour_are_not_flagged(self):
        # 8% off, but only 0.08 h: below the absolute floor.
        result = _run(analogs=_analogs(
            p50_hours=0.5, p80_hours=1.0, p90_hours=1.08,
            sampling_distribution={"type": "three_point", "low": 0.4, "mid": 0.5,
                                   "high": 1.08}))
        assert result["duration_estimate"]["sampled_percentiles"]["p80"] == 1.08
        assert result["duration_estimate"]["sampled_percentiles_differ"] is False

    def test_nothing_sampled_gives_null(self):
        result = _run(analogs=_analogs(p50_hours=None, p80_hours=None, p90_hours=None,
                                       distribution_type="unknown",
                                       sampling_distribution=None))
        de = result["duration_estimate"]
        assert de["sampled_percentiles"] is None and de["sampled_percentiles_differ"] is False
        _validate(result)


# ===========================================================================
# Displaced tasks
# ===========================================================================

class _CrewAct(_Act):
    def __init__(self, name, crews=()):
        super().__init__(name)
        self.required_resources = [{"skill_type": s, "crew_count": n} for s, n in crews]


class _DisplacingPert:
    """START -> A -> B -> C -> END; the inserted job pushes everything after A."""

    def __init__(self, shifted_slack):
        names = {"START": (), "A": (("MECHANIC", 2),), "B": (("ELECTRICIAN", 3),),
                 "C": (("RCT", 2),), "END": ()}
        self.acts = {n: _CrewAct(n, c) for n, c in names.items()}
        self.task_to_activity = dict(self.acts)
        es = {"START": 0.0, "A": 0.0, "B": 10.0, "C": 20.0, "END": 30.0}
        self.infoDict = {self.acts[n]: {"es": v, "ef": v + (10.0 if n in "ABC" else 0.0),
                                        "slack": 0.0} for n, v in es.items()}
        self.shifted_slack = shifted_slack

    def modified(self):
        out = copy.copy(self)
        out.infoDict = {}
        for name, act in self.acts.items():
            base = self.infoDict[act]
            shift = 0.0 if name in ("START", "A") else 5.0
            out.infoDict[act] = {"es": base["es"] + shift, "ef": base["ef"] + shift,
                                 "slack": self.shifted_slack.get(name, 0.0)}
        return out


class TestDisplacedTasks:

    @staticmethod
    def _displaced(slack):
        pert = _DisplacingPert(slack)
        stage = ScheduleImpactAssessor(config=ScheduleImpactConfig(
            baseline_schedule_version="", near_critical_float_threshold_hours=8.0))
        stage._build_modified_pert = lambda *a, **kw: pert.modified()
        net = _ScheduleNetwork(pert=pert, baseline_cp_hours=30.0)
        ip = {"emergent_task_id": "EA::JOB", "after_task_id": "A", "before_task_id": "B"}
        return {t["task_id"]: t for t in stage._identify_displaced_tasks(net, ip, 5.0)}

    def test_milestones_are_never_listed(self):
        got = self._displaced({"B": 0.0, "C": 0.0})
        assert set(got) == {"B", "C"}  # END also shifts by 5 h

    @pytest.mark.parametrize("slack,label", [
        (0.0, "critical"), (0.005, "critical"), (4.0, "near_critical"),
        (8.0, "near_critical"), (8.5, "non_critical"),
    ])
    def test_label_from_the_float_after_insertion(self, slack, label):
        assert self._displaced({"B": slack})["B"]["criticality_label"] == label

    def test_discipline_from_the_crews(self):
        got = self._displaced({})
        assert got["B"]["discipline"] == "electrical"
        assert got["C"]["discipline"] is None  # RCT does not map

    def test_largest_mapped_crew_sets_the_discipline(self):
        act = _CrewAct("X", (("MECHANIC", 2), ("ELECTRICIAN", 5), ("RCT", 9)))
        assert _task_discipline(act) == "electrical"
        assert _task_discipline(_CrewAct("Y", (("welder", 1),))) == "mechanical"
        assert _task_discipline(_Act("Z")) is None

    def test_fields_validate(self):
        got = self._displaced({"B": 0.0, "C": 20.0})
        result = _run()
        result["displaced_tasks"] = [
            {k: v for k, v in t.items()} for t in got.values()
        ]
        _validate(result)


# ===========================================================================
# Contract version in a response
# ===========================================================================

class TestResponseContractVersion:

    @staticmethod
    def _resp(**over):

        return _engine_response(**over)

    def test_other_major_version_is_noted(self):
        warnings = eng.validate_response(self._resp(contract_version="2.0"))
        assert any("contract version 2.0" in w for w in warnings)

    @pytest.mark.parametrize("version", ["1.0", "1.1", "1.7", None])
    def test_same_major_or_absent_is_quiet(self, version):
        resp = self._resp()
        if version is not None:
            resp["contract_version"] = version
        assert not any("contract version" in w for w in eng.validate_response(resp))
