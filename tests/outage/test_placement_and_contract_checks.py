"""
Stage E: placement by the earliest start, the engine's planned schedule, and the
stricter contract checks.

Covers:
    placement           — a job with only a detection time goes after a task
                          running when it was found (the most-float one; the
                          least-float one once work has started), or the last
                          finished one, on the engine's times when it gives
                          them; the proposed
                          start is never before the earliest start; the float
                          reported to Stage F is reduced by the wait
    planned schedule    — tasks it leaves out are never chosen; no matching ids,
                          int keys and a short finish get notes; with the
                          pre-pass, Stage E still uses it; after an engine
                          failure the point is chosen again on the critical path
    contract checks     — null percentiles need enough incomplete samples;
                          ``contract_version`` must be "<major>.<minor>"; no
                          "fewer samples" warning when nothing was to be sampled
    sampling            — a known spread (P90, or mean and std) is kept when the
                          distribution is rebuilt; NaN percentiles are ignored;
                          ``sampled_percentiles`` rejects unusable values
    displaced tasks     — zero-duration milestones are never listed

``_CpmNet`` is a small real critical-path network (forward and backward
passes), so float and placement are computed, not hard-coded.
"""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jsonschema
import pytest

from dackar.outage import schedule_engine as eng
from dackar.outage.stages.insertion_point_determiner import InsertionPointDeterminer
from dackar.outage.stages.stage_e_schedule import (
    ScheduleImpactAssessor,
    ScheduleImpactConfig,
    _ScheduleNetwork,
)

from .test_schedule_engine import _FakeEngine, _Pert, _engine_response
from .test_start_time_and_labels import _analogs, _at, _run

SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"


def _validate(result):
    schema = json.loads((SCHEMAS / "schedule_impact_assessment.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schema)


# ===========================================================================
# A small real CPM network
# ===========================================================================

class _Task:
    def __init__(self, name, duration):
        self.name = name
        self.description = name
        self.duration = float(duration)

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, _Task) and self.name == other.name


class _CpmNet:
    """Finish-to-start network with START and END, computed by forward and backward passes.

    Default plan (hours)::

        START -> A (0-100) -> B (100-200) -> END        critical, 200 h
        START -> C (0-50)  -> D (50-80)   -> END        120 h of float
        B -> MS (zero-duration milestone at 200 h) -> END
    """

    def __init__(self, durations=None, edges=None):
        durations = durations or {"START": 0, "A": 100, "B": 100, "C": 50, "D": 30,
                                  "MS": 0, "END": 0}
        edges = edges or [("START", "A"), ("A", "B"), ("B", "END"), ("START", "C"),
                          ("C", "D"), ("D", "END"), ("B", "MS"), ("MS", "END")]
        self.task_to_activity = {n: _Task(n, d) for n, d in durations.items()}
        self.forwardDict = {a: [] for a in self.task_to_activity.values()}
        self.backwardDict = {a: [] for a in self.task_to_activity.values()}
        for u, v in edges:
            self._link(u, v)
        self.startTime = datetime(2026, 4, 1, tzinfo=timezone.utc)
        self.infoDict = {}
        self.generateInfo()

    def _link(self, u, v):
        a, b = self.task_to_activity[u], self.task_to_activity[v]
        self.forwardDict[a].append(b)
        self.backwardDict[b].append(a)

    def _order(self):
        seen, out = set(), []

        def visit(a):
            if a in seen:
                return
            seen.add(a)
            for p in self.backwardDict[a]:
                visit(p)
            out.append(a)
        for a in self.task_to_activity.values():
            visit(a)
        return out

    def generateInfo(self):
        order = self._order()
        es, ef = {}, {}
        for a in order:
            es[a] = max((ef[p] for p in self.backwardDict[a]), default=0.0)
            ef[a] = es[a] + a.duration
        finish = max(ef.values())
        ls, lf = {}, {}
        for a in reversed(order):
            lf[a] = min((ls[s] for s in self.forwardDict[a]), default=finish)
            ls[a] = lf[a] - a.duration
        self.infoDict = {a: {"es": es[a], "ef": ef[a], "ls": ls[a], "lf": lf[a],
                             "slack": ls[a] - es[a], "duration": a.duration} for a in order}

    def resetInfo(self):
        self.infoDict = {}

    def getProjectDuration(self):
        return max(d["ef"] for d in self.infoDict.values())

    def clone_for_analysis(self):
        return copy.deepcopy(self)

    def insert_task(self, task_dict, after_task_id=None, before_task_id=None):
        job = _Task(task_dict["task_id"], task_dict["duration"])
        self.task_to_activity[job.name] = job
        self.forwardDict[job], self.backwardDict[job] = [], []
        if after_task_id and before_task_id:
            a, b = self.task_to_activity[after_task_id], self.task_to_activity[before_task_id]
            if b in self.forwardDict[a]:
                self.forwardDict[a].remove(b)
                self.backwardDict[b].remove(a)
        if after_task_id:
            self._link(after_task_id, job.name)
        if before_task_id:
            self._link(job.name, before_task_id)

    def set_durations(self, durations):
        for name, hours in durations.items():
            self.task_to_activity[name].duration = float(hours)


def _stage(pert, engine=None, **cfg):
    builder = MagicMock()
    builder.build.return_value = pert
    cfg.setdefault("monte_carlo_runs", 20)
    return ScheduleImpactAssessor(
        config=ScheduleImpactConfig(baseline_schedule_version="", random_seed=5, **cfg),
        schedule_loader=lambda *a, **kw: MagicMock(outage_config={"version_id": "V1"}),
        schedule_graph_builder=builder,
        schedule_engine=engine,
    )


def _assess_net(pert, engine=None, *, ea_extra=None, schedule_context=None, **cfg):
    ea = {"activity_id": "EA1", "outage_id": "RF-22", "planned_duration_hours": 6.0,
          "outage_phase": "maintenance", "discipline": "mechanical", "crew_size": 2,
          "raw_description": "Repack valve", **(ea_extra or {})}
    return _stage(pert, engine, **cfg).assess(
        ea, {"outage_phase": "maintenance", "execution_mode_flags": {}}, _analogs(),
        {"run_id": "R1", "started_at": "2026-04-01T00:00:00Z"},
        schedule_context=schedule_context)


class _PlanEngine(_FakeEngine):
    """Engine with a planned schedule (and optionally a failing assessment)."""

    def __init__(self, schedule, **kw):
        super().__init__(**kw)
        self.schedule = schedule

    def planned_schedule(self, outage_id, schedule_version):
        return self.schedule


def _times(**tasks):
    return {name: {"start_hours": s, "finish_hours": f} for name, (s, f) in tasks.items()}


# ===========================================================================
# Placement by the earliest start
# ===========================================================================

class TestPlacementByDetectionTime:

    def test_detection_time_alone_places_the_job_in_the_running_task(self):
        # Found at 150 h with no actual start: B is running (100-200 h).  The
        # most-float rule would have chosen C or D, finished long before.
        result = _assess_net(_CpmNet(), ea_extra={"detection_timestamp": _at(150.0)})
        ip = result["insertion_point"]
        assert ip["after_task_id"] == "B" and ip["before_task_id"] == "END"
        assert ip["proposed_start"].startswith("2026-04-09T08:00")  # B's 200 h finish
        _validate(result)

    def test_which_running_task_depends_on_whether_work_has_started(self):
        # At 60 h A (0-100 h, critical) and D (50-80 h, 120 h float) both run.
        # Found then: nothing ties the job to A, so it goes where it disturbs
        # least (D).  Started then: it is part of the critical work (A).
        found = _assess_net(_CpmNet(), ea_extra={"detection_timestamp": _at(60.0)})
        started = _assess_net(_CpmNet(), ea_extra={"actual_start": _at(60.0)})
        assert found["insertion_point"]["after_task_id"] == "D"
        assert started["insertion_point"]["after_task_id"] == "A"
        net = _CpmNet()
        ctx = InsertionPointDeterminer(
            schedule_loader=lambda *a, **kw: MagicMock(),
            schedule_graph_builder=MagicMock(build=MagicMock(return_value=net)),
        ).determine({"activity_id": "EA1", "outage_id": "RF-22",
                     "detection_timestamp": _at(60.0)}, {"outage_phase": "maintenance"})
        assert ctx.after_task_id == "D"

    def test_gap_falls_back_to_the_last_finished_task(self):
        # On this engine schedule nothing runs from 50 h to 70 h (A is left
        # out): found at 60 h, the job follows C, the last task finished.
        net = _CpmNet()
        rc = eng.validate_planned_schedule({"finish_hours": 200.0, "tasks": _times(
            START=(0, 0), C=(0, 50), D=(70, 100), B=(100, 200), MS=(200, 200),
            END=(200, 200))})
        point = _stage(net)._determine_insertion_point(
            {"activity_id": "EA1", "detection_timestamp": _at(60.0)},
            {"outage_phase": "maintenance"},
            _ScheduleNetwork(pert=net, baseline_cp_hours=200.0), rc_schedule=rc)
        assert point["after_task_id"] == "C"          # finished at 50 h
        assert point["proposed_start"].startswith("2026-04-03T12:00")  # 60 h, not 50 h

    def test_the_engines_times_place_a_detection_only_job(self):
        # On the engine's schedule B runs 140-260 h; at 150 h it is running.
        rc = {"finish_hours": 260.0, "tasks": _times(
            START=(0, 0), A=(0, 140), B=(140, 260), C=(0, 60), D=(60, 100),
            MS=(260, 260), END=(260, 260))}
        engine = _PlanEngine(rc)
        result = _assess_net(_CpmNet(), engine, ea_extra={"detection_timestamp": _at(150.0)})
        ip = result["insertion_point"]
        assert ip["schedule_basis"] == "resource_constrained" and ip["after_task_id"] == "B"
        assert engine.requests[0]["insertion"]["after_task_id"] == "B"
        assert engine.requests[0]["insertion"]["earliest_start_hours"] == 150.0
        _validate(result)

    def test_the_pre_pass_places_a_detection_only_job_the_same_way(self):
        net = _CpmNet()
        ctx = InsertionPointDeterminer(
            schedule_loader=lambda *a, **kw: MagicMock(),
            schedule_graph_builder=MagicMock(build=MagicMock(return_value=net)),
        ).determine({"activity_id": "EA1", "outage_id": "RF-22",
                     "detection_timestamp": _at(150.0)}, {"outage_phase": "maintenance"})
        assert ctx.after_task_id == "B"
        assert ctx.proposed_start.startswith("2026-04-09T08:00")

    def test_the_pre_pass_proposed_start_is_never_before_detection(self):
        net = _CpmNet()
        ctx = InsertionPointDeterminer(
            schedule_loader=lambda *a, **kw: MagicMock(),
            schedule_graph_builder=MagicMock(build=MagicMock(return_value=net)),
        ).determine({"activity_id": "EA1", "outage_id": "RF-22",
                     "detection_timestamp": _at(240.0)}, {"outage_phase": "maintenance"})
        # After the 200 h finish: the plan's last task, starting at 240 h.
        assert ctx.proposed_start.startswith("2026-04-11T00:00")

    def test_stage_e_clamps_a_pre_pass_point_to_the_earliest_start(self):
        # A pre-pass point whose predecessor finished before the job was found.
        ctx = SimpleNamespace(
            after_task_id="C", insertion_on_cp=False,
            to_insertion_point=lambda: {
                "emergent_task_id": "EA::EA1", "after_task_id": "C", "before_task_id": "D",
                "outage_phase": "maintenance", "proposed_start": _at(50.0),
                "proposed_finish": _at(56.0)})
        result = _assess_net(_CpmNet(), ea_extra={"detection_timestamp": _at(70.0)},
                             schedule_context=ctx)
        ip = result["insertion_point"]
        assert ip["after_task_id"] == "C"
        assert ip["proposed_start"].startswith("2026-04-03T22:00")   # 70 h
        assert ip["proposed_finish"].startswith("2026-04-04T04:00")  # moved with it
        _validate(result)


# ===========================================================================
# Float on a real network, and the wait for the earliest start
# ===========================================================================

class TestFloatOnARealNetwork:

    @staticmethod
    def _float(net, earliest=None, after="D", before="END", hours=10.0):
        stage = _stage(net)
        ip = {"emergent_task_id": "EA::JOB", "after_task_id": after,
              "before_task_id": before, "earliest_start_hours": earliest}
        return stage._compute_float_analysis(
            _ScheduleNetwork(pert=net, baseline_cp_hours=net.getProjectDuration()), ip, hours)

    def test_remaining_float_is_the_jobs_own_on_a_computed_network(self):
        # A 10 h job after D (80 h) before END (200 h): 110 h left on its path,
        # although END's own slack is 0.
        fa = self._float(_CpmNet())
        assert fa["remaining_float_after"] == pytest.approx(110.0)
        assert fa["available_float_before"] == pytest.approx(120.0)
        assert fa["criticality_label"] == "non_critical"
        assert "earliest_start_wait_hours" not in fa

    def test_the_wait_for_the_earliest_start_comes_off_both_floats(self):
        # Found at 150 h: the job waits 70 h after D finishes, so only 40 h of
        # its 110 h remain (the reviewer's "216 h of float" case).
        fa = self._float(_CpmNet(), earliest=150.0)
        assert fa["earliest_start_wait_hours"] == pytest.approx(70.0)
        assert fa["remaining_float_after"] == pytest.approx(40.0)
        assert fa["available_float_before"] == pytest.approx(50.0)

    def test_a_wait_past_the_float_is_critical(self):
        fa = self._float(_CpmNet(), earliest=195.0)
        assert fa["remaining_float_after"] == pytest.approx(-5.0)
        assert fa["criticality_label"] == "critical" and fa["is_critical_path_impact"] is True

    def test_no_wait_when_the_predecessor_finishes_after_the_earliest_start(self):
        fa = self._float(_CpmNet(), earliest=60.0)
        assert fa["remaining_float_after"] == pytest.approx(110.0)
        assert "earliest_start_wait_hours" not in fa


# ===========================================================================
# The engine's planned schedule
# ===========================================================================

class TestPartialAndUnusablePlannedSchedules:

    def test_a_task_left_out_of_the_schedule_is_never_chosen(self):
        # No time known: the most-float rule would pick C, which the engine
        # left out of its schedule.  Before, Stage E then raised KeyError.
        rc = {"finish_hours": 260.0, "tasks": _times(
            START=(0, 0), A=(0, 140), B=(140, 260), D=(60, 100), MS=(260, 260),
            END=(260, 260))}
        result = _assess_net(_CpmNet(), _PlanEngine(rc))
        ip = result["insertion_point"]
        assert ip["schedule_basis"] == "resource_constrained"
        assert ip["after_task_id"] != "C" and ip["after_task_id"] in rc["tasks"]
        _validate(result)

    def test_no_matching_task_id_falls_back_with_a_note(self):
        rc = {"finish_hours": 300.0, "tasks": _times(X1=(0, 10), X2=(10, 20))}
        result = _run(engine=_PlanEngine(rc))
        assert result["insertion_point"]["schedule_basis"] == "critical_path"
        assert any("None of the 2 task ids" in n for n in result["notes"])
        _validate(result)

    def test_integer_task_ids_are_rejected_with_a_note(self):
        rc = {"finish_hours": 300.0, "tasks": {1: {"start_hours": 0, "finish_hours": 10}}}
        with pytest.raises(ValueError, match="must be strings"):
            eng.validate_planned_schedule(rc)
        result = _run(engine=_PlanEngine(rc))
        assert result["insertion_point"]["schedule_basis"] == "critical_path"
        assert any("planned schedule could not be used" in n for n in result["notes"])

    def test_a_planned_finish_before_the_critical_path_is_noted(self):
        rc = {"finish_hours": 100.0, "tasks": _times(T01=(0, 40), T02=(40, 90))}
        result = _run(engine=_PlanEngine(rc))
        assert result["insertion_point"]["schedule_basis"] == "resource_constrained"
        assert any("planned finish (100.0 h) is before the critical-path finish (200.0 h)"
                   in n for n in result["notes"])

    def test_the_pre_pass_point_is_kept_and_the_engines_choice_noted(self):
        # The pre-pass chose T02 on the critical path (callers use it to fix
        # the point); on the engine's schedule (T01 runs 0-40 h) the job found
        # at 30 h would follow T01, and a note says so.
        ctx = SimpleNamespace(
            after_task_id="T02", insertion_on_cp=False,
            to_insertion_point=lambda: {
                "emergent_task_id": "EA::EA1", "after_task_id": "T02", "before_task_id": None,
                "outage_phase": "maintenance", "proposed_start": _at(48.0),
                "proposed_finish": _at(57.0)})
        rc = {"finish_hours": 300.0, "tasks": _times(T01=(0, 40), T02=(40, 90))}
        result = _run(engine=_PlanEngine(rc), schedule_context=ctx,
                      ea_extra={"actual_start": _at(30.0)})
        ip = result["insertion_point"]
        assert ip["schedule_basis"] == "critical_path" and ip["after_task_id"] == "T02"
        assert any("pre-pass determiner's (after T02" in n and "would go after T01" in n
                   for n in result["notes"])
        same = {"finish_hours": 300.0, "tasks": _times(T01=(0, 20), T02=(20, 90))}
        quiet = _run(engine=_PlanEngine(same), schedule_context=ctx,
                     ea_extra={"actual_start": _at(30.0)})
        assert not any("pre-pass determiner's" in n for n in quiet["notes"])
        _validate(result)

    def test_after_an_engine_failure_the_point_is_chosen_on_the_critical_path(self):
        # Found at 250 h: inside the engine's 300 h plan, but after the 200 h
        # critical path the fallback figures use.
        rc = {"finish_hours": 300.0, "tasks": _times(T01=(0, 40), T02=(40, 90))}
        engine = _PlanEngine(rc, error=RuntimeError("boom"))
        result = _run(engine=engine, ea_extra={"detection_timestamp": _at(250.0)})
        assert engine.requests[0]["insertion"]["earliest_start_hours"] == 250.0
        ip = result["insertion_point"]
        assert result["provenance"]["schedule_engine_status"] == "failed"
        assert ip["schedule_basis"] == "critical_path"
        assert ip["starts_after_planned_finish"] is True
        assert ip["planned_finish_hours"] == 200.0
        assert any("chosen again on the critical-path schedule" in n for n in result["notes"])
        _validate(result)

    def test_no_re_placement_when_the_engine_succeeds(self):
        rc = {"finish_hours": 300.0, "tasks": _times(T01=(0, 40), T02=(40, 90))}
        result = _run(engine=_PlanEngine(rc), ea_extra={"detection_timestamp": _at(250.0)})
        assert result["insertion_point"]["schedule_basis"] == "resource_constrained"
        assert result["insertion_point"]["starts_after_planned_finish"] is False
        assert not any("chosen again" in n for n in result["notes"])


# ===========================================================================
# Contract checks
# ===========================================================================

class TestNullPercentilesNeedIncompleteSamples:

    @pytest.mark.parametrize("finish, n_incomplete", [
        ({"p50": 300.0, "p80": 310.0, "p90": None}, 0),
        ({"p50": None, "p80": None, "p90": None}, 0),
        ({"p50": 300.0, "p80": None, "p90": None}, 30),    # P80 needs 40 of 200
        ({"p50": None, "p80": None, "p90": None}, 60),     # P50 needs 100 of 200
    ])
    def test_rejected(self, finish, n_incomplete):
        with pytest.raises(ValueError, match="too few to reach it"):
            eng.validate_response(_engine_response(finish_hours=finish,
                                                   n_incomplete=n_incomplete))

    @pytest.mark.parametrize("finish, n_incomplete", [
        ({"p50": 300.0, "p80": 310.0, "p90": None}, 20),
        ({"p50": 300.0, "p80": None, "p90": None}, 40),
        ({"p50": None, "p80": None, "p90": None}, 100),
    ])
    def test_accepted(self, finish, n_incomplete):
        eng.validate_response(_engine_response(finish_hours=finish, n_incomplete=n_incomplete))

    def test_one_sample_that_could_not_finish(self):
        eng.validate_response(_engine_response(
            finish_hours={"p50": None, "p80": None, "p90": None}, n_samples=1, n_incomplete=1))

    def test_stage_e_falls_back_on_a_null_p90_with_nothing_incomplete(self):
        resp = _engine_response(finish_hours={"p50": 300.0, "p80": 310.0, "p90": None})
        result = _run(engine=_FakeEngine(resp))
        assert result["provenance"]["schedule_engine_status"] == "failed"
        assert result["cp_impact"]["method"] != "resource_constrained_monte_carlo"
        _validate(result)


class TestContractVersionFormat:

    @pytest.mark.parametrize("version", ["", "v1", "1", "1.2.3", " 1.2", 1.2, 2, ["1"]])
    def test_malformed_versions_are_rejected(self, version):
        with pytest.raises(ValueError, match="contract_version"):
            eng.validate_response(_engine_response(contract_version=version))

    def test_same_major_version_passes_quietly(self):
        assert eng.validate_response(_engine_response(contract_version="1.9")) == []

    def test_other_major_version_is_noted(self):
        (w,) = eng.validate_response(_engine_response(contract_version="2.0"))
        assert "contract version 2.0" in w

    def test_the_request_example_shows_the_current_version(self):
        assert f'"contract_version": "{eng.CONTRACT_VERSION}"' in eng.__doc__


class TestFewerSamplesWarning:

    def test_no_warning_when_the_request_had_no_distribution(self):
        # P50 of 0 h: nothing to sample, so the engine runs the job once.
        engine = _FakeEngine(_engine_response(n_samples=1))
        result = _run(engine=engine, analogs={"duration_distribution": {
            "p50_hours": 0.0, "distribution_type": "empirical",
            "confidence_tier": "sme_informed"}})
        assert engine.requests[0]["emergent_task"]["duration_distribution"] is None
        assert not any("fewer than" in n for n in result["notes"])

    def test_warning_kept_when_a_distribution_was_sent(self):
        result = _run(engine=_FakeEngine(_engine_response(n_samples=1)))
        assert any("fewer than" in n for n in result["notes"])


# ===========================================================================
# Sampling
# ===========================================================================

class TestRebuiltDistributionsKeepTheSpread:

    def test_p50_and_p90_give_a_lognormal_through_both(self):
        sd = eng.sampling_distribution_from_percentiles({"p50_hours": 6.0, "p90_hours": 12.0})
        assert sd["type"] == "lognormal" and sd["source"].endswith(":p50_p90")
        got = eng.sampled_percentiles(sd)
        assert got["p50"] == pytest.approx(6.0) and got["p90"] == pytest.approx(12.0)

    def test_mean_and_std_give_a_lognormal_with_them(self):
        sd = eng.sampling_distribution_from_percentiles(
            {"p50_hours": 6.0, "mean_hours": 9.0, "std_hours": 3.0})
        assert sd["type"] == "lognormal" and sd["source"].endswith(":mean_std")
        mean = sd["median"] * math.exp(sd["sigma"] ** 2 / 2)
        assert mean == pytest.approx(9.0)

    def test_p80_still_wins(self):
        sd = eng.sampling_distribution_from_percentiles(
            {"p50_hours": 6.0, "p80_hours": 8.0, "p90_hours": 12.0})
        assert sd == {"type": "lognormal", "p50": 6.0, "p80": 8.0,
                      "source": "stage_d_percentiles:unknown"}

    def test_no_spread_is_still_a_point(self):
        sd = eng.sampling_distribution_from_percentiles({"p50_hours": 6.0, "p90_hours": 6.0})
        assert sd["type"] == "three_point" and sd["low"] == sd["mid"] == sd["high"] == 6.0

    def test_stage_e_names_what_it_sampled(self):
        result = _run(analogs={"duration_distribution": {
            "p50_hours": 6.0, "p90_hours": 12.0, "distribution_type": "lognormal",
            "confidence_tier": "sme_informed"}})
        assert "lognormal through Stage D's P50 and P90" in result["notes"][0]
        assert result["duration_estimate"]["sampled_percentiles"]["p90"] == pytest.approx(12.0)
        _validate(result)


class TestNonFinitePercentiles:

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
    def test_unusable_reported_percentiles_are_ignored(self, bad):
        sd = eng.sampling_distribution_from_analogs([4.0, 5.0, 9.0], None, p50=bad, p90=bad)
        assert all(math.isfinite(sd[k]) and sd[k] > 0 for k in ("low", "mid", "high"))
        assert sd["mid"] == 5.0 and sd["high"] == 9.0

    @pytest.mark.parametrize("values", [[1.0, float("nan")], [1.0, -2.0], [float("inf")]])
    def test_sampled_percentiles_rejects_unusable_empirical_values(self, values):
        with pytest.raises(ValueError, match="finite"):
            eng.sampled_percentiles({"type": "empirical", "values": values})


# ===========================================================================
# The pre-pass uses Stage E's planned finish
# ===========================================================================

class TestPrePassPlannedFinish:

    def test_pre_pass_and_stage_e_agree_on_after_the_finish(self):
        # The stub plan's tasks end at 48 h but its critical path is 200 h.
        # Found at 100 h: not after the finish, for both.
        pert = _Pert()
        ctx = InsertionPointDeterminer(
            schedule_loader=lambda *a, **kw: MagicMock(),
            schedule_graph_builder=MagicMock(build=MagicMock(return_value=pert)),
        ).determine({"activity_id": "EA1", "outage_id": "RF-22",
                     "detection_timestamp": _at(100.0)}, {"outage_phase": "maintenance"})
        assert ctx.after_task_id == "T02"     # last finished, not the end-of-plan task
        result = _run(_Pert(), schedule_context=ctx,
                      ea_extra={"detection_timestamp": _at(100.0)})
        assert result["insertion_point"]["starts_after_planned_finish"] is False


# ===========================================================================
# Displaced tasks
# ===========================================================================

class TestMilestonesAreNotDisplaced:

    def test_zero_duration_tasks_are_left_out(self):
        # A 20 h job after A delays B and the MS milestone; only B is listed.
        net = _CpmNet()
        stage = _stage(net)
        ip = {"emergent_task_id": "EA::JOB", "after_task_id": "A", "before_task_id": "B"}
        displaced = stage._identify_displaced_tasks(
            _ScheduleNetwork(pert=net, baseline_cp_hours=200.0), ip, 20.0)
        assert [d["task_id"] for d in displaced] == ["B"]
