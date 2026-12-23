"""
Stage E places the job on the engine's own schedule, and notes a short working day.

Covers:
    validate_planned_schedule — what an engine's planned schedule must look like
    insertion on the engine's schedule — active task, proposed start and "after
        the planned finish" from the resource-constrained times; fallback to the
        critical-path schedule, with a note, when the schedule is unusable
    working day under 24 h — a note on both the CPM and the engine path
"""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from dackar.outage import schedule_engine as eng

from .test_schedule_engine import _FakeEngine, _Pert
from .test_start_time_and_labels import _at, _run

SCHEMAS = Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"

# The stub plan: T01 0-24 h and T02 24-48 h on the critical path (200 h
# baseline).  With crews, T01 runs 0-40 h and T02 40-90 h (300 h finish).
RC_SCHEDULE = {"finish_hours": 300.0,
               "tasks": {"T01": {"start_hours": 0.0, "finish_hours": 40.0},
                         "T02": {"start_hours": 40.0, "finish_hours": 90.0}}}


class _ScheduleEngine(_FakeEngine):
    def __init__(self, schedule=None, error=None, **kw):
        super().__init__(**kw)
        self.schedule = RC_SCHEDULE if schedule is None else schedule
        self.schedule_error = error
        self.schedule_calls = []

    def planned_schedule(self, outage_id, schedule_version):
        self.schedule_calls.append((outage_id, schedule_version))
        if self.schedule_error:
            raise self.schedule_error
        return self.schedule


def _validate(result):
    schema = json.loads((SCHEMAS / "schedule_impact_assessment.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schema)


# ===========================================================================
# validate_planned_schedule
# ===========================================================================

class TestValidatePlannedSchedule:

    def test_good_schedule(self):
        got = eng.validate_planned_schedule(RC_SCHEDULE)
        assert got == {"finish_hours": 300.0,
                       "tasks": {"T01": (0.0, 40.0), "T02": (40.0, 90.0)}}

    @pytest.mark.parametrize("bad,match", [
        ([], "must be a mapping"),
        ({"finish_hours": 10.0, "tasks": {}}, "non-empty 'tasks'"),
        ({"finish_hours": 10.0}, "non-empty 'tasks'"),
        ({"finish_hours": None, "tasks": {"A": {"start_hours": 0, "finish_hours": 1}}},
         "finish_hours is null"),
        ({"finish_hours": 10.0, "tasks": {"A": [0, 1]}}, "must be a mapping"),
        ({"finish_hours": 10.0, "tasks": {"A": {"finish_hours": 1}}}, "A.start_hours"),
        ({"finish_hours": 10.0, "tasks": {"A": {"start_hours": -1, "finish_hours": 1}}},
         "must be >= 0"),
        ({"finish_hours": 10.0, "tasks": {"A": {"start_hours": 5, "finish_hours": 1}}},
         "before start"),
        ({"finish_hours": 10.0, "tasks": {"A": {"start_hours": 5, "finish_hours": 11}}},
         "after the plan's finish_hours"),
        ({"finish_hours": 10.0, "tasks": {"A": {"start_hours": "0", "finish_hours": 1}}},
         "must be a number"),
    ])
    def test_unusable_schedules_raise(self, bad, match):
        with pytest.raises(ValueError, match=match):
            eng.validate_planned_schedule(bad)

    def test_the_protocol_is_optional(self):
        assert isinstance(_ScheduleEngine(), eng.PlannedScheduleProvider)
        assert not isinstance(_FakeEngine(), eng.PlannedScheduleProvider)
        assert isinstance(_FakeEngine(), eng.ScheduleImpactEngine)


# ===========================================================================
# Insertion on the engine's schedule
# ===========================================================================

class TestInsertionOnTheEnginesSchedule:

    def test_active_task_comes_from_the_engines_schedule(self):
        # At 30 h the critical path is in T02 (24-48 h); with crews T01 is
        # still running (0-40 h).
        cpm = _run(ea_extra={"actual_start": _at(30.0)})
        engine = _ScheduleEngine()
        rc = _run(engine=engine, ea_extra={"actual_start": _at(30.0)})
        assert cpm["insertion_point"]["after_task_id"] == "T02"
        assert cpm["insertion_point"]["schedule_basis"] == "critical_path"
        ip = rc["insertion_point"]
        assert ip["after_task_id"] == "T01" and ip["schedule_basis"] == "resource_constrained"
        assert ip["proposed_start"].startswith("2026-04-02T16:00")  # T01's 40 h finish
        assert ip["planned_finish_hours"] == 300.0
        assert engine.schedule_calls == [("RF-22", "working")]
        assert engine.requests[0]["insertion"]["after_task_id"] == "T01"
        _validate(rc)

    def test_after_the_finish_is_judged_on_the_engines_finish(self):
        # 250 h is past the 200 h critical path but inside the 300 h plan.
        cpm = _run(ea_extra={"detection_timestamp": _at(250.0)})
        rc = _run(engine=_ScheduleEngine(), ea_extra={"detection_timestamp": _at(250.0)})
        late = _run(engine=_ScheduleEngine(), ea_extra={"detection_timestamp": _at(310.0)})
        assert cpm["insertion_point"]["starts_after_planned_finish"] is True
        assert rc["insertion_point"]["starts_after_planned_finish"] is False
        assert late["insertion_point"]["starts_after_planned_finish"] is True
        assert "(300.0 h, resource-constrained schedule)" in " ".join(late["notes"])
        _validate(late)

    def test_end_of_plan_task_uses_the_engines_finishes(self):
        # Make T02 a predecessor of nothing and T01 the last task with a
        # successor on the engine's schedule: T01 finishes last there.
        sched = {"finish_hours": 300.0,
                 "tasks": {"T01": {"start_hours": 0.0, "finish_hours": 290.0},
                           "T02": {"start_hours": 40.0, "finish_hours": 90.0}}}

        class _TwoLeads(_Pert):
            def __init__(self):
                super().__init__()
                self.forwardDict = {self.t01: [self.t02], self.t02: [self.t01]}

        late = _run(_TwoLeads(), _ScheduleEngine(schedule=sched),
                    ea_extra={"detection_timestamp": _at(310.0)})
        cpm_late = _run(_TwoLeads(), ea_extra={"detection_timestamp": _at(310.0)})
        assert late["insertion_point"]["after_task_id"] == "T01"
        assert cpm_late["insertion_point"]["after_task_id"] == "T02"  # ef 48 > 24

    def test_tasks_missing_from_the_engines_schedule_are_not_candidates(self):
        sched = {"finish_hours": 300.0,
                 "tasks": {"T01": {"start_hours": 0.0, "finish_hours": 40.0}}}
        rc = _run(engine=_ScheduleEngine(schedule=sched), ea_extra={"actual_start": _at(45.0)})
        # T02 is unknown to the engine, and no known task runs at 45 h: the
        # most-float fallback picks among all tasks as before.
        assert rc["insertion_point"]["schedule_basis"] == "resource_constrained"
        assert rc["insertion_point"]["after_task_id"] in ("T01", "T02")

    @pytest.mark.parametrize("engine,match", [
        (_ScheduleEngine(error=RuntimeError("no plan")), "no plan"),
        (_ScheduleEngine(schedule={"finish_hours": 1.0, "tasks": {}}), "non-empty 'tasks'"),
    ])
    def test_an_unusable_schedule_falls_back_with_a_note(self, engine, match):
        out = _run(engine=engine, ea_extra={"actual_start": _at(30.0)})
        assert out["insertion_point"]["schedule_basis"] == "critical_path"
        assert out["insertion_point"]["after_task_id"] == "T02"
        notes = [n for n in out["notes"] if "planned schedule could not be used" in n]
        assert notes and match in notes[0]
        _validate(out)

    def test_an_engine_without_the_method_is_not_asked(self):
        out = _run(engine=_FakeEngine(), ea_extra={"actual_start": _at(30.0)})
        assert out["insertion_point"]["schedule_basis"] == "critical_path"
        assert not [n for n in out["notes"] if "planned schedule" in n]

    def test_a_disabled_engine_is_not_asked(self):
        engine = _ScheduleEngine()
        out = _run(engine=engine, use_schedule_engine=False,
                   ea_extra={"actual_start": _at(30.0)})
        assert engine.schedule_calls == []
        assert out["insertion_point"]["schedule_basis"] == "critical_path"


# ===========================================================================
# Working day under 24 h
# ===========================================================================

class _ShiftPert(_Pert):
    def __init__(self, day):
        super().__init__()
        self.working_hours_per_day = day


class TestWorkingDay:

    def test_cpm_path_notes_the_shift(self):
        out = _run(_ShiftPert(12))
        notes = [n for n in out["notes"] if "works 12 h a day" in n]
        assert notes and "understate" in notes[0]

    def test_engine_path_names_both_baselines(self):
        out = _run(_ShiftPert(10), _FakeEngine())
        notes = [n for n in out["notes"] if "works 10 h a day" in n]
        assert notes and "different time bases" in notes[0]
        assert "(300.0 h)" in notes[0] and "(200.0 h)" in notes[0]

    def test_full_or_unset_day_is_quiet(self):
        for pert in (_ShiftPert(24), _Pert()):  # _Pert has no working day set
            out = _run(pert)
            assert not [n for n in out["notes"] if "h a day" in n]
