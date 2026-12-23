"""
Millbrook Unit 2 test case: loaders and RF-22 execution scenarios.

One synthetic plant feeds both outage pipelines:

- **Planning** (``unexpected_act_workflow_2/pipeline.py``):
  ``load_planning_dataset()`` returns the dataset in the form
  ``run_pipeline(dataset=...)`` takes (22 components, training outages RF-17
  to RF-21, RF-22 holdout).
- **Execution** (the Stage A-G stages used by
  ``unexpected_act_workflow_1/demo_scenarios.py``): ``run_scenario(name)``
  runs one of three RF-22 emergent-work scenarios.  The knowledge-graph
  timeline (Stage B) is the component's CR and WO history from the dataset,
  and the analogs (Stage D) are the training-outage emergent jobs on
  components of the same family and task family (``analog_pool``).

  As in ``unexpected_act_workflow_1``, Stage D runs without a similarity
  engine, so it keeps the analogs it is given with a placeholder score.
  Ranking a whole-plant pool by similarity needs the NLP stack (spaCy,
  WordNet or embeddings) for the intake classification and the scorers, and
  would make the pinned results depend on the environment; the analog
  selection is therefore the explicit family rule above.

Stage E (schedule impact) is computed here on the RF-22 schedule
(``rf22_schedule.json``) with an unconstrained critical-path calculation: the
emergent job, with Stage D's p80 duration, is inserted after its insertion
activity and the project duration is recomputed.  This is the plain CPM
baseline; the resource-constrained Monte Carlo through the LOGOS adapter
(platform plan items 1.2a / 1.3a) will replace it.

Scenarios (RF-22, all synthetic):

- ``RCP1_SEAL_LEAK``: RCP-1 seal leakage found at the RCS leak check before
  restart (after T11, Tech Spec 3.4.13), on the critical path.
- ``SNUBBER_SCOPE``: snubber functional-test failure expands the test scope
  (after T28), off the critical path.
- ``AFW_DRAIN_VALVE``: packing leak on an AFW drain valve that is not in the
  component list (after T56): no history and no analogs.

Each scenario is the RF-22 ground-truth record for its component: the
detection time and the insertion activity (``logos_anchor_task``) come from
the dataset, so the planning holdout and the execution scenarios describe the
same events.
"""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
DATASET_FILE = HERE / "millbrook_u2_dataset.json"
SCHEDULE_FILE = HERE / "rf22_schedule.json"
_WORKFLOW_1 = HERE.parent / "unexpected_act_workflow_1"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(_WORKFLOW_1) not in sys.path:
    sys.path.insert(0, str(_WORKFLOW_1))

from generate_dataset import cpm, insert_job_after  # noqa: E402

from dackar.outage.stages.stage_a_intake import ActivityIntakeProcessor  # noqa: E402
from dackar.outage.stages.stage_b_kg_timeline import KGTimelineBuilder  # noqa: E402
from dackar.outage.stages.stage_c_temporal_chain import (  # noqa: E402
    TemporalChainScorer, not_assessed_chain)
from dackar.outage.stages.stage_d_analogs import (  # noqa: E402
    HistoricalAnalogRetriever,
    _DictActivityCase,
)
from dackar.outage.stages.stage_f_options import InsertionOptionGenerator  # noqa: E402
from dackar.outage.stages.stage_g_recommendation import RecommendationSynthesizer  # noqa: E402
from demo_scenarios import _StubKGDriver, _StubRetrievalIndex  # noqa: E402

JsonDict = Dict[str, Any]

_DISCIPLINE = {"MECH": "mechanical", "ELEC": "electrical", "I&C": "instrumentation"}
# Stage E's duration-tier scores (stage_e_schedule._CONFIDENCE_SCORE).
_TIER_SCORE = {"data_supported": 0.9, "sme_informed": 0.6, "low_confidence": 0.3}
NEAR_CRITICAL_FLOAT_HOURS = 8.0  # ScheduleImpactConfig.near_critical_float_threshold_hours


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _dataset() -> JsonDict:
    """The committed dataset, read once (callers must not modify it)."""
    return json.loads(DATASET_FILE.read_text(encoding="utf-8"))


def load_dataset() -> JsonDict:
    """The full generated dataset (a fresh copy)."""
    return copy.deepcopy(_dataset())


def load_rf22_schedule() -> JsonDict:
    """The RF-22 outage schedule (the LOGOS 68-activity outage example)."""
    return json.loads(SCHEDULE_FILE.read_text(encoding="utf-8"))


def load_planning_dataset() -> JsonDict:
    """The dataset in the form ``pipeline.run_pipeline(dataset=...)`` takes."""
    d = load_dataset()
    m = d["metadata"]
    return {
        "components": d["components"],
        "condition_reports": d["condition_reports"],
        "work_orders": d["work_orders"],
        "activities": d["activities"],
        "schedule": d["schedule"],
        "ground_truth": d["rf22_ground_truth"],
        "training_outages": m["training_outages"],
        "cycle_order": m["cycle_order"],
        "holdout_outage": m["holdout_outage"],
        "sme_override_ids": set(m["sme_override_ids"]),
        "plant": m["plant"],
        "narratives": False,
    }


# ---------------------------------------------------------------------------
# Execution scenarios
# ---------------------------------------------------------------------------

def _ground_truth(component_id: str) -> JsonDict:
    """The RF-22 ground-truth record for *component_id* (KeyError if none)."""
    for g in _dataset()["rf22_ground_truth"]:
        if g["component_id"] == component_id:
            return g
    raise KeyError(component_id)


SCENARIO_SPECS: Dict[str, JsonDict] = {
    "RCP1_SEAL_LEAK": dict(
        component_id="2RCS-P-001A",
        system_id="RCS",
        raw_description=(
            "RCP-1 (2RCS-P-001A) mechanical seal leaking approximately 2 GPM. "
            "TS 3.4.13 entry required. "
            "Hold point placed on the seal work order pending operability determination. "
            "Seal replacement estimated 48 hours. "
            "Identified during the RCS leak check before restart."
        ),
        planned_duration_hours=48.0,
        safety_classification="safety_related",
    ),
    "SNUBBER_SCOPE": dict(
        component_id="2RCS-S-014A",
        system_id="RCS",
        raw_description=(
            "During snubber functional testing on RCS loop piping snubber group 14 "
            "(2RCS-S-014A), a test failure means two additional snubbers require "
            "functional testing. Scope addition to the snubber test sample. "
            "Additional work estimated 8 hours."
        ),
        planned_duration_hours=8.0,
        safety_classification="non_safety_related",
    ),
    "AFW_DRAIN_VALVE": dict(
        component_id="2AFW-V-033A",
        system_id="AFW",
        raw_description=(
            "Packing leak noted on the AFW pump A discharge drain valve 2AFW-V-033A "
            "during walkdown. Repack valve. No prior work history on this valve. "
            "Estimated 4 hours."
        ),
        planned_duration_hours=4.0,
        safety_classification="non_safety_related",
    ),
}


def _component(component_id: str) -> Optional[JsonDict]:
    """The component record, or None for a component not in the list."""
    for c in _dataset()["components"]:
        if c["component_id"] == component_id:
            return c
    return None


def _kg_driver(component_id: str, system_id: str) -> _StubKGDriver:
    """Stage B fixture: the component's CR, PM and CM history from the dataset."""
    d = _dataset()
    comp = _component(component_id)
    cr_events = [
        {
            "id": cr["cr_id"],
            "description": cr["description_raw"],
            "initiated_date": f"{cr['created_date']}T08:00:00",
            "source_system": "maximo",
            "outage_id": cr["outage_cycle"].replace(" prep", ""),
        }
        for cr in d["condition_reports"] if cr["component_id"] == component_id
    ]
    finished = {a["linked_wo_id"]: a["actual_end"] for a in d["activities"]
                if a.get("linked_wo_id") and a.get("actual_end")}
    pm_events, cm_events = [], []
    for wo in d["work_orders"]:
        if wo["component_id"] != component_id or wo["wo_id"] not in finished:
            continue
        event = {
            "id": wo["wo_id"],
            "description": wo["description_raw"],
            "work_type": "PM" if wo["wo_type"] == "preventive" else "CM",
            "completion_date": finished[wo["wo_id"]].replace(" ", "T") + ":00",
            "source_system": "maximo",
            "outage_id": wo["outage_cycle"],
        }
        (pm_events if event["work_type"] == "PM" else cm_events).append(event)
    meta = {
        "name": comp["description"] if comp else component_id,
        "system_id": system_id,
        "system_name": comp["system"] if comp else system_id,
        "asset_id": "MILLBROOK-U2",
    }
    return _StubKGDriver(cr_events=cr_events, pm_events=pm_events, cm_events=cm_events,
                         component_meta=meta)


def analog_pool(component_id: str) -> List[_DictActivityCase]:
    """Stage D analogs: completed emergent work on the same kind of component.

    The selection rule is explicit: every training-outage emergent activity
    whose component has the same component family and task family as
    *component_id*.  A component that is not in the component list has no
    family, hence no analogs.

    Args:
        component_id: The emergent job's component.

    Returns:
        Analog cases in the form ``_StubRetrievalIndex`` serves to Stage D.
    """
    d = _dataset()
    comps = {c["component_id"]: c for c in d["components"]}
    target = comps.get(component_id)
    if target is None:
        return []
    pool = []
    for a in d["activities"]:
        comp = comps[a["component_id"]]
        if (not a["emergent_flag"] or a["actual_duration_hrs"] is None
                or comp["component_family"] != target["component_family"]
                or comp["task_family"] != target["task_family"]):
            continue
        pool.append(_DictActivityCase({
            "activity_id": a["activity_id"],
            "raw_description": a["description_raw"],
            "actual_duration_hours": a["actual_duration_hrs"],
            "planned_duration_hours": a["planned_duration_hrs"],
            "component_id": a["component_id"],
            "component_family": comp["component_family"],
            "task_family": comp["task_family"],
            "discipline": _DISCIPLINE.get(a["discipline"], a["discipline"].lower()),
            "outage_id": a["outage_id"],
            "plant_id": "MILLBROOK-U2",
            "emergent_flag": a["emergent_flag"],
        }))
    return pool


def _activity(name: str) -> JsonDict:
    """The scenario's emergent activity (schema ``emergent_activity.json``)."""
    spec = SCENARIO_SPECS[name]
    truth = _ground_truth(spec["component_id"])
    return {
        "activity_id": f"ACT-{name}",
        "outage_id": "RF-22",
        "plant_id": "MILLBROOK-U2",
        "source_system": "maximo",
        "raw_description": spec["raw_description"],
        "known_component_id": spec["component_id"],
        "known_system_id": spec["system_id"],
        "work_order_id": None,
        "detection_timestamp": truth["actual_start"].replace(" ", "T") + ":00",
        "planned_duration_hours": spec["planned_duration_hours"],
        "safety_classification": spec["safety_classification"],
        "discipline": _DISCIPLINE.get(truth["discipline"], "mechanical"),
    }


def schedule_impact(activity: JsonDict, analogs: JsonDict, insertion_task: str,
                    run_id: str) -> JsonDict:
    """Stage E artifact from an unconstrained CPM insertion on the RF-22 schedule.

    The emergent job (duration = Stage D p80, or the planned estimate when
    Stage D has none) is inserted after *insertion_task* and before that
    task's successors.  Critical-path drag is the change in project duration.

    Args:
        activity: The scenario's emergent activity.
        analogs: Stage D's output (its ``duration_distribution`` is used).
        insertion_task: RF-22 task the job follows.
        run_id: Run id for the artifact.

    Returns:
        A ``schedule_impact_assessment.json`` artifact.

    Raises:
        ValueError: If *insertion_task* is not in the RF-22 schedule.
    """
    schedule = load_rf22_schedule()
    tasks = schedule["tasks"]
    base = cpm(tasks)
    dist = analogs.get("duration_distribution") or {}
    p80 = dist.get("p80_hours")
    duration = float(p80 if p80 is not None else activity["planned_duration_hours"])

    emergent_id = f"EMG-{activity['activity_id']}"
    inserted, downstream = insert_job_after(tasks, insertion_task, duration, emergent_id)
    new = cpm(inserted)

    available = base["tasks"][insertion_task]["tf"]
    # As in ScheduleImpactAssessor: the remaining float is the emergent task's
    # own slack in the modified network, and it sets the criticality label.
    remaining = new["tasks"][emergent_id]["tf"]
    drag = round(new["duration"] - base["duration"], 6)
    if remaining <= 1e-6:
        label = "critical"
    elif remaining <= NEAR_CRITICAL_FLOAT_HOURS:
        label = "near_critical"
    else:
        label = "non_critical"
    return {
        "activity_id": activity["activity_id"],
        "run_id": run_id,
        "generated_at": activity["detection_timestamp"],
        "schedule_version_id": "RF-22-BASELINE",
        "insertion_point": {
            "emergent_task_id": emergent_id,
            "after_task_id": insertion_task,
            "before_task_id": downstream[0] if downstream else None,
            "outage_phase": "maintenance",
        },
        "duration_estimate": {
            "p50_hours": dist.get("p50_hours"),
            "p80_hours": p80,
            "p90_hours": dist.get("p90_hours"),
            "confidence_tier": dist.get("confidence_tier"),
        },
        "float_analysis": {
            "float_consumed_hours": round(duration, 2),
            "available_float_before": round(available, 2),
            "remaining_float_after": round(remaining, 2),
            "is_critical_path_impact": remaining <= 1e-6,
            "criticality_label": label,
        },
        "cp_impact": {
            "baseline_cp_hours": round(base["duration"], 2),
            "estimated_new_cp_hours": round(new["duration"], 2),
            "cp_drag_hours": round(drag, 2),
        },
        "displaced_tasks": [],
        "resource_conflicts": [],
        # Stage E's weighting with complete schedule data and no Monte Carlo:
        # 0.60 x duration-tier score + 0.30 x completeness (1.0).
        "confidence": round(0.60 * _TIER_SCORE.get(dist.get("confidence_tier"), 0.3) + 0.30, 4),
        "notes": ["Unconstrained CPM on rf22_schedule.json (no resource leveling)."],
        "provenance": {
            "generated_by": "examples/outage/millbrook_u2/millbrook_u2_case.py",
            "run_id": run_id,
            "schedule_graph_version": "RF-22-BASELINE",
            "monte_carlo_runs": None,
        },
    }


_STAGE_D_LOGGER = "dackar.outage.stages.stage_d_analogs"
_PLACEHOLDER_SCORE_MESSAGE = "similarity_engine not injected"


class _DropPlaceholderScoreWarning(logging.Filter):
    """Drop only Stage D's 'no similarity engine' warning.

    The analogs here are chosen by an explicit rule (``analog_pool``), so the
    placeholder score is intended; every other Stage D message still shows.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return _PLACEHOLDER_SCORE_MESSAGE not in record.getMessage()


@contextlib.contextmanager
def _without_placeholder_score_warning():
    """Context manager: silence Stage D's placeholder-score warning only."""
    logger = logging.getLogger(_STAGE_D_LOGGER)
    flt = _DropPlaceholderScoreWarning()
    logger.addFilter(flt)
    try:
        yield
    finally:
        logger.removeFilter(flt)


def run_scenario(name: str, run_id: Optional[str] = None, *,
                 run_temporal_chain: bool = False) -> JsonDict:
    """Run Stages A-G for one RF-22 scenario; returns one artifact per stage.

    Stage C (temporal chain) is off by default, as in the orchestrator; pass
    ``run_temporal_chain=True`` to score the chain.

    Args:
        name: A key of ``SCENARIO_SPECS``.
        run_id: Run id; defaults to ``MILLBROOK-U2::<name>``.
        run_temporal_chain: Score Stage C instead of the neutral stand-in.

    Returns:
        ``{"scenario", "run_id", "intake", "timeline", "temporal", "analogs",
        "schedule", "options", "recommendation"}``, one artifact per stage.
    """
    spec = SCENARIO_SPECS[name]
    run_id = run_id or f"MILLBROOK-U2::{name}"
    activity = _activity(name)
    run_ctx: JsonDict = {"run_id": run_id, "started_at": activity["detection_timestamp"]}

    intake = ActivityIntakeProcessor().process(activity, run_ctx)
    timeline = KGTimelineBuilder(
        kg_driver=_kg_driver(spec["component_id"], spec["system_id"])
    ).build(activity, intake, run_ctx)
    if run_temporal_chain:
        temporal = TemporalChainScorer().score(activity, timeline, run_ctx)
    else:
        temporal = not_assessed_chain(activity, timeline, run_ctx)
    with _without_placeholder_score_warning():
        analogs = HistoricalAnalogRetriever(
            retrieval_index=_StubRetrievalIndex(analog_pool(spec["component_id"]))
        ).retrieve(activity, intake, run_ctx)
    anchor = _ground_truth(spec["component_id"])["logos_anchor_task"]
    schedule = schedule_impact(activity, analogs, anchor, run_id)
    options = InsertionOptionGenerator().generate(
        activity, intake, temporal, schedule, analogs, run_ctx)
    recommendation = RecommendationSynthesizer().synthesize(
        activity, intake, timeline, temporal, analogs, schedule, options, run_ctx)
    return {
        "scenario": name,
        "run_id": run_id,
        "intake": intake,
        "timeline": timeline,
        "temporal": temporal,
        "analogs": analogs,
        "schedule": schedule,
        "options": options,
        "recommendation": recommendation,
    }
