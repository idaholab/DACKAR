"""
Stage E — Schedule Impact Assessor.

Responsibilities:
    1. Load the current schedule network for the outage from the OutageDataset.
    2. Determine the insertion point for the emergent activity (after which
       task, in which phase, with what resource requirements).
    3. Compute float analysis: float consumed, remaining float, criticality label.
    4. Run a Monte Carlo simulation using the duration distribution from Stage D
       to produce probabilistic CP impact metrics (p50/p80/p90 finish times,
       expected delay, CP drag, CP sensitivity).
    5. Identify displaced tasks downstream of the insertion point.
    6. Check for resource conflicts at the insertion point.

Output schema: outage/schemas/schedule_impact_assessment.json

Resource-constrained impact (optional):
    When a ``schedule_engine`` is injected (see
    :mod:`dackar.outage.schedule_engine`), the CP impact comes from the
    engine: the emergent job is inserted into the plan and the
    resource-constrained schedule is run through a Monte Carlo of the job's
    duration, using Stage D's ``sampling_distribution`` unchanged.  Float,
    displaced tasks and resource conflicts stay critical-path based, and the
    criticality label is raised when the resource-constrained finish moves.
    Without an engine (or if it fails) the unconstrained CPM Monte Carlo
    below is used, and the assessment says which one ran
    (``cp_impact.method``).

Dependencies (all injected; DACKAR does not import a scheduler):
    - schedule_loader(outage_id, version=...) returns the plan: an object
      whose ``.outage_config`` may carry a 'version_id' (LOGOS OutageData).
    - schedule_graph_builder.build(outage_data) returns a Pert-like network
      with ``generateInfo()`` already called (LOGOS Pert: infoDict,
      task_to_activity, forwardDict, startTime, clone_for_analysis,
      insert_task, set_durations).
    - schedule_engine (optional): resource-constrained impact, see
      :mod:`dackar.outage.schedule_engine`.
    LOGOS ``CPM.dackar_adapter.LogosScheduleAdapter`` provides all three:
        adapter = LogosScheduleAdapter({"RF-22": "plan.json"})
        ScheduleImpactAssessor(schedule_loader=adapter.load,
                               schedule_graph_builder=adapter,
                               schedule_engine=adapter)

The CPM Monte Carlo loop in _run_monte_carlo() follows the LOGOS
BaseCPMmodel.run() pattern: build the network once, vary the job's duration
with set_durations(), call generateInfo() per iteration.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from dackar.outage import schedule_engine as _engine
from dackar.outage.policy import ESTIMATE_BASIS_TEXT

LOGGER = logging.getLogger(__name__)

JsonDict = Dict[str, Any]

# Confidence tier → numeric score (mirrors Stage D)
_CONFIDENCE_SCORE: Dict[str, float] = {
    "data_supported": 0.9,
    "sme_informed": 0.6,
    "low_confidence": 0.3,
}

# Small epsilon for float comparisons (hours)
_FLOAT_EPSILON = 0.01

# Regulatory constraint detection for displaced task enrichment.
# Mirrors the pattern set in stage_a_intake._REGULATORY_KEYWORDS_RE so that
# displaced tasks with TS/LCO/NRC/hold-point/surveillance language in their
# description are correctly flagged without creating a cross-stage import.
_REGULATORY_KEYWORDS_RE = re.compile(
    r"\b(TS\s*[\d.]+|technical\s+specification|LCO\s*[\d.]+|limiting\s+condition"
    r"|NRC|ALARA|CAP\b|corrective\s+action\s+program|surveillance|10\s*CFR"
    r"|operability\s+determination|hold\s+point|quality\s+hold"
    r"|mode\s+change|entry\s+condition)\b",
    re.IGNORECASE,
)

# Minimum credible duration for a Monte Carlo scenario (hours).
# Samples below this floor indicate bad data in the analog index and are
# clamped with a WARNING so the issue surfaces rather than silently producing
# nonsensical schedule arithmetic (e.g. zero-duration tasks on the CP).
_MIN_DURATION_HOURS = 0.1


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

def _describe_sampled(sd: Optional[JsonDict]) -> str:
    """Plain-language name of a sampled distribution, for notes and logs."""
    if not sd:
        return "no distribution"
    kind = sd.get("type")
    source = str(sd.get("source") or "")
    if source.startswith("stage_e_lognormal_fit:"):
        basis = source.split(":", 1)[1].replace("_", " ")
        return f"a lognormal fitted to Stage D's {basis} (lognormal_fit)"
    n = sd.get("n_observations")
    n_text = f" of {n} similar past jobs" if n else ""
    if kind == "empirical":
        return f"Stage D's weighted past durations{n_text}"
    if kind == "three_point":
        if sd.get("low") == sd.get("mid") == sd.get("high"):
            return f"a point at Stage D's P50 ({sd.get('mid')} h)"
        return f"Stage D's three-point estimate{n_text} (P10 / P50 / P90)"
    if kind == "lognormal":
        if source.endswith(":p50_p90"):
            return "a lognormal through Stage D's P50 and P90 (Stage D gave no P80 above its P50)"
        if source.endswith(":mean_std"):
            return ("a lognormal with Stage D's mean and standard deviation "
                    "(Stage D gave no percentile above its P50)")
        return "a lognormal through Stage D's P50 and P80"
    return f"a '{kind}' distribution"


def _reference_only_notes(duration_dist: JsonDict) -> List[str]:
    """Note that the impact is sized from a reference-only estimate (zero-analog rule).

    With no similar past jobs Stage D still supplies an estimate so the impact
    can be sized, but marks it reference-only; every figure derived from it is
    then indicative, and this note says so in the assessment itself.  With no
    estimate at all there is nothing to size, and the "cp_impact unavailable"
    note covers it instead.
    """
    if not duration_dist.get("reference_only") or duration_dist.get("p50_hours") is None:
        return []
    basis = ESTIMATE_BASIS_TEXT.get(duration_dist.get("estimate_basis") or "")
    return [
        "Duration estimate is reference only (no similar past jobs"
        + (f"; based on {basis}" if basis else "")
        + "): the schedule impact in this assessment is sized from it and is "
        "indicative."
    ]


# Plan milestones LOGOS adds to every network.  They carry no work, so they
# are never reported as displaced tasks.
_PLAN_MILESTONES = frozenset({"START", "END"})

# Crew skill types (LOGOS ``required_resources[].skill_type``, upper case)
# mapped to the intake ``discipline`` vocabulary.  Skills not listed (for
# example radiation protection technicians) give no discipline.
_SKILL_DISCIPLINE: Dict[str, str] = {
    "MECHANIC": "mechanical", "MECH": "mechanical", "MECHANICAL": "mechanical",
    "WELDER": "mechanical", "PIPEFITTER": "mechanical", "MACHINIST": "mechanical",
    "RIGGER": "mechanical",
    "ELECTRICIAN": "electrical", "ELEC": "electrical", "ELECTRICAL": "electrical",
    "I&C": "I&C", "IC": "I&C", "I_AND_C": "I&C", "INSTRUMENT_TECH": "I&C",
    "IC_TECH": "I&C",
    "OPERATOR": "operations", "OPS": "operations", "OPERATIONS": "operations",
    "CIVIL": "civil", "CARPENTER": "civil", "SCAFFOLDER": "civil",
}

# A sampled percentile differs from Stage D's when it is off by more than
# this fraction of Stage D's value and by more than the absolute floor.
_SAMPLED_PERCENTILE_REL_TOLERANCE = 0.05
_SAMPLED_PERCENTILE_ABS_TOLERANCE_HOURS = 0.1


def _hours_from_start(iso: Optional[str], pert: Any) -> Optional[float]:
    """Hours from the plan's start to an ISO time, or None when unknown."""
    if not iso or not getattr(pert, "startTime", None):
        return None
    try:
        dt = _parse_dt(iso)
        if dt is None:
            return None
        return (dt - _ensure_tz(pert.startTime)).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None


def _work_start_offset_hours(emergent_activity: JsonDict, pert: Any) -> Optional[float]:
    """When the job can first start, in hours from the plan's start.

    Its ``actual_start`` when work has begun, otherwise its
    ``detection_timestamp``: a job cannot start before it is found.  Negative
    when found before the outage; None when neither time is known or the
    plan has no start time.
    """
    offset = _hours_from_start(emergent_activity.get("actual_start"), pert)
    if offset is None:
        offset = _hours_from_start(emergent_activity.get("detection_timestamp"), pert)
    return offset


def _end_of_plan_task(
    pert: Any, candidates: List[tuple], finish_of: Optional[Callable[[Any, JsonDict], float]] = None,
) -> Any:
    """The task a job found after the planned finish is inserted after.

    The latest-finishing task that still has a successor, so the job sits
    between the plan's last work and its finish milestone (a scheduler may
    refuse an insertion after the plan's sink).  The latest-finishing task
    overall when every task is a sink.  ``finish_of(act, cpm_data)`` gives
    each task's finish; by default its critical-path early finish.
    """
    finish_of = finish_of or (lambda act, data: data["ef"])
    forward = getattr(pert, "forwardDict", {}) or {}
    with_successor = [(a, d) for a, d in candidates if forward.get(a)]
    pool = with_successor or candidates
    return max(pool, key=lambda x: (finish_of(x[0], x[1]), -x[1].get("slack", 0.0)))[0]


def _task_at_time(
    pool: List[tuple],
    t: float,
    start_of: Callable[[Any, JsonDict], float],
    finish_of: Callable[[Any, JsonDict], float],
    *,
    started: bool = True,
) -> Any:
    """The task a job that can first start at ``t`` is inserted after.

    A task running at ``t``.  When work has started (``started``, an actual
    start) the one with the least float: the job is part of that work.  When
    the job was only found then, the one with the most float: nothing ties it
    to any running task, so it is placed where it disturbs least, as when no
    time is known.  With none running, the latest-finishing task finished by
    ``t``: the job follows the last completed work, and its successors, which
    all start after ``t``, wait for it.  None when ``t`` is before every task
    (for example a job found before the outage).

    Args:
        pool: ``(activity, cpm_data)`` pairs to choose from.
        t: When the job can first start, hours from the plan start.
        start_of: Start of a task on the schedule used.
        finish_of: Finish of a task on the schedule used.
        started: True when ``t`` is an actual start, False for a detection
            time.

    Returns:
        The chosen activity, or None.
    """
    active = [(a, d) for a, d in pool if start_of(a, d) <= t <= finish_of(a, d)]
    if active:
        if started:
            active.sort(key=lambda x: abs(x[1].get("slack", 999)))
        else:
            active.sort(key=lambda x: x[1].get("slack", 0.0), reverse=True)
        return active[0][0]
    done = [(a, d) for a, d in pool if finish_of(a, d) <= t]
    if done:
        return max(done, key=lambda x: (finish_of(x[0], x[1]),
                                        -abs(x[1].get("slack", 999))))[0]
    return None


def _clamp_to_earliest_start(insertion_point: JsonDict, pert: Any) -> JsonDict:
    """Move the proposed times so the job does not start before it can.

    Args:
        insertion_point: An insertion point with ``earliest_start_hours``,
            ``proposed_start`` and ``proposed_finish``.
        pert: The plan (its start time).

    Returns:
        A copy whose ``proposed_start`` is at least ``earliest_start_hours``
        after the plan start, ``proposed_finish`` moved by the same amount;
        unchanged when either time is unknown.
    """
    point = dict(insertion_point)
    earliest = point.get("earliest_start_hours")
    start = _hours_from_start(point.get("proposed_start"), pert)
    if earliest is None or start is None or start >= earliest - 1e-9:
        return point
    shift = timedelta(hours=float(earliest) - start)
    for key in ("proposed_start", "proposed_finish"):
        dt = _parse_dt(point.get(key))
        if dt is not None:
            point[key] = (dt + shift).isoformat()
    return point


def _task_discipline(act: Any) -> Optional[str]:
    """Intake discipline of a plan task, from its crews; None when unknown.

    The discipline of the task's largest mapped crew (see
    ``_SKILL_DISCIPLINE``); crews whose skill is not mapped are ignored.
    """
    crew: Dict[str, float] = {}
    for req in getattr(act, "required_resources", None) or []:
        if not isinstance(req, dict):
            continue
        skill = str(req.get("skill_type") or "").strip().upper()
        discipline = _SKILL_DISCIPLINE.get(skill)
        if discipline is None:
            continue
        try:
            count = float(req.get("crew_count") or 1)
        except (TypeError, ValueError):
            count = 1.0
        crew[discipline] = crew.get(discipline, 0.0) + count
    if not crew:
        return None
    return max(crew.items(), key=lambda kv: kv[1])[0]


def _sampled_percentile_check(
    sampled: Optional[JsonDict], duration_dist: JsonDict,
) -> "tuple[Optional[JsonDict], bool, Optional[str]]":
    """Compare what is sampled with the percentiles Stage D reports.

    Args:
        sampled: The distribution the schedule impact was sampled from, or
            None (nothing sampled).
        duration_dist: Stage D's ``duration_distribution``.

    Returns:
        ``(sampled_percentiles, differ, note)``: the P50 / P80 / P90 the
        sampled distribution produces (None when nothing was sampled or it
        cannot be evaluated), whether any of them differs from Stage D's by
        more than the tolerance, and a note naming the difference.
    """
    if not sampled:
        return None, False, None
    try:
        got = _engine.sampled_percentiles(sampled)
    except ValueError:
        return None, False, None
    rounded = {k: round(v, 2) for k, v in got.items()}
    diffs = []
    for key in ("p50", "p80", "p90"):
        reported = duration_dist.get(f"{key}_hours")
        if reported is None:
            continue
        reported = float(reported)
        gap = abs(got[key] - reported)
        if (gap > _SAMPLED_PERCENTILE_ABS_TOLERANCE_HOURS
                and gap > _SAMPLED_PERCENTILE_REL_TOLERANCE * abs(reported)):
            diffs.append(f"{key.upper()} {rounded[key]} h against {round(reported, 2)} h")
    if not diffs:
        return rounded, False, None
    note = (
        "The duration sampled for the schedule impact ("
        + _describe_sampled(sampled)
        + ") does not reproduce Stage D's percentiles: "
        + "; ".join(diffs)
        + ". The schedule figures follow the sampled distribution."
    )
    return rounded, True, note


def _working_day_notes(
    schedule_network: "_ScheduleNetwork", cp_metrics: JsonDict, *, engine_used: bool,
) -> List[str]:
    """A note when the plan works fewer than 24 h a day.

    Stage E's critical-path figures count elapsed hours and ignore the shift;
    a scheduler that works only in the shift gives a later finish for the same
    plan, so the two are on different time bases.
    """
    day = getattr(schedule_network.pert, "working_hours_per_day", None)
    try:
        day = float(day) if day is not None else None
    except (TypeError, ValueError):
        return []
    if day is None or day >= 24:
        return []
    note = (
        f"The plan works {day:g} h a day. The critical-path figures ignore the shift "
        "and count elapsed hours"
    )
    if engine_used:
        note += (
            f", while the schedule engine works only in the shift: its baseline "
            f"({cp_metrics.get('baseline_cp_hours')} h) and the critical path "
            f"({cp_metrics.get('cpm_baseline_cp_hours')} h) are on different time bases."
        )
    else:
        note += ", so they understate how long the work takes on the plan's calendar."
    return [note]


@dataclass
class _ScheduleNetwork:
    """Thin wrapper around a LOGOS Pert instance.

    Satisfies the 'schedule_network.baseline_cp_hours' contract used
    throughout this stage, and provides a factory for building modified
    network copies with an emergent activity inserted.
    """

    pert: Any               # LOGOS Pert
    baseline_cp_hours: float
    # Locked-baseline fields — populated when a separate baseline schedule
    # version is successfully loaded; None when baseline locking is disabled
    # or the baseline schedule is unavailable.
    locked_baseline_cp_hours: Optional[float] = None
    locked_baseline_start: Optional[datetime] = None  # for absolute finish computation
    working_start: Optional[datetime] = None          # for projected_finish computation


@dataclass
class _SimResult:
    """Output of _run_monte_carlo()."""

    project_durations: List[float]
    """Sampled project-completion durations (hours from outage start)."""

    on_cp_count: int
    """Number of MC runs in which the emergent activity had zero slack."""

    n_runs: int
    emergent_task_id: str

    sampled_distribution: Optional[JsonDict] = None
    """Distribution the job's duration was drawn from (None for the
    3-scenario proxy, which evaluates P50 / P80 / P90 directly)."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ScheduleImpactConfig:
    """Configuration for Stage E."""

    use_p80_for_float_analysis: bool = False
    """If True, float analysis uses the p80 duration estimate (conservative).
    Default False uses p50 (expected-value basis)."""

    near_critical_float_threshold_hours: float = 8.0
    """Remaining float below this value triggers 'near_critical' label."""

    monte_carlo_runs: int = 1000
    """Number of Monte Carlo simulation samples."""

    use_schedule_engine: bool = True
    """Use the injected ``schedule_engine`` (resource-constrained impact) when
    one is given.  False forces the unconstrained CPM Monte Carlo."""

    engine_min_samples: int = 100
    """Fewest samples requested from a schedule engine.  ``monte_carlo_runs``
    below 10 selects the CPM 3-scenario proxy; an engine gets at least this
    many samples so its P80 / P90 are not read off a handful of draws."""

    duration_sampling: str = "stage_d"
    """How the CPM Monte Carlo samples the job's duration.  ``"stage_d"``
    (default) draws from Stage D's ``sampling_distribution`` when present,
    otherwise from one rebuilt from Stage D's percentiles, or its mean and
    standard deviation
    (:func:`~dackar.outage.schedule_engine.sampling_distribution_from_percentiles`):
    the same distribution an engine gets.  ``"lognormal_fit"`` always fits a
    lognormal from Stage D's mean/std or percentiles (earlier behaviour, kept
    to reproduce published results), as does ``"stage_d"`` when Stage D's
    distribution cannot be sampled."""

    random_seed: Optional[int] = None
    """Seed for the Monte Carlo RNG. When None, a seed is derived from the
    run_id so repeated assess() calls on the same run are reproducible (audit
    replay / regression tests). Set an explicit int to pin it."""

    max_displaced_tasks_reported: int = 20
    """Maximum displaced tasks to surface in the artifact."""

    check_resource_conflicts: bool = True
    """Whether to check for crew and vendor resource conflicts."""

    schedule_version_preference: str = "working"
    """Which schedule version to load: 'baseline', 'working', or 'as_run'.
    'working' (latest update) is the correct basis for live outage decisions."""

    baseline_schedule_version: str = "baseline"
    """Version tag for the locked kickoff baseline schedule.  When non-empty,
    Stage E loads a second copy of the schedule at this version to compute
    schedule variance (how far the outage has already slipped from the original
    plan) and total overrun (variance + cp_drag from this activity).
    Set to empty string to disable baseline locking."""

    high_crew_utilization_threshold: float = 0.80
    """Crew utilization fraction (0–1) above which a skill type is flagged as
    high-utilization in the crew_continuity section.  0.80 = 80% of available
    crew already committed at the insertion window."""

    fatigue_risk_off_shift_hours: float = 2.0
    """Hours of off-shift overlap in the insertion window that trigger a
    fatigue_risk flag.  When the proposed insertion window extends more than
    this many hours into off-shift time the crew continuity assessment flags
    a potential fatigue / overnight-work risk."""

    # ── Permit lead time ──────────────────────────────────────────────────────
    permit_lead_times_enabled: bool = True
    """Master switch for permit/approval lead time modeling.  When False the
    proposed_start is not adjusted and no permit overhead is added to Monte
    Carlo scenarios.  Set to False to restore the pre-permit-lead-time behavior
    for comparison or backward-compatible testing."""

    rp_hold_lead_time_hours: float = 4.0
    """Hours of RP (radiation protection) survey + ALARA briefing required
    before work can start when ``has_rp_hold`` is True.  Represents one RP
    review cycle; complex high-dose jobs may require more."""

    scaffold_lead_time_hours: float = 8.0
    """Hours for scaffold erection and inspection sign-off when
    ``requires_scaffold`` is True.  Sized as one full shift — scaffold must
    be erected, inspected, and certified before the activity starts."""

    clearance_lead_time_hours: float = 2.0
    """Hours for electrical or mechanical clearance / LOTO procedures when
    ``has_clearance`` is True.  LOTO establishment typically takes 1–3 hours
    depending on the number of isolation points."""

    permit_lead_time_mode: str = "max"
    """How to combine overlapping permits when multiple flags are active.

    ``"max"``  (default) — permits are requested in parallel; the longest
               single permit drives the delay.  Appropriate when the outage
               manager can start all approval processes simultaneously.

    ``"sum"``  — permits must be obtained sequentially; lead times are added.
               Use for plants whose procedures require serial sign-off (e.g.
               clearance must precede RP survey at that unit)."""


# ---------------------------------------------------------------------------
# Stage implementation
# ---------------------------------------------------------------------------

class ScheduleImpactAssessor:
    """Concrete Stage E implementation.

    Args:
        config: Stage configuration.
        schedule_loader: Callable(outage_id, version) → LOGOS OutageData.
                         Use the P6_adapter loader or a thin shim that
                         returns an object with .outage_config['version_id'].
        schedule_graph_builder: Object with .build(outage_data) → LOGOS Pert.
                                 The Pert must have generateInfo() already called
                                 (i.e. infoDict is populated with ES/EF/LS/LF/slack).
        monte_carlo: Unused — MC sampling is implemented directly in this
                     stage via ``_run_monte_carlo()`` using the LOGOS
                     ``set_durations()`` + ``generateInfo()`` pattern.
                     Reserved for future external injection.
        schedule_engine: Optional :class:`~dackar.outage.schedule_engine.ScheduleImpactEngine`
                     (for example LOGOS ``CPM.dackar_adapter.LogosScheduleAdapter``).
                     When given, CP impact is resource-constrained.
        cp_analyzer: Unused — CP metrics are computed directly from the
                     ``_SimResult`` distributions.  Reserved for future
                     external injection.
    """

    def __init__(
        self,
        config: Optional[ScheduleImpactConfig] = None,
        *,
        schedule_loader=None,
        schedule_graph_builder=None,
        monte_carlo=None,
        cp_analyzer=None,
        schedule_engine=None,
    ) -> None:
        self.config = config or ScheduleImpactConfig()
        if self.config.duration_sampling not in ("stage_d", "lognormal_fit"):
            raise ValueError(
                "ScheduleImpactConfig.duration_sampling must be 'stage_d' or "
                f"'lognormal_fit', got {self.config.duration_sampling!r}"
            )
        self.schedule_loader = schedule_loader
        self.schedule_graph_builder = schedule_graph_builder
        self.schedule_engine = schedule_engine
        # monte_carlo and cp_analyzer reserved for future external injection
        self.monte_carlo = monte_carlo
        self.cp_analyzer = cp_analyzer

    # ── Protocol method ───────────────────────────────────────────────────────

    def assess(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        historical_analogs: JsonDict,
        run_context: JsonDict,
        *,
        schedule_context: Any = None,
    ) -> JsonDict:
        """Execute Stage E for one emergent activity.

        Args:
            emergent_activity: EmergentActivity artifact.
            intake_result: Stage A output.
            historical_analogs: Stage D output (duration distribution consumed here).
            run_context: Run metadata block.
            schedule_context: Optional :class:`~stages.insertion_point_determiner.ScheduleContext`
                produced by the pre-pass ``InsertionPointDeterminer``.  When
                provided, its insertion point is used directly
                (``schedule_context.to_insertion_point()``), on the
                critical-path schedule; when the schedule engine's planned
                schedule would place the job after a different task, a note
                says so.

        Returns:
            ScheduleImpactAssessment artifact conforming to
            outage/schemas/schedule_impact_assessment.json.
        """
        run_id: str = run_context["run_id"]
        activity_id: str = emergent_activity["activity_id"]
        LOGGER.debug(
            "Stage E schedule impact assessment for %s (run=%s)", activity_id, run_id
        )

        duration_dist = historical_analogs.get("duration_distribution", {})
        schedule_network, schedule_version_id = self._load_schedule_network(
            emergent_activity
        )
        # Permit / approval lead time: a fixed overhead before the activity can
        # start.  It shifts proposed_start forward and is added to every Monte
        # Carlo scenario duration so that CP drag reflects the approval ceiling.
        permit_lead_time = self._permit_lead_time(intake_result)
        lead_hours: float = permit_lead_time["total_lead_hours"]

        rc_schedule, schedule_note = self._engine_planned_schedule(emergent_activity)
        insertion_point, placement_notes = self._choose_insertion_point(
            emergent_activity, intake_result, schedule_network,
            schedule_context=schedule_context, rc_schedule=rc_schedule,
        )
        insertion_point = self._finalize_insertion_point(
            insertion_point, schedule_network, emergent_activity, lead_hours
        )

        duration_for_float = (
            duration_dist.get("p80_hours")
            if self.config.use_p80_for_float_analysis
            else duration_dist.get("p50_hours")
        )
        float_analysis = self._compute_float_analysis(
            schedule_network, insertion_point, duration_for_float
        )
        # I8: when the duration distribution is unknown (no p50 / distribution_type
        # "unknown"), skip the Monte Carlo entirely.  Previously the sampler
        # clamped an unknown duration to a 0.1 h floor, so cp_drag was driven
        # only by permit lead time and reported as if it were a real estimate.
        # Instead report a null cp_impact with an explicit flag so Stage G and
        # the analyst know CP impact could not be computed.
        dist_type = duration_dist.get("distribution_type")
        duration_unknown = (
            duration_dist.get("p50_hours") is None or dist_type == "unknown"
        )
        mc_seed = self._resolve_seed(run_id)
        engine = self._assess_with_engine(
            emergent_activity, insertion_point, duration_dist, duration_for_float,
            lead_hours, mc_seed, schedule_network, float_analysis,
            duration_unknown=duration_unknown, run_id=run_id,
        )
        engine_response = engine["response"]
        if engine["status"] == "failed" and (
                insertion_point.get("schedule_basis") == "resource_constrained"):
            # The fallback figures are critical-path ones: choose the
            # insertion point (and "after the planned finish") on that
            # schedule too, so placement and figures agree.
            insertion_point, _ = self._choose_insertion_point(
                emergent_activity, intake_result, schedule_network,
                schedule_context=schedule_context, rc_schedule=None,
            )
            insertion_point = self._finalize_insertion_point(
                insertion_point, schedule_network, emergent_activity, lead_hours
            )
            float_analysis = self._compute_float_analysis(
                schedule_network, insertion_point, duration_for_float
            )
            placement_notes.append(
                "The schedule engine's assessment failed, so the insertion point was "
                "chosen again on the critical-path schedule, which the fallback "
                f"figures use (after {insertion_point.get('after_task_id')})."
            )
        sim_result: Optional[_SimResult] = None
        if engine_response is not None:
            cp_metrics = engine["cp_metrics"]
            float_analysis = engine["float_analysis"]
        elif duration_unknown:
            LOGGER.warning(
                "Stage E (run=%s): duration distribution unknown (type=%s, p50=None); "
                "skipping Monte Carlo and reporting null cp_impact.",
                run_id, dist_type,
            )
            cp_metrics = {
                "baseline_cp_hours": schedule_network.baseline_cp_hours,
                "estimated_new_cp_hours": None,
                "cp_drag_hours": None,
                "cp_sensitivity_score": None,
                "p80_cp_hours": None,
                "p90_cp_hours": None,
                "cp_impact_unavailable": True,
                "cp_impact_unavailable_reason": "duration_distribution_unknown",
            }
        else:
            mc_method = (
                "cpm_monte_carlo" if self.config.monte_carlo_runs >= 10
                else "cpm_3scenario"
            )
            sim_result = self._run_monte_carlo(
                schedule_network, insertion_point, duration_dist,
                permit_lead_hours=lead_hours,
                seed=mc_seed,
            )
            cp_metrics = self._compute_cp_metrics(
                sim_result,
                schedule_network.baseline_cp_hours,
                locked_baseline_cp_hours=schedule_network.locked_baseline_cp_hours,
                locked_baseline_start=schedule_network.locked_baseline_start,
                working_start=schedule_network.working_start,
            )
            cp_metrics["method"] = mc_method
        float_analysis.setdefault("criticality_basis", "cpm_float")
        displaced = self._identify_displaced_tasks(
            schedule_network, insertion_point, duration_for_float
        )
        conflicts: List[JsonDict] = []
        if self.config.check_resource_conflicts:
            conflicts = self._check_resource_conflicts(
                emergent_activity, insertion_point, schedule_network
            )
        crew_continuity = self._assess_crew_continuity(
            emergent_activity, insertion_point, schedule_network
        )
        # What was actually sampled, and how many samples: the engine's
        # request and response, the CPM Monte Carlo's sampler, or nothing (the
        # 3-scenario proxy evaluates P50 / P80 / P90 directly).
        if engine_response is not None:
            sampled = engine["request"]["emergent_task"]["duration_distribution"]
            samples_run = int(engine_response["n_samples"])
        elif sim_result is not None:
            sampled = sim_result.sampled_distribution
            samples_run = sim_result.n_runs
        else:
            sampled, samples_run = None, 0
        confidence = self._compute_confidence(duration_dist, schedule_network,
                                              samples_run=samples_run)
        sampled_pcts, sampled_differ, sampled_note = _sampled_percentile_check(
            sampled, duration_dist
        )
        notes = self._assessment_notes(
            engine, cp_metrics, sim_result, sampled, samples_run,
            leading=[schedule_note] if schedule_note else [],
            placement=placement_notes,
            start=self._start_time_notes(
                insertion_point, schedule_network,
                engine_used=engine_response is not None,
                cp_unavailable=bool(cp_metrics.get("cp_impact_unavailable")),
            ) + _working_day_notes(schedule_network, cp_metrics,
                                   engine_used=engine_response is not None),
            trailing=([sampled_note] if sampled_note else [])
            + _reference_only_notes(duration_dist),
        )

        return {
            "activity_id": activity_id,
            "run_id": run_id,
            "generated_at": run_context.get("started_at", ""),
            "schedule_version_id": schedule_version_id,
            "insertion_point": insertion_point,
            "duration_estimate": {
                "p50_hours": duration_dist.get("p50_hours"),
                "p80_hours": duration_dist.get("p80_hours"),
                "p90_hours": duration_dist.get("p90_hours"),
                "mean_hours": duration_dist.get("mean_hours"),
                "std_hours": duration_dist.get("std_hours"),
                "distribution_type": duration_dist.get("distribution_type"),
                "confidence_tier": duration_dist.get("confidence_tier"),
                "sample_size": duration_dist.get("sample_size"),
                "sampling_distribution": sampled,
                "sampled_percentiles": sampled_pcts,
                "sampled_percentiles_differ": sampled_differ,
                "reference_only": bool(duration_dist.get("reference_only")),
                "estimate_basis": duration_dist.get("estimate_basis"),
            },
            "float_analysis": float_analysis,
            "cp_impact": cp_metrics,
            "displaced_tasks": displaced[: self.config.max_displaced_tasks_reported],
            "resource_conflicts": conflicts,
            "crew_continuity": crew_continuity,
            "permit_lead_time": permit_lead_time,
            "confidence": confidence,
            "notes": notes,
            "provenance": {
                "generated_by": self.__class__.__name__,
                "run_id": run_id,
                "schedule_graph_version": None,
                "monte_carlo_runs": samples_run,
                "random_seed": mc_seed,
                "schedule_engine": (
                    engine_response.get("engine") if engine_response is not None else None
                ),
                "schedule_engine_status": engine["status"],
                "schedule_engine_error": engine["error"],
            },
        }

    # ── Steps of assess() ─────────────────────────────────────────────────────

    def _permit_lead_time(self, intake_result: JsonDict) -> JsonDict:
        """The permit / approval lead time block for the assessment.

        Args:
            intake_result: Stage A output (its ``execution_mode_flags``).

        Returns:
            The ``permit_lead_time`` block: computed from the flags, or a
            zero block noting that lead-time modelling is disabled.
        """
        if self.config.permit_lead_times_enabled:
            return _compute_permit_lead_time(
                intake_result.get("execution_mode_flags") or {},
                rp_hold_hours=self.config.rp_hold_lead_time_hours,
                scaffold_hours=self.config.scaffold_lead_time_hours,
                clearance_hours=self.config.clearance_lead_time_hours,
                mode=self.config.permit_lead_time_mode,
            )
        return {
            "total_lead_hours": 0.0,
            "rp_hold_hours": 0.0,
            "scaffold_hours": 0.0,
            "clearance_hours": 0.0,
            "start_adjusted": False,
            "combination_mode": self.config.permit_lead_time_mode,
            "notes": ["Permit lead time modeling disabled via config."],
        }

    def _choose_insertion_point(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        schedule_network: _ScheduleNetwork,
        *,
        schedule_context: Any = None,
        rc_schedule: Optional[JsonDict] = None,
    ) -> "Tuple[JsonDict, List[str]]":
        """Choose where to insert the job, and say how it was chosen.

        Args:
            emergent_activity: The intake record.
            intake_result: Stage A output.
            schedule_network: The baseline network.
            schedule_context: The pre-pass determiner's result, or None.
            rc_schedule: The engine's checked planned schedule, or None.

        Returns:
            ``(insertion_point, notes)``.  The pre-pass point when there is
            one (callers use it to fix where the job goes); otherwise Stage
            E's own choice, on the engine's planned schedule when it times any
            of the plan's tasks, else on the critical-path schedule.  Notes
            say when the planned schedule matched no task, finishes before the
            critical path, or would place the job somewhere other than the
            pre-pass point.
        """
        notes: List[str] = []
        point = (self._prepass_insertion_point(schedule_context, emergent_activity,
                                               schedule_network)
                 if schedule_context is not None else None)
        rc_point: Optional[JsonDict] = None
        if rc_schedule is not None or point is None:
            rc_point = self._determine_insertion_point(
                emergent_activity, intake_result, schedule_network, rc_schedule=rc_schedule,
            )
        if rc_schedule is not None:
            if rc_point["schedule_basis"] != "resource_constrained":
                notes.append(
                    f"None of the {len(rc_schedule['tasks'])} task ids in the schedule "
                    "engine's planned schedule match the plan's tasks; the insertion point "
                    "is chosen on the critical-path schedule."
                )
            elif (rc_schedule["finish_hours"]
                  < schedule_network.baseline_cp_hours - _FLOAT_EPSILON):
                notes.append(
                    f"The schedule engine's planned finish ({round(rc_schedule['finish_hours'], 2)} h) "
                    f"is before the critical-path finish "
                    f"({round(schedule_network.baseline_cp_hours, 2)} h); check that it "
                    "scheduled the same plan version."
                )
            if (point is not None and rc_point["schedule_basis"] == "resource_constrained"
                    and rc_point.get("after_task_id") != point.get("after_task_id")):
                notes.append(
                    f"The insertion point is the pre-pass determiner's (after "
                    f"{point.get('after_task_id')}, chosen on the critical-path schedule); on "
                    "the schedule engine's planned schedule the job would go after "
                    f"{rc_point.get('after_task_id')}."
                )
        if point is None:
            point = rc_point
        return point, notes

    @staticmethod
    def _prepass_insertion_point(
        schedule_context: Any, emergent_activity: JsonDict, schedule_network: _ScheduleNetwork,
    ) -> JsonDict:
        """The pre-pass determiner's insertion point, completed for Stage E.

        Adds the start-time fields the pre-pass does not carry, judged
        against the same planned finish the determiner uses (the
        critical-path length).
        """
        LOGGER.debug(
            "Stage E: using pre-computed insertion point from ScheduleContext "
            "(after=%s, on_cp=%s)",
            getattr(schedule_context, "after_task_id", None),
            getattr(schedule_context, "insertion_on_cp", None),
        )
        point = dict(schedule_context.to_insertion_point())
        work_start = _work_start_offset_hours(emergent_activity, schedule_network.pert)
        point["earliest_start_hours"] = (
            round(max(work_start, 0.0), 2) if work_start is not None else None
        )
        point["starts_after_planned_finish"] = bool(
            work_start is not None
            and work_start >= schedule_network.baseline_cp_hours - _FLOAT_EPSILON
        )
        point.setdefault("schedule_basis", "critical_path")
        point.setdefault("planned_finish_hours", round(schedule_network.baseline_cp_hours, 2))
        return point

    @staticmethod
    def _finalize_insertion_point(
        insertion_point: JsonDict,
        schedule_network: _ScheduleNetwork,
        emergent_activity: JsonDict,
        lead_hours: float,
    ) -> JsonDict:
        """Clamp the proposed times to the earliest start, then add the lead time.

        Args:
            insertion_point: The chosen insertion point.
            schedule_network: The baseline network (its start time).
            emergent_activity: The intake record (its planned duration).
            lead_hours: Permit / approval lead time.

        Returns:
            A copy whose ``proposed_start`` is no earlier than
            ``earliest_start_hours`` (the job cannot start before it is
            found), with ``proposed_finish`` moved with it, both then shifted
            by the lead time.
        """
        point = _clamp_to_earliest_start(insertion_point, schedule_network.pert)
        if lead_hours > 0:
            point = _shift_insertion_times(point, lead_hours)
        return point

    def _assess_with_engine(
        self,
        emergent_activity: JsonDict,
        insertion_point: JsonDict,
        duration_dist: JsonDict,
        duration_for_float: Optional[float],
        lead_hours: float,
        seed: int,
        schedule_network: _ScheduleNetwork,
        float_analysis: JsonDict,
        *,
        duration_unknown: bool,
        run_id: str,
    ) -> JsonDict:
        """Ask the schedule engine for the impact, when one is configured.

        Args:
            emergent_activity: The intake record.
            insertion_point: The finalized insertion point.
            duration_dist: Stage D's ``duration_distribution``.
            duration_for_float: The job's planned duration for the request.
            lead_hours: Permit / approval lead time.
            seed: Seed for the engine's samples.
            schedule_network: The baseline network.
            float_analysis: The critical-path float analysis.
            duration_unknown: True when there is no duration to sample.
            run_id: For log lines.

        Returns:
            ``{"status", "request", "response", "cp_metrics",
            "float_analysis", "warnings", "note", "error"}``.  ``response``
            is None unless the engine ran and its response was usable;
            ``status`` is ``used``, ``failed``, ``not_configured``,
            ``disabled`` or ``skipped_unknown_duration``.
        """
        out: JsonDict = {"status": "used", "request": None, "response": None,
                         "cp_metrics": None, "float_analysis": None,
                         "warnings": [], "note": None, "error": None}
        if self.schedule_engine is None:
            out["status"] = "not_configured"
        elif not self.config.use_schedule_engine:
            out["status"] = "disabled"
        elif duration_unknown:
            out["status"] = "skipped_unknown_duration"
        if out["status"] != "used":
            return out
        # Built outside the try: an error here is a DACKAR bug, not an engine
        # failure, and must not be reported as one.
        request = self._build_engine_request(
            emergent_activity, insertion_point, duration_dist,
            duration_for_float, lead_hours, seed,
        )
        out["request"] = request
        # Without a distribution the engine runs the job once at its planned
        # duration, so "fewer samples than requested" would be no news.
        sampled_requested = request["emergent_task"]["duration_distribution"] is not None
        try:
            response = self.schedule_engine.assess_insertion(request)
            out["warnings"] = _engine.validate_response(
                response,
                n_samples_requested=request["n_samples"] if sampled_requested else None,
                cpm_baseline_hours=schedule_network.baseline_cp_hours,
            )
            # Map the response inside the same try: any error here also falls
            # back to the CPM calculation instead of escaping Stage E.
            out["cp_metrics"] = self._cp_metrics_from_engine(
                response, schedule_network.baseline_cp_hours
            )
            out["float_analysis"] = self._apply_resource_constrained_criticality(
                float_analysis, out["cp_metrics"]
            )
            out["response"] = response
        except Exception as exc:  # noqa: BLE001 — fall back, but say so
            LOGGER.warning(
                "Stage E (run=%s): schedule engine failed (%s); using the "
                "unconstrained CPM Monte Carlo instead.", run_id, exc,
            )
            out.update(
                status="failed", response=None, warnings=[],
                note=(f"Resource-constrained schedule engine failed ({exc}); "
                      "cp_impact is from the unconstrained CPM Monte Carlo."),
                error=f"{type(exc).__name__}: {exc}",
            )
        return out

    def _assessment_notes(
        self,
        engine: JsonDict,
        cp_metrics: JsonDict,
        sim_result: Optional[_SimResult],
        sampled: Optional[JsonDict],
        samples_run: int,
        *,
        leading: List[str],
        placement: List[str],
        start: List[str],
        trailing: List[str],
    ) -> List[str]:
        """The assessment's notes, in reading order.

        Args:
            engine: :meth:`_assess_with_engine`'s result.
            cp_metrics: The ``cp_impact`` block.
            sim_result: The CPM Monte Carlo's result, or None.
            sampled: What was sampled, or None.
            samples_run: Samples behind the figures.
            leading: Notes on the planned schedule, first.
            placement: Notes on how the insertion point was chosen.
            start: Start-time and working-day notes.
            trailing: Sampled-percentile and reference-only notes, last.

        Returns:
            How ``cp_impact`` was computed, the engine's failure note, then
            the given notes in the order above.
        """
        response = engine["response"]
        if response is not None:
            method = self._engine_notes(response, cp_metrics) + engine["warnings"]
        elif cp_metrics.get("cp_impact_unavailable"):
            method = ["cp_impact unavailable: the duration distribution was unknown, "
                      "so the Monte Carlo was skipped (no duration estimate to sample)."]
        elif sim_result is not None and sampled is not None:
            method = [f"cp_impact metrics derived from a {samples_run}-sample "
                      f"unconstrained CPM Monte Carlo; the job's duration is drawn "
                      f"from {_describe_sampled(sampled)}."]
        else:
            method = ["cp_impact metrics derived from 3-scenario deterministic "
                      "proxy (p50/p80/p90 duration scenarios). "
                      "Set monte_carlo_runs ≥ 10 for probabilistic estimates."]
        return (method + ([engine["note"]] if engine["note"] else [])
                + leading + placement + start + trailing)

    # ── Schedule engine (resource-constrained impact) ─────────────────────────

    def _build_engine_request(
        self,
        emergent_activity: JsonDict,
        insertion_point: JsonDict,
        duration_dist: JsonDict,
        planned_duration_hours: Optional[float],
        lead_hours: float,
        seed: int,
    ) -> JsonDict:
        """Request for :meth:`ScheduleImpactEngine.assess_insertion`.

        Args:
            emergent_activity: The intake record (ids, description, crews).
            insertion_point: Stage E's insertion point; its
                ``earliest_start_hours`` is sent when known.
            duration_dist: Stage D's ``duration_distribution``.
            planned_duration_hours: Duration sent as the job's
                ``planned_duration_hours``: Stage D's P50, or P80 with
                ``use_p80_for_float_analysis`` (the duration Stage E's float
                analysis uses).  Not the activity's own planned duration.
                Stage D's P50 is used when None.
            lead_hours: Permit / approval lead time, sent separately.
            seed: Seed for the engine's samples.

        Returns:
            The request described in :mod:`dackar.outage.schedule_engine`.
        """
        planned = planned_duration_hours
        if planned is None:
            planned = duration_dist.get("p50_hours")
        insertion: JsonDict = {
            "after_task_id": insertion_point.get("after_task_id"),
            "before_task_id": insertion_point.get("before_task_id"),
            "lead_hours": float(lead_hours or 0.0),
        }
        if insertion_point.get("earliest_start_hours") is not None:
            insertion["earliest_start_hours"] = float(insertion_point["earliest_start_hours"])
        return {
            "contract_version": _engine.CONTRACT_VERSION,
            "outage_id": emergent_activity["outage_id"],
            "schedule_version": self.config.schedule_version_preference,
            "emergent_task": {
                "task_id": insertion_point.get("emergent_task_id")
                or f"EA::{emergent_activity['activity_id']}",
                "description": emergent_activity.get("raw_description"),
                "planned_duration_hours": float(planned),
                "duration_distribution": _engine.sampling_distribution_for(duration_dist),
                "required_resources": _engine.required_resources(emergent_activity),
                "location_id": emergent_activity.get("location_id"),
            },
            "insertion": insertion,
            "n_samples": max(int(self.config.monte_carlo_runs),
                             int(self.config.engine_min_samples), 1),
            "seed": int(seed),
        }

    @staticmethod
    def _cp_metrics_from_engine(response: JsonDict, cpm_baseline_cp_hours: float) -> JsonDict:
        """Map an engine response onto the ``cp_impact`` block.

        Args:
            response: A response that passed :func:`validate_response`.
            cpm_baseline_cp_hours: Unconstrained critical-path length of the
                plan without the job.

        Returns:
            The ``cp_impact`` block of the assessment.

        ``baseline_cp_hours`` becomes the resource-constrained finish of the
        plan without the job, so ``cp_drag_hours`` compares like with like;
        the unconstrained length is kept as ``cpm_baseline_cp_hours``.  When
        incomplete samples reach the P50 the impact is reported unavailable
        (Stage G fails closed on it).  Locked-baseline variance is not
        reported here: it would compare a resource-constrained finish with an
        unconstrained baseline.
        """
        base = float(response["baseline_finish_hours"])
        finish = response["finish_hours"]
        p50, p80, p90 = finish.get("p50"), finish.get("p80"), finish.get("p90")

        def _r(x):
            return None if x is None else round(float(x), 2)

        metrics: JsonDict = {
            "baseline_cp_hours": round(base, 2),
            "cpm_baseline_cp_hours": round(float(cpm_baseline_cp_hours), 2),
            "method": response.get("method") or "resource_constrained_monte_carlo",
            "planned_new_cp_hours": _r(response.get("planned_finish_hours")),
            "n_incomplete_samples": int(response.get("n_incomplete") or 0),
            "probability_of_meeting_baseline": (
                None if response.get("probability_of_meeting_baseline") is None
                else round(float(response["probability_of_meeting_baseline"]), 4)
            ),
            "p80_cp_hours": _r(p80),
            "p90_cp_hours": _r(p90),
        }
        if p50 is None:
            metrics.update(
                estimated_new_cp_hours=None, cp_drag_hours=None,
                cp_sensitivity_score=None, cp_impact_unavailable=True,
                cp_impact_unavailable_reason="resource_constrained_samples_incomplete",
            )
        else:
            metrics.update(
                estimated_new_cp_hours=_r(p50),
                cp_drag_hours=round(max(0.0, float(p50) - base), 2),
                cp_sensitivity_score=round(float(response["emergent_criticality"]), 4),
            )
        return metrics

    def _apply_resource_constrained_criticality(
        self, float_analysis: JsonDict, cp_metrics: JsonDict
    ) -> JsonDict:
        """Raise the CPM criticality label when the resource-constrained finish moves.

        Args:
            float_analysis: The critical-path float analysis.
            cp_metrics: The engine's ``cp_impact`` block.

        Returns:
            A copy of ``float_analysis`` with ``criticality_label`` raised as
            below and ``criticality_basis`` set.

        Float is a critical-path notion and can say "non-critical" for a job
        whose crews or equipment push the resource-constrained finish out.
        The label is raised (never lowered):

        - ``critical`` when the P50 finish moves;
        - ``unknown`` when the P50 is not reached (incomplete samples): the
          finish cannot be estimated, so the job must not read as safe;
        - ``near_critical`` when only the P90 moves, or when the P80 or P90 is
          not reached because some samples could not finish.
        """
        fa = dict(float_analysis)
        base = cp_metrics.get("baseline_cp_hours")
        drag = cp_metrics.get("cp_drag_hours")
        p80 = cp_metrics.get("p80_cp_hours")
        p90 = cp_metrics.get("p90_cp_hours")
        incomplete = int(cp_metrics.get("n_incomplete_samples") or 0)
        order = {"non_critical": 0, "near_critical": 1, "unknown": 2, "critical": 3}
        current = fa.get("criticality_label", "non_critical")
        target = current
        if cp_metrics.get("estimated_new_cp_hours") is None:
            target = "unknown"
        elif drag is not None and drag > _FLOAT_EPSILON:
            target = "critical"
        elif incomplete > 0 and (p80 is None or p90 is None):
            target = "near_critical"
        elif base is not None and p90 is not None and p90 - base > _FLOAT_EPSILON:
            target = "near_critical"
        if order.get(target, 0) > order.get(current, 0):
            fa["criticality_label"] = target
            fa["criticality_basis"] = "resource_constrained"
            if target in ("critical", "unknown"):
                fa["is_critical_path_impact"] = True
        else:
            fa["criticality_basis"] = "cpm_float"
        return fa

    @staticmethod
    def _start_time_notes(
        insertion_point: JsonDict,
        schedule_network: _ScheduleNetwork,
        *,
        engine_used: bool,
        cp_unavailable: bool,
    ) -> List[str]:
        """Notes on when the job can start, against where it was inserted.

        Args:
            insertion_point: Stage E's insertion point.
            schedule_network: The baseline network.
            engine_used: True when ``cp_impact`` came from the schedule
                engine, which is sent the earliest start and applies it.
            cp_unavailable: True when no impact could be computed.

        Returns:
            A note when the job can only start after the planned finish, and a
            note when the unconstrained critical-path figures start the job
            before it can start (they do not apply the earliest start).
        """
        notes: List[str] = []
        earliest = insertion_point.get("earliest_start_hours")
        baseline = insertion_point.get("planned_finish_hours")
        if baseline is None:
            baseline = round(schedule_network.baseline_cp_hours, 2)
        basis = ("resource-constrained"
                 if insertion_point.get("schedule_basis") == "resource_constrained"
                 else "critical-path")
        if insertion_point.get("starts_after_planned_finish"):
            notes.append(
                f"The job can only start at {earliest} h, at or after the planned "
                f"finish ({baseline} h, {basis} schedule): it is inserted after the plan's "
                f"last task ({insertion_point.get('after_task_id')}) instead of "
                "after the task with the most float, and extends the outage."
            )
        if engine_used or cp_unavailable or earliest is None:
            return notes
        pert = schedule_network.pert
        after = pert.task_to_activity.get(insertion_point.get("after_task_id"))
        after_finish = pert.infoDict.get(after, {}).get("ef") if after is not None else None
        if after_finish is not None and earliest > after_finish + _FLOAT_EPSILON:
            notes.append(
                f"The job cannot start before {earliest} h, but the unconstrained "
                "critical-path figures start it when its predecessor "
                f"({insertion_point.get('after_task_id')}) finishes, at "
                f"{round(after_finish, 2)} h; they understate the impact by up to "
                f"{round(earliest - after_finish, 2)} h. The float figures allow for "
                "the wait; a schedule engine applies the earliest start."
            )
        return notes

    @staticmethod
    def _engine_notes(response: JsonDict, cp_metrics: JsonDict) -> List[str]:
        """Notes for an assessment whose ``cp_impact`` came from the engine.

        Args:
            response: The engine's response.
            cp_metrics: The ``cp_impact`` block built from it.

        Returns:
            What the engine computed and from what, a note when the impact
            is unavailable, then the engine's own notes.
        """
        notes = [
            "cp_impact from the resource-constrained schedule engine "
            f"({response.get('engine')}): {response.get('n_samples')} samples of the "
            "emergent job's duration through the plan's crews, equipment and "
            "constraints; baseline_cp_hours is the resource-constrained finish "
            "without the job (unconstrained: "
            f"{cp_metrics.get('cpm_baseline_cp_hours')} h). Float, displaced tasks "
            "and resource conflicts are critical-path based."
        ]
        if cp_metrics.get("cp_impact_unavailable"):
            notes.append(
                "cp_impact unavailable: incomplete resource-constrained samples "
                "reach the P50, so no finish could be estimated."
            )
        notes.extend(str(n) for n in response.get("notes") or [])
        return notes

    # ── Private step methods ──────────────────────────────────────────────────

    def _load_schedule_network(
        self, emergent_activity: JsonDict
    ) -> Tuple[_ScheduleNetwork, str]:
        """Load the current schedule network for the outage.

        Steps:
            1. Call schedule_loader(outage_id, version=config.schedule_version_preference)
               to get a LOGOS OutageData.
            2. Call schedule_graph_builder.build(dataset) to get a LOGOS Pert
               (generateInfo() must be called by the builder so infoDict is
               populated on return).
            3. Wrap Pert in _ScheduleNetwork and return (network, version_id).

        The LOGOS Pert exposes:
            - infoDict[activity] with keys: es, ef, ls, lf, slack, duration
            - getProjectDuration() → baseline_cp_hours
            - task_to_activity: Dict[str, Activity]
            - forwardDict / backwardDict for graph traversal
            - set_durations({task_id: hours}) + generateInfo() for MC iterations
        """
        if self.schedule_loader is None or self.schedule_graph_builder is None:
            raise RuntimeError(
                "Stage E requires schedule_loader and schedule_graph_builder "
                "to be injected at construction time. "
                "Inject both dependencies or handle RuntimeError in the orchestrator "
                "to produce a partial assessment with null cp_impact fields."
            )

        outage_id: str = emergent_activity["outage_id"]
        outage_data = self.schedule_loader(
            outage_id, version=self.config.schedule_version_preference
        )

        pert = self.schedule_graph_builder.build(outage_data)
        # Ensure CPM state is populated (builder should call generateInfo();
        # call it defensively here to guarantee infoDict is up-to-date).
        pert.generateInfo()

        baseline_cp_hours: float = pert.getProjectDuration()
        schedule_version_id: str = (
            outage_data.outage_config.get("version_id") or outage_id
        )

        # Extract working schedule start for absolute datetime computations.
        working_start: Optional[datetime] = None
        if hasattr(pert, "startTime") and pert.startTime:
            working_start = _ensure_tz(pert.startTime)

        # Optionally load the locked kickoff baseline for schedule variance.
        locked_baseline_cp_hours: Optional[float] = None
        locked_baseline_start: Optional[datetime] = None
        if self.config.baseline_schedule_version:
            try:
                baseline_data = self.schedule_loader(
                    outage_id, version=self.config.baseline_schedule_version
                )
                baseline_pert = self.schedule_graph_builder.build(baseline_data)
                baseline_pert.generateInfo()
                locked_baseline_cp_hours = baseline_pert.getProjectDuration()
                if hasattr(baseline_pert, "startTime") and baseline_pert.startTime:
                    locked_baseline_start = _ensure_tz(baseline_pert.startTime)
            except Exception:  # noqa: BLE001
                LOGGER.debug(
                    "Stage E: locked baseline schedule unavailable for outage %s "
                    "(version=%s); schedule variance will not be reported.",
                    outage_id, self.config.baseline_schedule_version,
                )

        return _ScheduleNetwork(
            pert=pert,
            baseline_cp_hours=baseline_cp_hours,
            locked_baseline_cp_hours=locked_baseline_cp_hours,
            locked_baseline_start=locked_baseline_start,
            working_start=working_start,
        ), schedule_version_id

    def _determine_insertion_point(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        schedule_network: _ScheduleNetwork,
        rc_schedule: Optional[JsonDict] = None,
    ) -> JsonDict:
        """Determine where in the schedule network to insert the emergent activity.

        The job's earliest start is its actual start, otherwise its detection
        time (a job cannot start before it is found).  Strategy:
            0. If it can only start at or after the planned finish, insert it
               after the plan's last task and flag
               ``starts_after_planned_finish``, instead of choosing a task by
               float.
            1. Otherwise, when the earliest start is known, insert it after
               a task running at that time (the least-float one when work has
               started, the most-float one when it was only found then), or,
               with none running, after the last task finished by then
               (``_task_at_time``).
            2. When it is unknown (or before every task), use outage_phase to
               restrict candidate tasks to the appropriate phase window, then
               select the task with the most available float (least
               disruptive).
            3. The before_task_id is the top-ranked immediate successor of
               after_task_id on the critical path (or None if after_task is
               a sink).

        With ``rc_schedule`` (the engine's planned schedule, from
        :func:`~dackar.outage.schedule_engine.validate_planned_schedule`),
        every strategy chooses only among the tasks it times, and strategies 0
        and 1, the phase window and the proposed start use its start and
        finish times and its finish instead of the critical-path ones;
        strategy 2 still ranks by critical-path float.  Without a matching
        task it falls back to the critical-path schedule.  ``schedule_basis``
        records which schedule was used.  The proposed start is never before
        the earliest start.

        Returns insertion_point dict with:
            after_task_id, before_task_id, outage_phase, proposed_start (ISO),
            proposed_finish (ISO), emergent_task_id, earliest_start_hours
            (when the job can first start, hours from the plan start,
            clamped at 0; None when unknown), starts_after_planned_finish and
            schedule_basis (``resource_constrained`` or ``critical_path``)
            and planned_finish_hours (the finish on that schedule).
        """
        pert = schedule_network.pert
        activity_id: str = emergent_activity["activity_id"]
        outage_phase: str = intake_result.get("outage_phase") or "unknown"
        info = pert.infoDict  # Dict[Activity, Dict]

        # Build candidate list: all activities with CPM data
        candidates = [
            (act, data) for act, data in info.items()
            if data.get("es") is not None and data.get("ef") is not None
        ]

        # Times to place the job by: the engine's resource-constrained plan
        # when it times any of these tasks, else the critical path.
        rc_times: Dict[Any, Tuple[float, float]] = {}
        if rc_schedule:
            for act, _data in candidates:
                times = rc_schedule["tasks"].get(act.name)
                if times is not None:
                    rc_times[act] = times
        timed = [(a, d) for a, d in candidates if a in rc_times] if rc_times else candidates
        basis = "resource_constrained" if rc_times else "critical_path"

        def start_of(act: Any, data: JsonDict) -> float:
            return rc_times[act][0] if rc_times else data["es"]

        def finish_of(act: Any, data: JsonDict) -> float:
            return rc_times[act][1] if rc_times else data["ef"]

        planned_finish = (
            float(rc_schedule["finish_hours"]) if rc_times
            else schedule_network.baseline_cp_hours
        )

        work_start = _work_start_offset_hours(emergent_activity, pert)
        after_planned_finish = bool(
            timed and work_start is not None
            and work_start >= planned_finish - _FLOAT_EPSILON
        )
        started = _hours_from_start(emergent_activity.get("actual_start"), pert) is not None
        after_act = self._choose_after_task(
            pert, timed, work_start, after_planned_finish, outage_phase,
            planned_finish, start_of, finish_of, started,
        )

        # Determine before_task: highest-priority immediate successor
        successors: List = pert.forwardDict.get(after_act, []) if after_act is not None else []
        before_act = successors[0] if successors else None

        # Proposed times (absolute datetimes): after the predecessor finishes,
        # and never before the job can start.
        after_finish = finish_of(after_act, info[after_act]) if after_act in info else 0.0
        if work_start is not None:
            after_finish = max(after_finish, work_start)
        proposed_start_iso: Optional[str] = None
        proposed_finish_iso: Optional[str] = None
        if hasattr(pert, "startTime") and pert.startTime:
            base = _ensure_tz(pert.startTime)
            proposed_start_iso = (base + timedelta(hours=after_finish)).isoformat()
            # Use planned_duration_hours as the best available estimate at this
            # stage — the historical analog p50 is not yet available here.
            planned_dur_hours: float = float(
                emergent_activity.get("planned_duration_hours") or 0.0
            )
            proposed_finish_iso = (
                base + timedelta(hours=after_finish + planned_dur_hours)
            ).isoformat()

        return {
            "emergent_task_id": f"EA::{activity_id}",
            "after_task_id": after_act.name if after_act else None,
            "before_task_id": before_act.name if before_act else None,
            "outage_phase": outage_phase,
            "proposed_start": proposed_start_iso,
            "proposed_finish": proposed_finish_iso,
            "earliest_start_hours": (
                round(max(work_start, 0.0), 2) if work_start is not None else None
            ),
            "starts_after_planned_finish": after_planned_finish,
            "schedule_basis": basis,
            "planned_finish_hours": round(planned_finish, 2),
        }

    @staticmethod
    def _choose_after_task(
        pert: Any,
        timed: List[tuple],
        work_start: Optional[float],
        after_planned_finish: bool,
        outage_phase: str,
        planned_finish: float,
        start_of: Callable[[Any, JsonDict], float],
        finish_of: Callable[[Any, JsonDict], float],
        started: bool = True,
    ) -> Any:
        """Strategies 0 to 2 of :meth:`_determine_insertion_point`.

        Args:
            pert: The plan.
            timed: ``(activity, cpm_data)`` pairs with times on the schedule
                used; only these are chosen from.
            work_start: The job's earliest start (hours), or None.
            after_planned_finish: True when it can only start at or after the
                planned finish.
            outage_phase: Phase label for the phase window.
            planned_finish: Finish of the schedule used.
            start_of: Start of a task on the schedule used.
            finish_of: Finish of a task on the schedule used.
            started: True when ``work_start`` is an actual start, False for
                a detection time (see ``_task_at_time``).

        Returns:
            The activity the job is inserted after, or None when there is no
            task to choose from.
        """
        if not timed:
            return None
        if after_planned_finish:
            # Strategy 0: found after the planned finish; the most-float task
            # would read "no impact" for work that can only extend the outage.
            return _end_of_plan_task(pert, timed, finish_of)
        if work_start is not None:
            # Strategy 1: the work running (or last finished) when the job can
            # first start.
            after_act = _task_at_time(timed, work_start, start_of, finish_of,
                                      started=started)
            if after_act is not None:
                return after_act
        # Strategy 2: phase-window filter (tasks starting in the phase), then
        # the task with the most float.
        phase_low, phase_high = _default_phase_windows(outage_phase, planned_finish)
        phase_candidates = [
            (act, data) for act, data in timed
            if phase_low <= start_of(act, data) <= phase_high
        ] or list(timed)
        phase_candidates.sort(key=lambda x: x[1].get("slack", 0.0), reverse=True)
        return phase_candidates[0][0]

    def _engine_planned_schedule(
        self, emergent_activity: JsonDict,
    ) -> "Tuple[Optional[JsonDict], Optional[str]]":
        """The engine's planned schedule, to place the job on, if it has one.

        Args:
            emergent_activity: The intake record (its ``outage_id``).

        Returns:
            ``(schedule, note)``: the checked schedule (see
            :func:`~dackar.outage.schedule_engine.validate_planned_schedule`)
            or None, and a note when the engine offers one but it could not
            be used.  None and no note without an engine, with the engine
            disabled, or with an engine that does not offer one.
        """
        engine = self.schedule_engine
        if (engine is None or not self.config.use_schedule_engine
                or not isinstance(engine, _engine.PlannedScheduleProvider)):
            return None, None
        try:
            schedule = _engine.validate_planned_schedule(engine.planned_schedule(
                emergent_activity["outage_id"], self.config.schedule_version_preference))
        except Exception as exc:  # noqa: BLE001 — place on the CPM schedule, but say so
            LOGGER.warning("Stage E: the schedule engine's planned schedule is unusable "
                           "(%s); placing the job on the critical-path schedule.", exc)
            return None, (
                f"The schedule engine's planned schedule could not be used ({exc}); the "
                "insertion point is chosen on the critical-path schedule."
            )
        return schedule, None

    def _compute_float_analysis(
        self,
        schedule_network: _ScheduleNetwork,
        insertion_point: JsonDict,
        duration_hours: Optional[float],
    ) -> JsonDict:
        """Compute float consumed and criticality label at the insertion point.

        Steps:
            1. Read available_float_before from after_task's slack.
            2. Build a modified Pert with the emergent activity inserted.
            3. Recompute CPM via generateInfo().
            4. Read remaining_float_after from the emergent activity's own
               slack in the modified network (the successor's slack only if
               the activity is missing).
            5. Take off the time the job waits for its earliest start: the
               critical-path network starts it when its predecessor finishes,
               but it cannot start before ``earliest_start_hours``.  Both
               floats are reduced by that wait (reported as
               ``earliest_start_wait_hours``), so they never exceed the time
               left after the job can start.
            6. Assign criticality_label.

        If duration_hours is None or zero, returns a non_critical placeholder.
        """
        if not duration_hours or duration_hours <= 0:
            return {
                "float_consumed_hours": 0.0,
                "available_float_before": None,
                "remaining_float_after": None,
                "is_critical_path_impact": False,
                "criticality_label": "non_critical",
            }

        pert = schedule_network.pert
        after_task_id = insertion_point.get("after_task_id")
        before_task_id = insertion_point.get("before_task_id")
        emergent_task_id = insertion_point.get("emergent_task_id", "EA_FLOAT_CHECK")

        # Float at the after-task before insertion
        after_act = pert.task_to_activity.get(after_task_id) if after_task_id else None
        available_float_before: Optional[float] = (
            pert.infoDict[after_act].get("slack")
            if after_act and after_act in pert.infoDict
            else None
        )

        # Build modified Pert with emergent activity inserted
        modified_pert = self._build_modified_pert(
            pert, emergent_task_id, duration_hours, after_task_id, before_task_id
        )

        # Remaining float = the inserted job's OWN slack in the modified network:
        # the float left on the path through the job.  The successor's slack is
        # not used: it reflects every path into the successor, and when the
        # successor is the END milestone it is always zero, so every insertion
        # would read as critical.  Falls back to the successor's slack only if
        # the job is missing from the modified network.
        emergent_act_mod = modified_pert.task_to_activity.get(emergent_task_id)
        remaining_float_after: Optional[float] = (
            modified_pert.infoDict[emergent_act_mod].get("slack")
            if emergent_act_mod and emergent_act_mod in modified_pert.infoDict
            else None
        )
        if remaining_float_after is None:
            before_act_mod = (
                modified_pert.task_to_activity.get(before_task_id) if before_task_id else None
            )
            if before_act_mod and before_act_mod in modified_pert.infoDict:
                remaining_float_after = modified_pert.infoDict[before_act_mod].get("slack")

        # Step 5: the critical-path network ignores the earliest start.
        wait = 0.0
        earliest = insertion_point.get("earliest_start_hours")
        if earliest is not None and emergent_act_mod in modified_pert.infoDict:
            job_es = modified_pert.infoDict[emergent_act_mod].get("es")
            if job_es is not None:
                wait = max(0.0, float(earliest) - float(job_es))
        if wait <= _FLOAT_EPSILON:
            wait = 0.0
        else:
            if available_float_before is not None:
                available_float_before -= wait
            if remaining_float_after is not None:
                remaining_float_after -= wait

        is_cp_impact = (
            remaining_float_after is not None
            and remaining_float_after <= _FLOAT_EPSILON
        )

        if remaining_float_after is None:
            criticality_label = "non_critical"
        elif remaining_float_after <= _FLOAT_EPSILON:
            criticality_label = "critical"
        elif remaining_float_after <= self.config.near_critical_float_threshold_hours:
            criticality_label = "near_critical"
        else:
            criticality_label = "non_critical"

        result: JsonDict = {
            "float_consumed_hours": round(duration_hours, 2),
            "available_float_before": (
                round(available_float_before, 2)
                if available_float_before is not None else None
            ),
            "remaining_float_after": (
                round(remaining_float_after, 2)
                if remaining_float_after is not None else None
            ),
            "is_critical_path_impact": is_cp_impact,
            "criticality_label": criticality_label,
        }
        if wait:
            result["earliest_start_wait_hours"] = round(wait, 2)
        return result

    @staticmethod
    def _resolve_seed_from_config(config_seed: Optional[int], run_id: str) -> int:
        """Return the MC seed: config value if set, else derived from run_id."""
        if config_seed is not None:
            return int(config_seed)
        import zlib
        return zlib.crc32((run_id or "").encode("utf-8")) & 0xFFFFFFFF

    def _resolve_seed(self, run_id: str) -> int:
        return self._resolve_seed_from_config(self.config.random_seed, run_id)

    def _run_monte_carlo(
        self,
        schedule_network: _ScheduleNetwork,
        insertion_point: JsonDict,
        duration_dist: JsonDict,
        *,
        permit_lead_hours: float = 0.0,
        seed: Optional[int] = None,
    ) -> _SimResult:
        """Run Monte Carlo simulation for probabilistic CP impact.

        Samples the task duration from :meth:`_sampled_distribution` (Stage
        D's ``sampling_distribution`` by default, or a lognormal fit with
        ``duration_sampling="lognormal_fit"``), and returns that distribution
        with the result so it is reported as sampled.  Each sample is fed to the LOGOS Pert CPM engine using the
        ``BaseCPMmodel`` pattern: clone once, insert once, then loop
        ``set_durations()`` + ``resetInfo()`` + ``generateInfo()`` per
        iteration, recording the project duration and CP membership of the
        emergent activity.

        When ``set_durations`` is not available on the Pert object, falls
        back to cloning the Pert on every iteration (slower but correct for
        any duck-typed Pert-like object).

        When ``config.monte_carlo_runs < 10``, falls back to the lightweight
        3-scenario deterministic proxy (p50/p80/p90) for backwards
        compatibility with unit tests and low-latency scoring contexts.

        Args:
            permit_lead_hours: Fixed approval/permit overhead (hours) added to
                every sample before it is fed to the CPM engine.  This shifts
                the CP distribution uniformly upward, correctly increasing
                cp_drag for activities that require RP surveys, scaffold
                erection, or LOTO clearances before starting.
        """
        n_runs = self.config.monte_carlo_runs
        if n_runs < 10:
            return self._run_3scenario_proxy(
                schedule_network, insertion_point, duration_dist,
                permit_lead_hours=permit_lead_hours,
            )

        emergent_task_id = insertion_point.get("emergent_task_id", "EA_MC")
        after_task_id = insertion_point.get("after_task_id")
        before_task_id = insertion_point.get("before_task_id")

        # Seed the initial clone at p50 + lead (topology only; overwritten
        # per iteration via set_durations or a fresh clone).
        seed_dur = max(
            (duration_dist.get("p50_hours") or _MIN_DURATION_HOURS) + permit_lead_hours,
            _MIN_DURATION_HOURS,
        )
        pert = schedule_network.pert
        modified_pert = self._build_modified_pert(
            pert, emergent_task_id, seed_dur, after_task_id, before_task_id
        )

        sampled_distribution = self._sampled_distribution(duration_dist)
        sampler = self._build_duration_sampler(duration_dist, permit_lead_hours, seed=seed)

        project_durations: List[float] = []
        on_cp_count = 0

        if hasattr(modified_pert, "set_durations"):
            # Efficient LOGOS path: mutate durations in-place, regenerate CPM.
            for _ in range(n_runs):
                sampled_dur = sampler()
                modified_pert.set_durations({emergent_task_id: sampled_dur})
                modified_pert.resetInfo()
                modified_pert.generateInfo()
                project_durations.append(modified_pert.getProjectDuration())
                emergent_act = modified_pert.task_to_activity.get(emergent_task_id)
                if emergent_act and emergent_act in modified_pert.infoDict:
                    slack = modified_pert.infoDict[emergent_act].get("slack", 999.0)
                    if abs(slack) <= _FLOAT_EPSILON:
                        on_cp_count += 1
        else:
            # Safe fallback: clone Pert on every iteration.
            for _ in range(n_runs):
                sampled_dur = sampler()
                scenario_pert = self._build_modified_pert(
                    pert, emergent_task_id, sampled_dur,
                    after_task_id, before_task_id,
                )
                project_durations.append(scenario_pert.getProjectDuration())
                emergent_act = scenario_pert.task_to_activity.get(emergent_task_id)
                if emergent_act and emergent_act in scenario_pert.infoDict:
                    slack = scenario_pert.infoDict[emergent_act].get("slack", 999.0)
                    if abs(slack) <= _FLOAT_EPSILON:
                        on_cp_count += 1

        LOGGER.debug(
            "Stage E MC: %d samples for task '%s' (duration from %s; permit_lead=%.1f h).",
            n_runs, emergent_task_id, _describe_sampled(sampled_distribution),
            permit_lead_hours,
        )
        return _SimResult(
            project_durations=project_durations,
            on_cp_count=on_cp_count,
            n_runs=n_runs,
            emergent_task_id=emergent_task_id,
            sampled_distribution=sampled_distribution,
        )

    def _run_3scenario_proxy(
        self,
        schedule_network: _ScheduleNetwork,
        insertion_point: JsonDict,
        duration_dist: JsonDict,
        *,
        permit_lead_hours: float = 0.0,
    ) -> _SimResult:
        """3-scenario deterministic proxy (p50 / p80 / p90).

        Used when ``config.monte_carlo_runs < 10`` — lightweight alternative
        for backwards-compatible tests and low-latency scoring contexts.
        ``_compute_cp_metrics()`` detects fewer than 10 samples and maps
        the three values directly to estimated_new_cp / p80_cp / p90_cp.
        """
        emergent_task_id = insertion_point.get("emergent_task_id", "EA_MC")
        after_task_id = insertion_point.get("after_task_id")
        before_task_id = insertion_point.get("before_task_id")

        p50: float = duration_dist.get("p50_hours") or 0.0
        p80: float = duration_dist.get("p80_hours") or p50
        p90: float = duration_dist.get("p90_hours") or p80

        def _clamp(val: float, label: str) -> float:
            if val < _MIN_DURATION_HOURS:
                LOGGER.warning(
                    "Stage E: duration scenario %s=%.4f h is below minimum "
                    "floor (%.1f h); clamping. Check analog index for "
                    "zero/negative actual_duration_hours entries.",
                    label, val, _MIN_DURATION_HOURS,
                )
                return _MIN_DURATION_HOURS
            return val

        p50 = _clamp(p50, "p50")
        p80 = _clamp(p80, "p80")
        p90 = _clamp(p90, "p90")

        effective_scenarios = (
            p50 + permit_lead_hours,
            p80 + permit_lead_hours,
            p90 + permit_lead_hours,
        )

        pert = schedule_network.pert
        project_durations: List[float] = []
        on_cp_count = 0

        for scenario_dur in effective_scenarios:
            if scenario_dur <= 0:
                continue
            scenario_pert = self._build_modified_pert(
                pert, emergent_task_id, scenario_dur,
                after_task_id, before_task_id,
            )
            project_durations.append(scenario_pert.getProjectDuration())
            emergent_act = scenario_pert.task_to_activity.get(emergent_task_id)
            if emergent_act and emergent_act in scenario_pert.infoDict:
                slack = scenario_pert.infoDict[emergent_act].get("slack", 999.0)
                if abs(slack) <= _FLOAT_EPSILON:
                    on_cp_count += 1

        LOGGER.debug(
            "Stage E MC: 3-scenario proxy "
            "(p50=%.1f h, p80=%.1f h, p90=%.1f h).", p50, p80, p90
        )
        return _SimResult(
            project_durations=project_durations,
            on_cp_count=on_cp_count,
            n_runs=len(project_durations),
            emergent_task_id=emergent_task_id,
        )

    def _sampled_distribution(self, duration_dist: JsonDict) -> JsonDict:
        """The distribution the CPM Monte Carlo draws the job's duration from.

        With ``duration_sampling="stage_d"`` (default): Stage D's
        ``sampling_distribution``, or one rebuilt from its percentiles (the
        same distribution an injected engine is sent).  With
        ``"lognormal_fit"``, when nothing can be rebuilt, or when Stage D's
        distribution cannot be sampled (logged): a lognormal fitted
        to Stage D's numbers (earlier behaviour), in priority order

        1. ``mean_hours`` + ``std_hours``: method of moments;
        2. ``p50_hours`` + ``p80_hours``: sigma from the 80th percentile;
        3. ``p50_hours`` + ``p90_hours``: sigma from the 90th percentile;
        4. ``p50_hours`` only: sigma 0.10 (nearly a point).

        Args:
            duration_dist: Stage D's ``duration_distribution``.

        Returns:
            A distribution in the scheduler's JSON form, with ``source``
            saying where it came from.
        """
        if self.config.duration_sampling == "stage_d":
            sd = _engine.sampling_distribution_for(duration_dist)
            if sd is not None:
                try:
                    _engine.make_sampler(sd, np.random.default_rng(0))
                    return sd
                except ValueError as exc:
                    LOGGER.warning(
                        "Stage E: Stage D's sampling_distribution cannot be sampled "
                        "(%s); fitting a lognormal to its percentiles instead.", exc)

        p50 = max(
            duration_dist.get("p50_hours") or _MIN_DURATION_HOURS,
            _MIN_DURATION_HOURS,
        )
        p80 = duration_dist.get("p80_hours")
        p90 = duration_dist.get("p90_hours")
        mean = duration_dist.get("mean_hours")
        std = duration_dist.get("std_hours")

        if mean is not None and mean > 0 and std is not None and std > 0:
            # Method-of-moments: Var[X] = (exp(σ²) - 1) · E[X]²
            sigma = math.sqrt(math.log(1.0 + (std / mean) ** 2))
            mu = math.log(mean) - sigma ** 2 / 2.0
            basis = "mean_std"
        elif p80 is not None and p80 > p50:
            mu = math.log(p50)
            sigma = (math.log(p80) - mu) / _engine.Z80
            basis = "p50_p80"
        elif p90 is not None and p90 > p50:
            mu = math.log(p50)
            sigma = (math.log(p90) - mu) / _engine.Z90
            basis = "p50_p90"
        else:
            mu = math.log(p50)
            sigma = 0.10
            basis = "p50_only"
        sigma = max(sigma, 0.01)  # safety floor against degenerate inputs
        return {"type": "lognormal", "median": math.exp(mu), "sigma": sigma,
                "source": f"stage_e_lognormal_fit:{basis}"}

    def _build_duration_sampler(
        self,
        duration_dist: JsonDict,
        permit_lead_hours: float = 0.0,
        seed: Optional[int] = None,
    ) -> Callable[[], float]:
        """Return a callable that draws one duration sample (hours) per call.

        Draws from :meth:`_sampled_distribution`.  ``permit_lead_hours`` is
        added to every sample so that the approval overhead is always included
        in the effective task duration fed to the CPM engine.  Samples below
        ``_MIN_DURATION_HOURS`` are clamped.  The generator is seeded so audit
        replay and regression tests are reproducible; the seed is derived from
        ``run_id`` when not configured.

        Args:
            duration_dist: Stage D's ``duration_distribution``.
            permit_lead_hours: Fixed overhead added to every sample.
            seed: Seed for the random generator.

        Returns:
            A function of no arguments returning one sampled duration.
        """
        rng = np.random.default_rng(seed)
        draw = _engine.make_sampler(self._sampled_distribution(duration_dist), rng)

        def _sample() -> float:
            return max(draw() + permit_lead_hours, _MIN_DURATION_HOURS)

        return _sample

    def _compute_cp_metrics(
        self,
        sim_result: _SimResult,
        baseline_cp_hours: float,
        locked_baseline_cp_hours: Optional[float] = None,
        locked_baseline_start: Optional[datetime] = None,
        working_start: Optional[datetime] = None,
    ) -> JsonDict:
        """Compute project-level CP impact metrics from the simulation result.

        When the MC proxy provides only 3 scenarios (p50/p80/p90), the values
        map directly:
            estimated_new_cp_hours  — scenario[0]  (p50 run)
            p80_cp_hours            — scenario[1]  (p80 run)
            p90_cp_hours            — scenario[2]  (p90 run)
            cp_drag_hours           — max(0, estimated_new_cp - baseline_cp)
            cp_sensitivity_score    — fraction of scenarios where emergent
                                      task was on CP (0 / 0.33 / 0.67 / 1.0)

        When locked_baseline_cp_hours is provided (baseline locking enabled),
        additional variance fields are computed:
            schedule_variance_hours — baseline_cp_hours - locked_baseline_cp_hours
                                      Positive means the outage has already slipped
                                      from the original kickoff plan before this
                                      activity is considered.
            total_overrun_hours     — max(0, estimated_new_cp - locked_baseline_cp_hours)
                                      Total slip vs. original plan after insertion.
            locked_baseline_finish  — ISO datetime of original planned outage finish.
            projected_finish_after_insertion
                                    — ISO datetime of projected finish after inserting
                                      the emergent activity (p50 scenario).

        When a full MC result is available (future RAVEN integration), the
        same fields are computed from the full distribution.
        """
        if not sim_result.project_durations:
            result: JsonDict = {
                "baseline_cp_hours": round(baseline_cp_hours, 2),
                "estimated_new_cp_hours": round(baseline_cp_hours, 2),
                "cp_drag_hours": 0.0,
                "cp_sensitivity_score": 0.0,
                "p80_cp_hours": round(baseline_cp_hours, 2),
                "p90_cp_hours": round(baseline_cp_hours, 2),
            }
            if locked_baseline_cp_hours is not None:
                result.update(
                    self._locked_baseline_fields(
                        baseline_cp_hours, baseline_cp_hours,
                        locked_baseline_cp_hours,
                        locked_baseline_start, working_start,
                    )
                )
            return result

        durs = sorted(sim_result.project_durations)
        # For a 3-scenario proxy the indices map to p50/p80/p90 directly;
        # for a full MC result numpy percentiles give the right values.
        if len(durs) >= 10:
            p50 = float(np.percentile(durs, 50))
            p80 = float(np.percentile(durs, 80))
            p90 = float(np.percentile(durs, 90))
        else:
            p50 = durs[0]
            p80 = durs[min(1, len(durs) - 1)]
            p90 = durs[min(2, len(durs) - 1)]

        cp_drag = max(0.0, p50 - baseline_cp_hours)
        sensitivity = (
            sim_result.on_cp_count / sim_result.n_runs
            if sim_result.n_runs > 0 else 0.0
        )

        result = {
            "baseline_cp_hours": round(baseline_cp_hours, 2),
            "estimated_new_cp_hours": round(p50, 2),
            "cp_drag_hours": round(cp_drag, 2),
            "cp_sensitivity_score": round(sensitivity, 4),
            "p80_cp_hours": round(p80, 2),
            "p90_cp_hours": round(p90, 2),
        }
        if locked_baseline_cp_hours is not None:
            result.update(
                self._locked_baseline_fields(
                    p50, baseline_cp_hours,
                    locked_baseline_cp_hours,
                    locked_baseline_start, working_start,
                )
            )
        return result

    @staticmethod
    def _locked_baseline_fields(
        estimated_new_cp: float,
        working_cp: float,
        locked_baseline_cp_hours: float,
        locked_baseline_start: Optional[datetime],
        working_start: Optional[datetime],
    ) -> JsonDict:
        """Compute schedule-variance fields relative to the locked baseline.

        Args:
            estimated_new_cp: p50 project duration after inserting the activity.
            working_cp: Current working-plan duration (pre-insertion).
            locked_baseline_cp_hours: Original kickoff plan duration.
            locked_baseline_start: Original planned start datetime.
            working_start: Current working-plan start datetime.
        """
        schedule_variance = round(working_cp - locked_baseline_cp_hours, 2)
        total_overrun = round(max(0.0, estimated_new_cp - locked_baseline_cp_hours), 2)

        locked_finish_iso: Optional[str] = None
        if locked_baseline_start is not None:
            locked_finish_iso = (
                locked_baseline_start
                + timedelta(hours=locked_baseline_cp_hours)
            ).isoformat()

        projected_finish_iso: Optional[str] = None
        if working_start is not None:
            projected_finish_iso = (
                working_start + timedelta(hours=estimated_new_cp)
            ).isoformat()

        return {
            "locked_baseline_cp_hours": round(locked_baseline_cp_hours, 2),
            "schedule_variance_hours": schedule_variance,
            "total_overrun_hours": total_overrun,
            "locked_baseline_finish": locked_finish_iso,
            "projected_finish_after_insertion": projected_finish_iso,
        }

    def _identify_displaced_tasks(
        self,
        schedule_network: _ScheduleNetwork,
        insertion_point: JsonDict,
        duration_hours: Optional[float],
    ) -> List[JsonDict]:
        """Find tasks downstream of the insertion point that would be delayed.

        Traverses successor edges from the insertion node in the modified Pert
        and collects tasks whose ES shifts by > 0 hours after the insertion.

        has_regulatory_constraint is matched from the task description.
        criticality_label comes from the task's float after the insertion
        (the same thresholds as the job's own label) and discipline from its
        crews (``_task_discipline``).  Milestones (START, END and any other
        zero-duration task) are never reported: they carry no work.
        """
        if not duration_hours or duration_hours <= 0:
            return []

        pert = schedule_network.pert
        after_task_id = insertion_point.get("after_task_id")
        before_task_id = insertion_point.get("before_task_id")
        emergent_task_id = insertion_point.get("emergent_task_id", "EA_DISPLACED")

        modified_pert = self._build_modified_pert(
            pert, emergent_task_id, duration_hours,
            after_task_id, before_task_id,
        )

        displaced: List[JsonDict] = []
        for act, new_info in modified_pert.infoDict.items():
            if act.name == emergent_task_id or act.name in _PLAN_MILESTONES:
                continue
            baseline_act = pert.task_to_activity.get(act.name)
            if baseline_act is None or baseline_act not in pert.infoDict:
                continue
            base_info = pert.infoDict[baseline_act]
            if (base_info.get("ef", 0.0) or 0.0) - (base_info.get("es", 0.0) or 0.0) \
                    <= _FLOAT_EPSILON:
                continue  # a milestone: no work to displace

            new_es = new_info.get("es", 0.0)
            old_es = pert.infoDict[baseline_act].get("es", 0.0)
            shift = new_es - old_es

            if shift > _FLOAT_EPSILON:
                description = getattr(act, "description", None) or act.name
                new_float = float(new_info.get("slack", 0.0) or 0.0)
                if new_float <= _FLOAT_EPSILON:
                    label = "critical"
                elif new_float <= self.config.near_critical_float_threshold_hours:
                    label = "near_critical"
                else:
                    label = "non_critical"
                displaced.append({
                    "task_id": act.name,
                    "description": description,
                    "es_shift_hours": round(shift, 2),
                    "new_float_hours": round(new_float, 2),
                    "criticality_label": label,
                    "discipline": _task_discipline(baseline_act),
                    # Populated from the task description using the same
                    # regulatory keyword patterns as Stage A intake.  A KG
                    # lookup would be more authoritative but requires a
                    # connected driver; description matching covers the
                    # common cases (TS, LCO, NRC, surveillance, hold point).
                    "has_regulatory_constraint": _has_regulatory_constraint(description),
                })

        displaced.sort(key=lambda x: x["es_shift_hours"], reverse=True)
        return displaced

    def _check_resource_conflicts(
        self,
        emergent_activity: JsonDict,
        insertion_point: JsonDict,
        schedule_network: _ScheduleNetwork,
    ) -> List[JsonDict]:
        """Check for crew, equipment, location, and vendor conflicts at the insertion point.

        Queries the LOGOS ResourcePool, EquipmentPool, and LocationPool at the
        proposed insertion window and compares against the emergent activity's
        required_resources, required_equipment, and location_id.

        Returns a list of conflict dicts (empty if no conflicts).
        """
        pert = schedule_network.pert

        proposed_start_iso = insertion_point.get("proposed_start")
        proposed_finish_iso = insertion_point.get("proposed_finish")
        if not proposed_start_iso or not proposed_finish_iso:
            return []

        start_dt = _parse_dt(proposed_start_iso)
        end_dt = _parse_dt(proposed_finish_iso)
        if start_dt is None or end_dt is None:
            return []

        conflicts: List[JsonDict] = []

        # ── Crew conflicts ────────────────────────────────────────────────────
        resource_pool = getattr(pert, "resource_pool", None)
        if resource_pool is not None:
            required_resources = emergent_activity.get("required_resources") or []
            # Infer from crew_size / discipline if structured list not available
            if not required_resources:
                crew_size = emergent_activity.get("crew_size")
                discipline = emergent_activity.get("discipline")
                if crew_size and discipline:
                    required_resources = [
                        {"skill_type": discipline.upper(), "crew_count": crew_size}
                    ]

            for req in required_resources:
                skill = req.get("skill_type") or req.get("discipline")
                needed = req.get("crew_count") or req.get("crew_size") or 1
                if not skill:
                    continue

                try:
                    available = resource_pool.get_availability_in_range(
                        skill, start_dt, end_dt
                    )
                except Exception:
                    LOGGER.debug(
                        "ResourcePool query failed for skill=%s; skipping.", skill
                    )
                    continue

                if available < needed:
                    conflicts.append({
                        "resource_type": "crew",
                        "conflict_type": "crew_unavailable",
                        "skill_type": skill,
                        "required": needed,
                        "available": available,
                        "shortfall": needed - available,
                        "window_start": proposed_start_iso,
                        "window_end": proposed_finish_iso,
                    })

        # ── Equipment conflicts ───────────────────────────────────────────────
        equipment_pool = getattr(pert, "equipment_pool", None)
        if equipment_pool is not None:
            for eq_req in emergent_activity.get("required_equipment") or []:
                eq_id = eq_req.get("equipment_id")
                qty_needed = eq_req.get("quantity_needed") or 1
                if not eq_id:
                    continue

                try:
                    available = equipment_pool.get_availability_in_range(
                        eq_id, start_dt, end_dt
                    )
                except Exception:
                    LOGGER.debug(
                        "EquipmentPool query failed for equipment_id=%s; skipping.", eq_id
                    )
                    continue

                if available < qty_needed:
                    conflicts.append({
                        "resource_type": "equipment",
                        "equipment_id": eq_id,
                        "required": qty_needed,
                        "available": available,
                        "shortfall": qty_needed - available,
                        "window_start": proposed_start_iso,
                        "window_end": proposed_finish_iso,
                    })

        # ── Location conflicts ────────────────────────────────────────────────
        location_pool = getattr(pert, "location_pool", None)
        location_id = emergent_activity.get("location_id")
        if location_pool is not None and location_id:
            try:
                capacity = location_pool.get_capacity_in_range(
                    location_id, start_dt, end_dt
                )
                max_tasks = capacity.get("max_tasks", 0) if capacity else 0
                if max_tasks == 0:
                    conflicts.append({
                        "resource_type": "location",
                        "location_id": location_id,
                        "required": 1,
                        "available": 0,
                        "shortfall": 1,
                        "note": "Location inaccessible or at capacity during insertion window.",
                        "window_start": proposed_start_iso,
                        "window_end": proposed_finish_iso,
                    })
            except Exception:
                LOGGER.debug(
                    "LocationPool capacity query failed for location_id=%s; skipping.", location_id
                )

            try:
                if location_pool.is_confined_space(location_id):
                    conflicts.append({
                        "resource_type": "location",
                        "location_id": location_id,
                        "required": 1,
                        "available": 1,
                        "shortfall": 0,
                        "note": "Confined space — confined space entry permit required.",
                        "window_start": proposed_start_iso,
                        "window_end": proposed_finish_iso,
                        "confined_space": True,
                    })
            except Exception:
                LOGGER.debug(
                    "LocationPool confined-space query failed for location_id=%s; skipping.",
                    location_id,
                )

        # ── Vendor conflict: is_vendor_supported flag ─────────────────────────
        if emergent_activity.get("is_vendor_supported"):
            # Conservative: flag as potential conflict if any crew conflict exists
            if conflicts:
                conflicts.append({
                    "resource_type": "vendor",
                    "skill_type": "VENDOR",
                    "required": 1,
                    "available": 0,
                    "shortfall": 1,
                    "note": "Vendor availability requires manual confirmation.",
                    "window_start": proposed_start_iso,
                    "window_end": proposed_finish_iso,
                })

        return conflicts

    def _assess_crew_continuity(
        self,
        emergent_activity: JsonDict,
        insertion_point: JsonDict,
        schedule_network: _ScheduleNetwork,
    ) -> JsonDict:
        """Assess shift-boundary, fatigue, and background-utilization risks.

        Unlike ``_check_resource_conflicts()`` — which answers the binary
        question "do we have enough crew?" — this method quantifies *how tight*
        the resource situation is and whether the insertion window crosses shift
        boundaries or extends into off-shift hours.

        Three sub-assessments are produced:

        Shift calendar:
            ``off_shift_overlap_hours`` — hours of the insertion window that
            fall outside the active shift.  Zero on 24/7 schedules.
            ``shift_boundary_conflict`` — True when a shift-start event
            (crew handover) falls inside the window; mid-job handovers
            require explicit work-package transfer.
            ``fatigue_risk`` — True when ``off_shift_overlap_hours`` exceeds
            ``config.fatigue_risk_off_shift_hours``.

        Background utilization (per skill type in the crew pool):
            For each skill: available crew (minimum over window) vs. the
            number of workers already committed to other tasks in that window
            (derived from the infoDict ES/EF).  Flags skills above the
            ``config.high_crew_utilization_threshold`` fraction.

        Returns a dict suitable for inclusion in the Stage E artifact as the
        ``crew_continuity`` key.  When no crew pool is attached to the Pert
        (e.g. CPM-only stub schedules) the method returns a minimal dict with
        ``available: false`` rather than raising.
        """
        pert = schedule_network.pert

        proposed_start_iso = insertion_point.get("proposed_start")
        proposed_finish_iso = insertion_point.get("proposed_finish")
        if not proposed_start_iso or not proposed_finish_iso:
            return {"available": False, "reason": "insertion window datetimes not set"}

        start_dt = _parse_dt(proposed_start_iso)
        end_dt = _parse_dt(proposed_finish_iso)
        if start_dt is None or end_dt is None or end_dt <= start_dt:
            return {"available": False, "reason": "could not parse insertion window datetimes"}

        shift_start_hour: int = getattr(pert, "shift_start_hour", 0)
        working_hours_per_day: int = getattr(pert, "working_hours_per_day", 24)

        # ── Shift calendar analysis ───────────────────────────────────────────
        off_shift_hours = _off_shift_overlap_hours(
            start_dt, end_dt, shift_start_hour, working_hours_per_day
        )
        boundary_conflict = _has_shift_boundary(
            start_dt, end_dt, shift_start_hour, working_hours_per_day
        )
        fatigue_risk = off_shift_hours > self.config.fatigue_risk_off_shift_hours

        # ── Background utilization ────────────────────────────────────────────
        crew_pool = getattr(pert, "crew_pool", None)
        utilization_by_skill: JsonDict = {}
        peak_skill: Optional[str] = None
        peak_pct: float = 0.0

        if crew_pool is not None and hasattr(crew_pool, "resources"):
            # Hours from project start that correspond to the insertion window
            base_dt: Optional[datetime] = None
            if hasattr(pert, "startTime") and pert.startTime:
                base_dt = _ensure_tz(pert.startTime)

            win_start_offset: Optional[float] = None
            win_end_offset: Optional[float] = None
            if base_dt is not None:
                win_start_offset = (start_dt - base_dt).total_seconds() / 3600.0
                win_end_offset = (end_dt - base_dt).total_seconds() / 3600.0

            # Committed crew per skill: tasks active during the insertion window
            committed_by_skill: Dict[str, int] = {}
            if win_start_offset is not None and win_end_offset is not None:
                for act, info in pert.infoDict.items():
                    es = info.get("es", 0.0)
                    ef = info.get("ef", 0.0)
                    # Overlap: task's [ES, EF) intersects window [win_start, win_end)
                    if es < win_end_offset and ef > win_start_offset:
                        for req in getattr(act, "required_resources", []):
                            skill = req.get("skill_type")
                            count = int(req.get("crew_count") or 0)
                            if skill:
                                committed_by_skill[skill] = (
                                    committed_by_skill.get(skill, 0) + count
                                )

            for skill in sorted(crew_pool.resources):
                try:
                    available = crew_pool.get_availability_in_range(
                        skill, start_dt, end_dt
                    )
                except Exception:
                    LOGGER.debug(
                        "Stage E crew_continuity: pool query failed for skill=%s", skill
                    )
                    continue

                committed = committed_by_skill.get(skill, 0)
                free = max(0, available - committed)
                util_pct = (
                    round(min(100.0, committed / available * 100.0), 1)
                    if available > 0 else 100.0
                )
                high_util = (
                    util_pct / 100.0 >= self.config.high_crew_utilization_threshold
                )
                utilization_by_skill[skill] = {
                    "available": available,
                    "committed": committed,
                    "free": free,
                    "utilization_pct": util_pct,
                    "high_utilization": high_util,
                }
                if util_pct > peak_pct:
                    peak_pct = util_pct
                    peak_skill = skill

        # ── Notes ─────────────────────────────────────────────────────────────
        notes: List[str] = []
        if boundary_conflict:
            notes.append(
                "Insertion window spans a shift handover; "
                "work package transfer to incoming crew must be planned."
            )
        if fatigue_risk:
            notes.append(
                f"Insertion window extends {off_shift_hours:.1f} h into off-shift hours "
                f"(threshold {self.config.fatigue_risk_off_shift_hours:.1f} h); "
                "verify crew availability or plan for overtime authorisation."
            )
        high_util_skills = [s for s, d in utilization_by_skill.items() if d["high_utilization"]]
        if high_util_skills:
            notes.append(
                "High crew utilization at insertion window for: "
                + ", ".join(high_util_skills)
                + f" (threshold ≥{self.config.high_crew_utilization_threshold * 100:.0f}%)."
            )

        return {
            "available": True,
            "off_shift_overlap_hours": round(off_shift_hours, 2),
            "shift_boundary_conflict": boundary_conflict,
            "fatigue_risk": fatigue_risk,
            "utilization_at_window": utilization_by_skill,
            "peak_utilization_skill": peak_skill,
            "peak_utilization_pct": round(peak_pct, 1),
            "notes": notes,
        }

    def _compute_confidence(
        self, duration_dist: JsonDict, schedule_network: _ScheduleNetwork,
        samples_run: Optional[int] = None,
    ) -> float:
        """Overall confidence in this assessment.

        Combines:
            - Duration distribution confidence_tier weight (0.60)
                data_supported=0.9 / sme_informed=0.6 / low_confidence=0.3
            - Schedule data completeness (0.30): fraction of tasks with
              complete ES/EF/slack data in the LOGOS infoDict.
            - Monte Carlo convergence (0.10): ratio of the samples actually
              run (the engine's count when an engine was used; 3 for the
              3-scenario proxy; 0 when nothing was sampled) to a baseline of
              500 that signals reasonable convergence.

        ``samples_run`` defaults to the configured run count (3 below 10).
        """
        tier = duration_dist.get("confidence_tier", "low_confidence")
        tier_score = _CONFIDENCE_SCORE.get(tier, 0.3)

        pert = schedule_network.pert
        info = pert.infoDict
        total = len(info)
        if total > 0:
            complete = sum(
                1 for d in info.values()
                if d.get("es") is not None
                and d.get("ef") is not None
                and d.get("slack") is not None
            )
            schedule_completeness = complete / total
        else:
            schedule_completeness = 0.5

        # When monte_carlo_runs < 10 the deterministic 3-scenario proxy ran, not
        # a real MC, so convergence credit reflects the 3 scenarios actually used
        # rather than the configured (unused) run count.
        if samples_run is not None:
            effective_runs = samples_run
        else:
            effective_runs = (
                self.config.monte_carlo_runs if self.config.monte_carlo_runs >= 10 else 3
            )
        mc_convergence = min(1.0, effective_runs / 500.0)

        return round(
            0.60 * tier_score
            + 0.30 * schedule_completeness
            + 0.10 * mc_convergence,
            4,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_modified_pert(
        self,
        pert: Any,
        task_id: str,
        duration_hours: float,
        after_task_id: Optional[str],
        before_task_id: Optional[str],
    ) -> Any:
        """Return an analysis copy of pert with the emergent activity inserted.

        Delegates to Pert.clone_for_analysis() for the copy and to
        Pert.insert_task() for the topology mutation, so that no Pert
        internals are touched directly from this stage.

        With a LOGOS Pert, ``insert_task`` keeps a lagged
        ``after_task -> before_task`` link instead of bypassing it, so the
        successor still waits for the lag and the drag at a lagged link is
        what the job adds beyond the lag, not its whole duration.  The CPM
        figures at lagged links depend on that LOGOS behaviour.
        """
        modified = pert.clone_for_analysis()
        modified.insert_task(
            {
                "task_id": task_id,
                "duration": duration_hours,
                "successors": [before_task_id] if before_task_id else [],
            },
            after_task_id=after_task_id,
            before_task_id=before_task_id,
        )
        modified.resetInfo()
        modified.generateInfo()
        return modified



# ---------------------------------------------------------------------------
# Module-level utility functions
# ---------------------------------------------------------------------------

def _off_shift_overlap_hours(
    start: datetime,
    end: datetime,
    shift_start_hour: int,
    working_hours_per_day: int,
) -> float:
    """Return the number of hours in [start, end) that fall outside the active shift.

    On a 24/7 schedule (``working_hours_per_day >= 24``) this is always 0.
    For partial-day schedules the shift runs daily from ``shift_start_hour``
    for ``working_hours_per_day`` hours; hours outside that window are counted.

    Scans in 1-hour increments from the first whole hour >= start to end,
    weighting each segment by the fraction that overlaps [start, end).
    This is straightforward and correct up to the nearest minute; a more
    sophisticated closed-form approach is not needed for this application.
    """
    if working_hours_per_day >= 24 or end <= start:
        return 0.0

    shift_end_hour = (shift_start_hour + working_hours_per_day) % 24

    def _in_shift(h: int) -> bool:
        if shift_start_hour < shift_end_hour:
            return shift_start_hour <= h < shift_end_hour
        # Midnight-crossing shift
        return h >= shift_start_hour or h < shift_end_hour

    total = 0.0
    # Snap back to the start of the hour containing `start`
    cursor = start.replace(minute=0, second=0, microsecond=0)
    while cursor < end:
        seg_start = max(cursor, start)
        seg_end = min(cursor + timedelta(hours=1), end)
        if not _in_shift(cursor.hour):
            total += (seg_end - seg_start).total_seconds() / 3600.0
        cursor += timedelta(hours=1)
    return total


def _has_shift_boundary(
    start: datetime,
    end: datetime,
    shift_start_hour: int,
    working_hours_per_day: int,
) -> bool:
    """Return True if a shift-start event falls strictly inside (start, end).

    On 24/7 schedules there are no shift boundaries; returns False.
    A shift-start event occurs once per day at ``shift_start_hour``; crossing
    this boundary mid-job requires a formal work-package handover.
    """
    if working_hours_per_day >= 24 or end <= start:
        return False

    # Walk day-by-day from the day containing `start`
    candidate = start.replace(
        hour=shift_start_hour, minute=0, second=0, microsecond=0
    )
    # Start from the current day; advance to the next occurrence if it's <= start
    if candidate <= start:
        candidate += timedelta(days=1)
    return candidate < end


def _has_regulatory_constraint(text: Optional[str]) -> bool:
    """Return True if *text* contains regulatory-constraint keywords.

    Mirrors the pattern set in stage_a_intake so that displaced tasks and
    other description-bearing artifacts can be enriched without a KG lookup.
    """
    if not text:
        return False
    return bool(_REGULATORY_KEYWORDS_RE.search(text))


def _parse_dt(iso_str: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 string to a timezone-aware datetime."""
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _ensure_tz(dt: datetime) -> datetime:
    """Return a timezone-aware datetime, assuming UTC if naive."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _default_phase_windows(
    outage_phase: str, total_hours: float
) -> Tuple[float, float]:
    """Map an outage phase label to an approximate (start, end) offset range.

    Used as a coarse filter when actual_start is unknown.
    Fractions based on typical nuclear refuelling outage phase ordering.
    """
    _PHASE_MAP: Dict[str, Tuple[float, float]] = {
        "shutdown":        (0.00, 0.10),
        "defueling":       (0.05, 0.25),
        "maintenance":     (0.20, 0.70),
        "refueling":       (0.20, 0.70),
        "inspection":      (0.30, 0.80),
        "testing":         (0.60, 0.90),
        "startup":         (0.80, 1.00),
        "power_ascension": (0.85, 1.00),
    }
    frac = _PHASE_MAP.get(outage_phase.lower(), (0.0, 1.0))
    return frac[0] * total_hours, frac[1] * total_hours


def _shift_insertion_times(
    insertion_point: JsonDict,
    lead_hours: float,
) -> JsonDict:
    """Return a new insertion_point dict with proposed_start and proposed_finish
    shifted forward by ``lead_hours``.

    If either ISO field is absent or unparseable the original value is kept
    unchanged (graceful degradation — the shift is best-effort).
    """
    if lead_hours <= 0:
        return insertion_point

    result = dict(insertion_point)
    delta = timedelta(hours=lead_hours)

    for key in ("proposed_start", "proposed_finish"):
        iso = insertion_point.get(key)
        if not iso:
            continue
        dt = _parse_dt(iso)
        if dt is not None:
            result[key] = (dt + delta).isoformat()

    return result


def _compute_permit_lead_time(
    execution_mode_flags: Dict[str, Any],
    *,
    rp_hold_hours: float,
    scaffold_hours: float,
    clearance_hours: float,
    mode: str = "max",
) -> JsonDict:
    """Compute the permit/approval lead time for an emergent activity.

    The lead time is the calendar overhead that must elapse *before* the
    activity can start — permits and approvals happen before the first wrench
    turn, not concurrently with the work.

    Args:
        execution_mode_flags: Dict with boolean keys ``has_rp_hold``,
            ``requires_scaffold``, ``has_clearance`` (all default False when
            absent — safe to pass an empty dict).
        rp_hold_hours: RP survey + ALARA briefing lead time (from config).
        scaffold_hours: Scaffold erection + inspection lead time (from config).
        clearance_hours: E/M LOTO procedure lead time (from config).
        mode: ``"max"`` (parallel permits, longest drives delay) or
              ``"sum"`` (sequential permits, all times added).

    Returns:
        Dict with keys:
            total_lead_hours        – effective delay before work can start
            rp_hold_hours           – contribution from RP hold (0 if inactive)
            scaffold_hours          – contribution from scaffold (0 if inactive)
            clearance_hours         – contribution from clearance (0 if inactive)
            start_adjusted          – True when total_lead_hours > 0
            combination_mode        – ``"max"`` or ``"sum"``
            notes                   – list of human-readable strings
    """
    flags = execution_mode_flags or {}
    rp_component    = rp_hold_hours  if flags.get("has_rp_hold")       else 0.0
    scaf_component  = scaffold_hours if flags.get("requires_scaffold")  else 0.0
    clear_component = clearance_hours if flags.get("has_clearance")     else 0.0

    components = [rp_component, scaf_component, clear_component]
    if mode == "sum":
        total = sum(components)
    else:  # "max" (default)
        total = max(components)

    notes: List[str] = []
    if rp_component > 0:
        notes.append(
            f"RP hold: {rp_component:.1f} h survey/briefing lead time required."
        )
    if scaf_component > 0:
        notes.append(
            f"Scaffold: {scaf_component:.1f} h erection/inspection lead time required."
        )
    if clear_component > 0:
        notes.append(
            f"Clearance/LOTO: {clear_component:.1f} h establishment lead time required."
        )
    if total > 0 and mode == "max":
        notes.append(
            f"Permits processed in parallel; critical path lead time = {total:.1f} h."
        )
    elif total > 0 and mode == "sum":
        notes.append(
            f"Permits processed sequentially; total lead time = {total:.1f} h."
        )

    return {
        "total_lead_hours": round(total, 2),
        "rp_hold_hours": round(rp_component, 2),
        "scaffold_hours": round(scaf_component, 2),
        "clearance_hours": round(clear_component, 2),
        "start_adjusted": total > 0,
        "combination_mode": mode,
        "notes": notes,
    }



