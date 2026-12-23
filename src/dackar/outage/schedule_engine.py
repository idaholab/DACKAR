"""
Schedule-engine interface for outage Stage E.

Stage E (:class:`~dackar.outage.stages.stage_e_schedule.ScheduleImpactAssessor`)
can hand the schedule-impact calculation to an injected *schedule engine*: an
object that inserts the emergent job into the outage plan and returns its
resource-constrained impact.  DACKAR defines the interface here and never
imports a scheduler; the implementation lives with the scheduler (LOGOS:
``CPM.dackar_adapter.LogosScheduleAdapter``) and is injected by the caller.
Without an engine, Stage E keeps its unconstrained critical-path calculation.

The request and response are plain JSON-ready dicts, so the contract can be
checked on both sides without sharing code.

Keep the two sides in step: the LOGOS implementation and its contract and
end-to-end tests are ``src/CPM/dackar_adapter.py`` and
``tests/unit_tests/CPM/test_dackar_adapter.py`` in LOGOS (the end-to-end tests
run this package's Stage E and are skipped where DACKAR is not installed).
DACKAR's own tests use a fake engine.  Change both repositories together.

Request::

    {
      "contract_version": "1.2",
      "outage_id": "RF-22",
      "schedule_version": "working",
      "emergent_task": {
        "task_id": "EA::ACT-1",
        "description": "...",
        "planned_duration_hours": 12.0,
        "duration_distribution": {...} | null,   # see below
        "required_resources": [{"skill_type": "MECH", "crew_count": 2}],
        "location_id": null
      },
      "insertion": {"after_task_id": "T11", "before_task_id": "END",
                    "lead_hours": 4.0, "earliest_start_hours": 30.0},
      "n_samples": 1000,
      "seed": 42
    }

========================================  ==============  ============================================
Request field                             Type / unit     Meaning
========================================  ==============  ============================================
``contract_version``                      str             Version of this contract
                                                          (``CONTRACT_VERSION``). Engines may ignore it.
``outage_id``                             str             Outage whose plan the engine loads.
``schedule_version``                      str             Plan version Stage E used (its
                                                          ``schedule_version_preference``). The engine
                                                          must load the same version, or its baseline
                                                          will not match Stage E's (Stage E notes a
                                                          resource-constrained baseline shorter than
                                                          its critical path).
``emergent_task.task_id``                 str             Id to give the inserted job.
``emergent_task.description``             str or null     Free text, for the engine's records.
``emergent_task.planned_duration_hours``  float, h, > 0   Duration of the job for
                                                          ``planned_finish_hours``: Stage D's P50 (P80
                                                          with ``use_p80_for_float_analysis``), not
                                                          the activity's own planned duration.
``emergent_task.duration_distribution``   object or null  What to sample (below).
``emergent_task.required_resources``      list            ``{"skill_type", "crew_count"}`` per crew;
                                                          empty when unknown.
``emergent_task.location_id``             str or null     Work location, when known.
``insertion.after_task_id``               str             Predecessor of the job.
``insertion.before_task_id``              str or null     Successor; null means none (the job ends on
                                                          the plan's finish).
``insertion.lead_hours``                  float, h, >= 0  Permit / approval lead time before the job
                                                          can start. Not included in the duration or
                                                          its distribution: the engine adds it as a
                                                          delay.
``insertion.earliest_start_hours``        float, h, >= 0  Optional: when the job can first start,
                                          or absent       from the outage start: its actual start
                                                          if work has begun, otherwise its detection
                                                          time (0 when found before the outage).
                                                          The lead time runs from it: the job starts
                                                          no earlier than this plus ``lead_hours``,
                                                          and no earlier than its predecessor's
                                                          finish plus ``lead_hours``. Absent when
                                                          Stage E has neither time.
``n_samples``                             int, >= 1       Samples to run.
``seed``                                  int             Seed, so a run can be replayed.
========================================  ==============  ============================================

Response::

    {
      "engine": "logos.CPM.dackar_adapter",
      "method": "resource_constrained_monte_carlo",
      "baseline_finish_hours": 319.0,
      "planned_finish_hours": 343.0,
      "finish_hours": {"p50": 343.0, "p80": 363.0, "p90": 363.0},
      "emergent_criticality": 1.0,
      "probability_of_meeting_baseline": 0.0,
      "n_samples": 1000,
      "n_incomplete": 0,
      "notes": [...]
    }

====================================  =================  ============================================
Response field                        Type / unit        Meaning
====================================  =================  ============================================
``engine`` (required)                 str                Engine name, recorded in provenance.
``method`` (required)                 str                One of ``RESPONSE_METHODS`` (the
                                                         ``cp_impact.method`` enum).
``baseline_finish_hours`` (required)  float, h, >= 0     Finish of the plan without the job.
``planned_finish_hours`` (required)   float, h, or null  Finish with the job at
                                                         ``planned_duration_hours``.
``finish_hours`` (required)           object, h          ``p50``, ``p80``, ``p90`` of the finish with
                                                         the job, in order. A percentile is null only
                                                         when the incomplete samples reach it (for
                                                         example P80 when more than 20% could not
                                                         finish); every higher one is then null too.
                                                         A null percentile with too few incomplete
                                                         samples to reach it is rejected.
``emergent_criticality`` (required)   float, [0, 1]      Fraction of the completed samples in which
                                                         the job is on the plan's resource-
                                                         constrained critical chain.
``probability_of_meeting_baseline``   float, [0, 1]      Optional: fraction of samples finishing by
                                                         ``baseline_finish_hours``.
``n_samples`` (required)              int, >= 1          Samples run; fewer than requested is noted.
``n_incomplete`` (required)           int                Samples that could not finish, in [0,
                                                         ``n_samples``].
``notes``                             list of str        Copied into Stage E's notes.
``contract_version``                  str                Optional: the contract version the engine
                                                         implements, as ``"<major>.<minor>"``. A
                                                         different major version is noted, not
                                                         rejected; anything else is rejected.
====================================  =================  ============================================

Finishes are hours from the outage start.  Engines may add keys.

Failure: an engine signals failure by raising an exception.  Stage E also
treats a response that :func:`validate_response` rejects as a failure.  In
both cases it falls back to its unconstrained critical-path calculation, adds
a note, and records ``provenance.schedule_engine_status = "failed"`` with the
error.

Planned schedule (optional)
---------------------------
An engine may also implement ``planned_schedule(outage_id, schedule_version)``
(:class:`PlannedScheduleProvider`), returning the plan's own
resource-constrained schedule without the job::

    {"finish_hours": 319.0,
     "tasks": {"T01": {"start_hours": 0.0, "finish_hours": 12.0}, ...}}

Hours are from the outage start; task ids are strings, the plan's own ids.
Stage E then chooses the insertion point on that schedule rather than the
critical-path one: the task active when the job can first start (its actual
start, otherwise its detection time), and "after the planned finish" against
``finish_hours``.  Recorded as ``insertion_point.schedule_basis =
"resource_constrained"``.

The schedule may leave tasks out, for example milestones or tasks the engine
could not schedule.  Stage E then chooses only among the tasks it lists, and
never places the job after a task it left out.  When none of its ids match the
plan's tasks, Stage E uses the critical-path schedule and says so.  A planned
finish earlier than the critical path is used, with a note.

:func:`validate_planned_schedule` checks the return value; an engine without
the method, or one that fails or returns something unusable, leaves Stage E on
the critical-path schedule with a note.  If the engine's assessment then fails,
Stage E chooses the insertion point again on the critical-path schedule, so
its fallback figures and its placement use the same schedule.

Duration distributions
----------------------
``duration_distribution`` uses the scheduler's JSON form, which Stage D writes
as ``historical_analogs.duration_distribution.sampling_distribution``::

    {"type": "empirical",   "values": [...], "weights": [...]}
    {"type": "three_point", "low": 8, "mid": 12, "high": 20,
                            "probabilities": [0.3, 0.4, 0.3]}
    {"type": "lognormal",   "p50": 12, "p80": 15}
    {"type": "lognormal",   "median": 12, "sigma": 0.25}

each with optional ``source`` and ``n_observations``.  Values are hours.
:func:`sampling_distribution_from_percentiles` builds one from Stage D's
percentiles when Stage D gave none, and :func:`make_sampler` draws from any
of them, so Stage E's own Monte Carlo uses the same distribution an engine
would.

What is sampled does not always reproduce the percentiles Stage D reports:

- **Empirical** (10 or more similar jobs): draws invert the weighted CDF of
  the past durations, while Stage D's percentiles use plotting positions,
  which sit further into the tail.  The sampled P50 / P80 / P90 are usually
  somewhat lower.
- **Three-point** (3 to 9 similar jobs): draws take only its three values, so
  every quantile above 0.70 is ``high``.  Its P50 and P90 match Stage D's;
  its P80 equals the P90.

:func:`sampled_percentiles` gives the percentiles a distribution actually
produces; Stage E reports them next to Stage D's and flags a difference.
"""
from __future__ import annotations

import math
import numbers
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

JsonDict = Dict[str, Any]

CONTRACT_VERSION = "1.2"
"""Version of the request / response contract.  1.1 adds
``contract_version`` and ``insertion.earliest_start_hours``; 1.2 adds the
optional ``planned_schedule`` method.  All are optional, so a 1.0 engine still
works (it ignores the earliest start, and Stage E places the job on the
critical-path schedule)."""

SWANSON_PROBABILITIES = (0.3, 0.4, 0.3)
"""Swanson's rule: P10 / P50 / P90 weighted 0.3 / 0.4 / 0.3."""

RESPONSE_REQUIRED_KEYS = (
    "engine", "method", "baseline_finish_hours", "planned_finish_hours",
    "finish_hours", "emergent_criticality", "n_samples", "n_incomplete",
)

RESPONSE_METHODS = ("resource_constrained_monte_carlo", "cpm_monte_carlo", "cpm_3scenario")
"""Values accepted for ``method`` (the ``cp_impact.method`` enum of
``schedule_impact_assessment.json``)."""

# Tolerance for comparing finishes in hours.
_HOURS_TOLERANCE = 1e-6

# A contract version: "<major>.<minor>", both non-negative integers.
_VERSION_RE = re.compile(r"\A\d+\.\d+\Z")


def _incomplete_to_reach(level: float, n_samples: int) -> int:
    """Fewest incomplete samples that can leave the ``level`` quantile unreached.

    Incomplete samples count as never finishing, so they fill the top of the
    sorted finishes.  The quantile is unreached once they take more than the
    top ``1 - level`` of the samples; one sample of slack allows for the
    engine's quantile convention.  Never below 1: with no incomplete sample
    every quantile is reached.
    """
    return max(1, math.floor((1.0 - level) * n_samples + 1e-9))

Z80 = 0.8416212335729143
"""Standard-normal quantile at 0.80 (lognormal fit from P50 and P80)."""

Z90 = 1.2815515655446004
"""Standard-normal quantile at 0.90 (lognormal fit from P50 and P90)."""

# Tolerance on the cumulative weight when inverting a weighted CDF, so a
# quantile that lands exactly on a step is not pushed to the next value by
# rounding.
_CDF_TOLERANCE = 1e-12


@runtime_checkable
class ScheduleImpactEngine(Protocol):
    """Computes the schedule impact of inserting one emergent job."""

    def assess_insertion(self, request: Mapping[str, Any]) -> JsonDict:
        """Insert the emergent job into the plan and return its impact.

        Args:
            request: The request described in the module docstring.

        Returns:
            The response described in the module docstring.

        Raises:
            Exception: Any exception means the engine failed; Stage E falls
                back to its critical-path calculation and records why.
        """


@runtime_checkable
class PlannedScheduleProvider(Protocol):
    """An engine that can also report the plan's own schedule (optional)."""

    def planned_schedule(self, outage_id: str, schedule_version: str) -> JsonDict:
        """The plan's resource-constrained schedule without the job.

        Args:
            outage_id: Outage whose plan to schedule.
            schedule_version: Plan version, as in the request.

        Returns:
            ``{"finish_hours": float, "tasks": {task_id: {"start_hours",
            "finish_hours"}}}``, hours from the outage start.

        Raises:
            Exception: Any exception means the schedule is unavailable; Stage
                E uses the critical-path schedule and says why.
        """


def validate_planned_schedule(schedule: Mapping[str, Any]) -> JsonDict:
    """Check a :meth:`PlannedScheduleProvider.planned_schedule` result.

    Args:
        schedule: The engine's return value.

    Returns:
        ``{"finish_hours": float, "tasks": {task_id: (start, finish)}}``
        with floats, for Stage E to use.

    The schedule may omit tasks (see the module docstring); only the tasks
    it lists are returned.

    Raises:
        ValueError: Not a mapping, no tasks, a task id that is not a string,
            a start or finish that is missing, not a finite non-negative
            number, or a finish before its start, or ``finish_hours`` before
            a task's finish.
    """
    if not isinstance(schedule, Mapping):
        raise ValueError(f"planned schedule must be a mapping; got {type(schedule).__name__}")
    tasks = schedule.get("tasks")
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("planned schedule needs a non-empty 'tasks' mapping")
    _check_number("planned schedule finish_hours", schedule.get("finish_hours"), minimum=0.0)
    finish = float(schedule["finish_hours"])
    out: Dict[str, "tuple[float, float]"] = {}
    for task_id, times in tasks.items():
        if not isinstance(task_id, str):
            raise ValueError(f"planned schedule task ids must be strings; got {task_id!r}")
        if not isinstance(times, Mapping):
            raise ValueError(f"planned schedule task {task_id!r} must be a mapping")
        start, end = times.get("start_hours"), times.get("finish_hours")
        _check_number(f"planned schedule {task_id}.start_hours", start, minimum=0.0)
        _check_number(f"planned schedule {task_id}.finish_hours", end, minimum=0.0)
        if float(end) < float(start) - _HOURS_TOLERANCE:
            raise ValueError(f"planned schedule {task_id}: finish {end} before start {start}")
        if float(end) > finish + _HOURS_TOLERANCE:
            raise ValueError(f"planned schedule {task_id}: finish {end} after the plan's "
                             f"finish_hours {finish}")
        out[task_id] = (float(start), float(end))
    return {"finish_hours": finish, "tasks": out}


def _check_number(name: str, value: Any, *, minimum: Optional[float] = None,
                  maximum: Optional[float] = None, allow_none: bool = False) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite number in range."""
    if value is None:
        if allow_none:
            return
        raise ValueError(f"{name} is null")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number; got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {value!r}")


def validate_response(
    response: Mapping[str, Any],
    *,
    n_samples_requested: Optional[int] = None,
    cpm_baseline_hours: Optional[float] = None,
) -> List[str]:
    """Check an engine response before Stage E uses it.

    Args:
        response: The engine's response (see the module docstring).
        n_samples_requested: Samples Stage E asked for; fewer is reported.
        cpm_baseline_hours: Unconstrained critical-path length of the plan; a
            resource-constrained baseline shorter than it is reported.

    Returns:
        Warnings for responses that are usable but worth a note (fewer
        samples than requested, a baseline shorter than the critical path,
        a ``contract_version`` with a different major version).

    Raises:
        ValueError: The response cannot be used: a required field is missing,
            has the wrong type, is not finite or out of range, the finish
            percentiles are out of order, a percentile is null although too
            few samples were incomplete to reach it, ``n_incomplete`` exceeds
            ``n_samples``, ``method`` is not a known value, ``notes`` is not
            a list of strings, or ``contract_version`` is not a
            ``"<major>.<minor>"`` string.  Stage E then falls back to its CPM
            calculation and says why.
    """
    if not isinstance(response, Mapping):
        raise ValueError(f"schedule engine response must be a mapping; got {type(response).__name__}")
    missing = [k for k in RESPONSE_REQUIRED_KEYS if k not in response]
    if missing:
        raise ValueError(f"schedule engine response is missing {missing}")
    finish = response["finish_hours"]
    if not isinstance(finish, Mapping) or not {"p50", "p80", "p90"} <= set(finish):
        raise ValueError("schedule engine response.finish_hours needs p50, p80 and p90")
    if not isinstance(response["engine"], str):
        raise ValueError(f"engine must be a string; got {response['engine']!r}")
    if response["method"] not in RESPONSE_METHODS:
        raise ValueError(f"method must be one of {RESPONSE_METHODS}; got {response['method']!r}")

    _check_number("baseline_finish_hours", response["baseline_finish_hours"], minimum=0.0)
    _check_number("planned_finish_hours", response["planned_finish_hours"], minimum=0.0,
                  allow_none=True)
    for q in ("p50", "p80", "p90"):
        _check_number(f"finish_hours.{q}", finish[q], minimum=0.0, allow_none=True)
    reached = [(q, float(finish[q])) for q in ("p50", "p80", "p90") if finish[q] is not None]
    for (qa, a), (qb, b) in zip(reached, reached[1:]):
        if a > b + _HOURS_TOLERANCE:
            raise ValueError(f"finish_hours.{qa} ({a}) is above finish_hours.{qb} ({b})")
    # A percentile that is not reached cannot be followed by one that is.
    seen_null = False
    for q in ("p50", "p80", "p90"):
        if finish[q] is None:
            seen_null = True
        elif seen_null:
            raise ValueError(f"finish_hours.{q} is set although a lower percentile is null")
    _check_number("emergent_criticality", response["emergent_criticality"],
                  minimum=0.0, maximum=1.0)
    _check_number("probability_of_meeting_baseline",
                  response.get("probability_of_meeting_baseline"),
                  minimum=0.0, maximum=1.0, allow_none=True)

    n_samples, n_incomplete = response["n_samples"], response["n_incomplete"]
    for name, value in (("n_samples", n_samples), ("n_incomplete", n_incomplete)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"{name} must be an integer; got {value!r}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1; got {n_samples}")
    if not 0 <= n_incomplete <= n_samples:
        raise ValueError(f"n_incomplete must be in [0, n_samples]; got {n_incomplete}")
    for q, level in (("p50", 0.50), ("p80", 0.80), ("p90", 0.90)):
        if finish[q] is None and n_incomplete < _incomplete_to_reach(level, n_samples):
            raise ValueError(
                f"finish_hours.{q} is null, but only {n_incomplete} of {n_samples} samples "
                f"were incomplete, too few to reach it"
            )
    notes = response.get("notes")
    if notes is not None and not (
        isinstance(notes, (list, tuple)) and all(isinstance(n, str) for n in notes)
    ):
        raise ValueError("notes must be a list of strings")

    version = response.get("contract_version")
    if version is not None and not (isinstance(version, str) and _VERSION_RE.match(version)):
        raise ValueError(f"contract_version must be a '<major>.<minor>' string; got {version!r}")

    warnings: List[str] = []
    if version is not None and version.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
        warnings.append(
            f"The schedule engine implements contract version {version}; Stage E "
            f"uses {CONTRACT_VERSION}."
        )
    if n_samples_requested is not None and n_samples < n_samples_requested:
        warnings.append(
            f"The schedule engine ran {n_samples} samples, fewer than the "
            f"{n_samples_requested} requested."
        )
    base = float(response["baseline_finish_hours"])
    if cpm_baseline_hours is not None and base < float(cpm_baseline_hours) - _HOURS_TOLERANCE:
        warnings.append(
            f"The engine's resource-constrained baseline ({base:.2f} h) is shorter "
            f"than the unconstrained critical path ({float(cpm_baseline_hours):.2f} h); "
            "check that the engine loaded the same plan version."
        )
    return warnings


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------

def _clean_samples(values: Sequence[Any], weights: Optional[Sequence[Any]],
                   ) -> "tuple[List[float], List[float]]":
    """Keep finite, positive durations; keep their weights when all usable.

    Weights are used only when every one is finite and non-negative and they
    sum to more than zero; otherwise every kept value weighs the same, so one
    NaN or negative weight cannot collapse or invert the quantiles.
    """
    vals = [float(v) for v in values]
    ws = [1.0] * len(vals) if weights is None else [float(x) for x in weights]
    if len(ws) != len(vals):
        raise ValueError(f"{len(vals)} values but {len(ws)} weights")
    kept = [(v, w) for v, w in zip(vals, ws) if math.isfinite(v) and v > 0]
    v_out = [v for v, _ in kept]
    w_out = [w for _, w in kept]
    if not all(math.isfinite(w) and w >= 0 for w in w_out) or sum(w_out) <= 0:
        w_out = [1.0] * len(v_out)
    return v_out, w_out


def weighted_quantile(values: Sequence[float], weights: Optional[Sequence[float]],
                      q: float) -> float:
    """Weighted quantile by the inverted weighted empirical CDF.

    Args:
        values: Durations in hours; non-finite and non-positive values are
            ignored.
        weights: One weight per value, or None for equal weights; unusable
            weights (non-finite, negative, all zero) fall back to equal.
        q: Quantile in [0, 1].

    Returns:
        The smallest value whose cumulative weight reaches ``q`` (always one
        of the values).

    Raises:
        ValueError: No finite positive value, or ``q`` outside [0, 1].
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1]; got {q!r}")
    vals, ws = _clean_samples(values, weights)
    if not vals:
        raise ValueError("weighted_quantile needs at least one finite positive value")
    v = np.asarray(vals, dtype=float)
    w = np.asarray(ws, dtype=float)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / w.sum()
    idx = int(np.searchsorted(cdf, q - _CDF_TOLERANCE, side="left"))
    return float(v[min(idx, len(v) - 1)])


def sampling_distribution_from_analogs(
    durations: Sequence[float],
    weights: Optional[Sequence[float]],
    *,
    empirical_min: int = 10,
    three_point_min: int = 3,
    source: str = "historical_analogs",
    p50: Optional[float] = None,
    p90: Optional[float] = None,
) -> Optional[JsonDict]:
    """Distribution for the scheduler, chosen by how many similar past jobs exist.

    ``empirical_min`` or more: the weighted past durations themselves.
    ``three_point_min`` to ``empirical_min - 1``: P10 / P50 / P90 with
    Swanson's 0.3 / 0.4 / 0.3.  Fewer: ``None`` (the caller falls back to the
    percentiles it reports, labelled as such).

    The three-point uses ``p50`` / ``p90`` (the percentiles the caller
    reports, Stage D's fitted values) as its middle and high values when
    given, so its sampled P50 and P90 match the numbers shown to the planner;
    its sampled P80 is the high value, i.e. the reported P90 (it is
    discrete), so it sits above the reported P80.  The low value is the
    weighted P10, capped at the middle.  Otherwise all three are weighted
    quantiles of the durations.  The empirical form's sampled percentiles
    are those of the inverted weighted CDF, usually somewhat below the
    plotting-position percentiles Stage D reports.  See
    :func:`sampled_percentiles`.

    Args:
        durations: Past durations in hours; non-finite and non-positive
            values are dropped (with their weights).
        weights: One relevance weight per duration, or None; unusable
            weights (non-finite, negative, all zero) fall back to equal.
        empirical_min: Fewest durations for the empirical form.
        three_point_min: Fewest durations for the three-point form.
        source: ``source`` written on the distribution.
        p50: Reported P50 to use as the three-point's middle value; ignored
            when not a finite positive number.
        p90: Reported P90 to use as the three-point's high value; ignored
            when not a finite positive number.

    Returns:
        The distribution in the scheduler's JSON form, or None with fewer
        than ``three_point_min`` usable durations.
    """
    vals, w = _clean_samples(durations, weights)
    if not vals or len(vals) < three_point_min:
        return None
    n = len(vals)
    if n >= empirical_min:
        total = sum(w)
        return {"type": "empirical", "values": [round(x, 4) for x in vals],
                "weights": [round(x / total, 6) for x in w],
                "source": source, "n_observations": n}
    low = weighted_quantile(vals, w, 0.10)
    mid = p50 if _positive_finite(p50) else weighted_quantile(vals, w, 0.50)
    high = p90 if _positive_finite(p90) else weighted_quantile(vals, w, 0.90)
    mid, high = float(mid), float(high)
    high = max(high, mid)
    low = max(min(low, mid), 0.0)
    return {"type": "three_point", "low": round(low, 4), "mid": round(mid, 4),
            "high": round(high, 4), "probabilities": list(SWANSON_PROBABILITIES),
            "source": source, "n_observations": n}


def _positive_finite(value: Any) -> bool:
    """True for a finite number above zero (not a bool)."""
    if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value)) and float(value) > 0


def sampling_distribution_from_percentiles(
    dist: Mapping[str, Any], *, source: Optional[str] = None,
) -> Optional[JsonDict]:
    """Distribution for the scheduler from Stage D's reported percentiles.

    Uses the first spread Stage D reports, so a known spread never becomes a
    single point:

    1. P80 above P50: a lognormal through P50 and P80;
    2. P90 above P50: a lognormal through P50 and P90 (``median`` and
       ``sigma``, ``source`` ending ``:p50_p90``);
    3. ``mean_hours`` and ``std_hours``: a lognormal with that mean and
       standard deviation (``source`` ending ``:mean_std``);
    4. otherwise a point at P50 (a three-point with equal values).

    Args:
        dist: Stage D's ``duration_distribution`` (``p50_hours``,
            ``p80_hours``, ``p90_hours``, ``mean_hours``, ``std_hours``,
            ``distribution_type``, ``sample_size``).
        source: ``source`` written on the distribution; by default
            ``stage_d_percentiles:<distribution_type>``.

    Returns:
        The distribution in the scheduler's JSON form; None when P50 is
        unknown, not finite or not positive.
    """
    p50 = dist.get("p50_hours")
    if not _positive_finite(p50):
        return None
    p50 = float(p50)
    p80, p90 = dist.get("p80_hours"), dist.get("p90_hours")
    mean, std = dist.get("mean_hours"), dist.get("std_hours")
    base = source or f"stage_d_percentiles:{dist.get('distribution_type') or 'unknown'}"
    out: JsonDict
    if _positive_finite(p80) and float(p80) > p50:
        out = {"type": "lognormal", "p50": p50, "p80": float(p80), "source": base}
    elif _positive_finite(p90) and float(p90) > p50:
        out = {"type": "lognormal", "median": p50,
               "sigma": (math.log(float(p90)) - math.log(p50)) / Z90,
               "source": f"{base}:p50_p90"}
    elif _positive_finite(mean) and _positive_finite(std):
        sigma = math.sqrt(math.log(1.0 + (float(std) / float(mean)) ** 2))
        out = {"type": "lognormal", "median": math.exp(math.log(float(mean)) - sigma ** 2 / 2.0),
               "sigma": sigma, "source": f"{base}:mean_std"}
    else:
        out = {"type": "three_point", "low": p50, "mid": p50, "high": p50,
               "probabilities": list(SWANSON_PROBABILITIES), "source": base}
    if dist.get("sample_size") is not None:
        out["n_observations"] = int(dist["sample_size"])
    return out


def sampled_percentiles(sd: Mapping[str, Any]) -> Dict[str, float]:
    """The P50 / P80 / P90 that draws from a JSON distribution produce.

    Exact, not estimated from draws: the weighted quantile for
    ``empirical``, the discrete quantile for ``three_point``, and the
    closed form for ``lognormal``.

    Args:
        sd: A distribution in the scheduler's JSON form.

    Returns:
        ``{"p50": ..., "p80": ..., "p90": ...}`` in hours.

    Raises:
        ValueError: The same distributions :func:`make_sampler` rejects.
    """
    kind = sd.get("type")
    levels = (("p50", 0.50), ("p80", 0.80), ("p90", 0.90))
    if kind == "empirical":
        vals = list(sd.get("values") or [])
        if not vals:
            raise ValueError("empirical distribution needs at least one value")
        arr = np.asarray(vals, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError("empirical distribution: values must be finite and >= 0")
        _probabilities(sd.get("weights"), len(vals), "empirical distribution")
        return {k: weighted_quantile(vals, sd.get("weights"), q) for k, q in levels}
    if kind == "three_point":
        vals = [_parameter(sd, k, positive=False) for k in ("low", "mid", "high")]
        p = _probabilities(sd.get("probabilities") or SWANSON_PROBABILITIES, 3,
                           "three_point distribution")
        cdf = np.cumsum(p)
        return {k: float(vals[min(int(np.searchsorted(cdf, q - _CDF_TOLERANCE)), 2)])
                for k, q in levels}
    if kind == "lognormal":
        if "median" in sd:
            mu = math.log(_parameter(sd, "median"))
            sigma = _parameter(sd, "sigma", positive=False)
        else:
            mu = math.log(_parameter(sd, "p50"))
            sigma = max((math.log(_parameter(sd, "p80")) - mu) / Z80, 0.0)
        return {"p50": math.exp(mu), "p80": math.exp(mu + Z80 * sigma),
                "p90": math.exp(mu + Z90 * sigma)}
    raise ValueError(f"unknown sampling distribution type {kind!r}")


def sampling_distribution_for(dist: Mapping[str, Any]) -> Optional[JsonDict]:
    """The distribution to sample for Stage D's estimate.

    Args:
        dist: Stage D's ``duration_distribution``.

    Returns:
        A copy of Stage D's ``sampling_distribution`` when present, otherwise
        :func:`sampling_distribution_from_percentiles`; None when neither
        exists.
    """
    sd = dist.get("sampling_distribution")
    if sd:
        return dict(sd)
    return sampling_distribution_from_percentiles(dist)


def _parameter(sd: Mapping[str, Any], key: str, *, positive: bool = True) -> float:
    """``sd[key]`` as a finite float (> 0, or >= 0), or a ValueError naming it."""
    if key not in sd or sd[key] is None:
        raise ValueError(f"{sd.get('type')} distribution needs '{key}'")
    value = float(sd[key])
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        bound = "> 0" if positive else ">= 0"
        raise ValueError(f"{sd.get('type')} distribution: '{key}' must be finite and "
                         f"{bound}; got {sd[key]!r}")
    return value


def _probabilities(raw: Optional[Sequence[Any]], n: int, what: str) -> np.ndarray:
    """Normalized probabilities, or a ValueError when they cannot be used."""
    p = np.asarray(raw if raw is not None else [1.0] * n, dtype=float)
    if p.shape != (n,):
        raise ValueError(f"{what}: expected {n} weights, got {p.size}")
    if not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError(f"{what}: weights must be finite, non-negative and not all zero")
    return p / p.sum()


def make_sampler(sd: Mapping[str, Any], rng: np.random.Generator) -> Callable[[], float]:
    """Return a callable drawing one duration (hours) from a JSON distribution.

    Args:
        sd: A distribution in the scheduler's JSON form (module docstring):
            ``empirical`` (``values`` >= 0, optional ``weights``),
            ``three_point`` (``low``, ``mid``, ``high`` >= 0, optional
            ``probabilities``, default
            Swanson's 0.3 / 0.4 / 0.3) or ``lognormal`` (``p50`` and ``p80``,
            or ``median`` and ``sigma``).  A three-point is discrete: every
            quantile above 0.70 of its draws is ``high``.
        rng: Random generator the draws come from.

    Returns:
        A function of no arguments returning one sampled duration.

    Raises:
        ValueError: Unknown ``type``, or a distribution that cannot be
            sampled: no values, unusable weights or probabilities, or a
            missing, non-finite or non-positive parameter.
    """
    kind = sd.get("type")
    if kind == "empirical":
        vals = np.asarray(sd.get("values") or [], dtype=float)
        if vals.size == 0:
            raise ValueError("empirical distribution needs at least one value")
        if not np.all(np.isfinite(vals)) or np.any(vals < 0):
            raise ValueError("empirical distribution: values must be finite and >= 0")
        p = _probabilities(sd.get("weights"), vals.size, "empirical distribution")
        return lambda: float(rng.choice(vals, p=p))
    if kind == "three_point":
        vals = np.asarray([_parameter(sd, k, positive=False)
                           for k in ("low", "mid", "high")], dtype=float)
        p = _probabilities(sd.get("probabilities") or SWANSON_PROBABILITIES, 3,
                           "three_point distribution")
        return lambda: float(rng.choice(vals, p=p))
    if kind == "lognormal":
        if "median" in sd:
            mu = math.log(_parameter(sd, "median"))
            if "sigma" not in sd or sd["sigma"] is None:
                raise ValueError("lognormal distribution with 'median' needs 'sigma'")
            sigma = float(sd["sigma"])
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError(f"lognormal distribution: 'sigma' must be finite and >= 0; "
                                 f"got {sd['sigma']!r}")
        else:
            mu = math.log(_parameter(sd, "p50"))
            sigma = max((math.log(_parameter(sd, "p80")) - mu) / Z80, 0.0)
        return lambda: float(rng.lognormal(mean=mu, sigma=sigma))
    raise ValueError(f"unknown sampling distribution type {kind!r}")


def required_resources(emergent_activity: Mapping[str, Any]) -> List[JsonDict]:
    """Crew requirements of the emergent job.

    Args:
        emergent_activity: The intake record.

    Returns:
        ``required_resources`` when given, otherwise one entry for
        ``discipline`` (upper-cased) with ``crew_size`` workers (one when
        unknown); an empty list when neither is known.
    """
    reqs = emergent_activity.get("required_resources") or []
    if reqs:
        return [dict(r) for r in reqs]
    discipline = emergent_activity.get("discipline")
    if discipline:
        return [{"skill_type": str(discipline).upper(),
                 "crew_count": int(emergent_activity.get("crew_size") or 1)}]
    return []


__all__ = [
    "ScheduleImpactEngine", "validate_response", "RESPONSE_REQUIRED_KEYS",
    "sampling_distribution_from_analogs", "sampling_distribution_from_percentiles",
    "sampling_distribution_for", "make_sampler", "weighted_quantile",
    "required_resources", "SWANSON_PROBABILITIES", "RESPONSE_METHODS", "Z80", "Z90",
]
