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
                    "lead_hours": 4.0},
      "n_samples": 1000,
      "seed": 42
    }

Response (required keys; engines may add more)::

    {
      "engine": "logos.CPM.dackar_adapter",
      "method": "resource_constrained_monte_carlo",
      "baseline_finish_hours": 319.0,   # plan without the job
      "planned_finish_hours": 343.0,    # plan with the job at its planned duration
      "finish_hours": {"p50": 343.0, "p80": 363.0, "p90": 363.0},  # null = not reached
      "emergent_criticality": 1.0,      # fraction of samples on the critical chain
      "n_samples": 1000,
      "n_incomplete": 0,
      "notes": [...]
    }

Finishes are hours from the outage start.

Duration distributions
----------------------
``duration_distribution`` uses the scheduler's JSON form, which Stage D writes
as ``historical_analogs.duration_distribution.sampling_distribution``::

    {"type": "empirical",   "values": [...], "weights": [...]}
    {"type": "three_point", "low": 8, "mid": 12, "high": 20,
                            "probabilities": [0.3, 0.4, 0.3]}
    {"type": "lognormal",   "p50": 12, "p80": 15}

each with optional ``source`` and ``n_observations``.
:func:`sampling_distribution_from_percentiles` builds one from Stage D's
percentiles when Stage D gave none, and :func:`make_sampler` draws from any
of them, so Stage E's own Monte Carlo uses the same distribution an engine
would.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

JsonDict = Dict[str, Any]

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

# Standard-normal quantile at 0.80 (lognormal fit from P50 and P80).
_Z80 = 0.8416212335729143


@runtime_checkable
class ScheduleImpactEngine(Protocol):
    """Computes the schedule impact of inserting one emergent job."""

    def assess_insertion(self, request: Mapping[str, Any]) -> JsonDict:
        """Return the response described in the module docstring."""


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
        samples than requested, a baseline shorter than the critical path).

    Raises:
        ValueError: The response cannot be used: a required field is missing,
            has the wrong type, is not finite or out of range, the finish
            percentiles are out of order, ``n_incomplete`` exceeds
            ``n_samples``, ``method`` is not a known value, or ``notes`` is
            not a list of strings.  Stage E then falls back to its CPM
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
    notes = response.get("notes")
    if notes is not None and not (
        isinstance(notes, (list, tuple)) and all(isinstance(n, str) for n in notes)
    ):
        raise ValueError("notes must be a list of strings")

    warnings: List[str] = []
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

def weighted_quantile(values: Sequence[float], weights: Optional[Sequence[float]],
                      q: float) -> float:
    """Weighted quantile by the inverted weighted empirical CDF (always a value)."""
    v = np.asarray(values, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / w.sum()
    idx = int(np.searchsorted(cdf, q - 1e-12, side="left"))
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

    ``p50`` / ``p90``: the percentiles the caller *reports* (Stage D's fitted
    values).  When given, the three-point uses them as its middle and high
    values, so the distribution sampled matches the numbers shown to the
    planner; the low value is the weighted P10, capped at the middle.
    Otherwise all three are weighted quantiles of the durations.
    """
    vals = [float(d) for d in durations]
    if not vals or len(vals) < three_point_min:
        return None
    w = [float(x) for x in weights] if weights is not None else [1.0] * len(vals)
    if any(x < 0 for x in w) or sum(w) <= 0:
        w = [1.0] * len(vals)
    n = len(vals)
    if n >= empirical_min:
        total = sum(w)
        return {"type": "empirical", "values": [round(x, 4) for x in vals],
                "weights": [round(x / total, 6) for x in w],
                "source": source, "n_observations": n}
    low = weighted_quantile(vals, w, 0.10)
    mid = float(p50) if p50 is not None else weighted_quantile(vals, w, 0.50)
    high = float(p90) if p90 is not None else weighted_quantile(vals, w, 0.90)
    high = max(high, mid)
    low = max(min(low, mid), 0.0)
    return {"type": "three_point", "low": round(low, 4), "mid": round(mid, 4),
            "high": round(high, 4), "probabilities": list(SWANSON_PROBABILITIES),
            "source": source, "n_observations": n}


def sampling_distribution_from_percentiles(
    dist: Mapping[str, Any], *, source: Optional[str] = None,
) -> Optional[JsonDict]:
    """Distribution for the scheduler from Stage D's reported percentiles.

    A lognormal through P50 and P80 when P80 > P50 (Stage E's earlier
    behaviour), otherwise a point at P50.  ``None`` when P50 is unknown.
    """
    p50 = dist.get("p50_hours")
    if p50 is None or not math.isfinite(float(p50)) or float(p50) <= 0:
        return None
    p50 = float(p50)
    p80 = dist.get("p80_hours")
    out: JsonDict
    if p80 is not None and float(p80) > p50:
        out = {"type": "lognormal", "p50": p50, "p80": float(p80)}
    else:
        out = {"type": "three_point", "low": p50, "mid": p50, "high": p50,
               "probabilities": list(SWANSON_PROBABILITIES)}
    out["source"] = source or f"stage_d_percentiles:{dist.get('distribution_type') or 'unknown'}"
    if dist.get("sample_size") is not None:
        out["n_observations"] = int(dist["sample_size"])
    return out


def sampling_distribution_for(dist: Mapping[str, Any]) -> Optional[JsonDict]:
    """Stage D's ``sampling_distribution`` if present, else one from its percentiles."""
    sd = dist.get("sampling_distribution")
    if sd:
        return dict(sd)
    return sampling_distribution_from_percentiles(dist)


def make_sampler(sd: Mapping[str, Any], rng: np.random.Generator) -> Callable[[], float]:
    """Return a callable drawing one duration (hours) from a JSON distribution."""
    kind = sd.get("type")
    if kind == "empirical":
        vals = np.asarray(sd["values"], dtype=float)
        w = np.asarray(sd.get("weights") or [1.0] * len(vals), dtype=float)
        p = w / w.sum()
        return lambda: float(rng.choice(vals, p=p))
    if kind == "three_point":
        vals = np.asarray([sd["low"], sd["mid"], sd["high"]], dtype=float)
        p = np.asarray(sd.get("probabilities") or SWANSON_PROBABILITIES, dtype=float)
        p = p / p.sum()
        return lambda: float(rng.choice(vals, p=p))
    if kind == "lognormal":
        if "median" in sd:
            mu, sigma = math.log(float(sd["median"])), float(sd["sigma"])
        else:
            mu = math.log(float(sd["p50"]))
            sigma = (math.log(float(sd["p80"])) - mu) / _Z80
        sigma = max(sigma, 0.0)
        return lambda: float(rng.lognormal(mean=mu, sigma=sigma))
    raise ValueError(f"unknown sampling distribution type {kind!r}")


def required_resources(emergent_activity: Mapping[str, Any]) -> List[JsonDict]:
    """Crew requirements of the emergent job: the structured list when given,
    otherwise ``discipline`` with ``crew_size`` workers (one when unknown)."""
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
    "required_resources", "SWANSON_PROBABILITIES",
]
