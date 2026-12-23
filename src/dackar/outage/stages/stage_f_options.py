"""
Stage F — Insertion Option Generator.

Responsibilities:
    1. Generate a candidate set of options for handling the emergent activity
       (insert_now, defer_to_post_outage, defer_within_outage, pre_outage_staging,
       add_contingency_buffer, parallel_execution, scope_reduction,
       escalate_to_management).
    2. Assess feasibility of each option (resource availability, dependency
       constraints, technical limitations).
    3. Check regulatory clearance for each option against the regulatory_drivers
       identified in Stage A.  Options that would violate a TS surveillance,
       NRC commitment, or CAP commitment are marked regulatory_cleared=False
       and retained with a block reason (never silently dropped).
    4. Score each option with a composite risk score.
    5. Rank and select the recommended option (top feasible + regulatory-cleared
       by risk score).

Output schema: outage/schemas/insertion_options.json

This is the only pipeline stage with no direct reuse target from RCA —
the option generation and ranking logic is unique to outage decision support.
The scoring pattern is adapted from RuleBasedCausalityEngineV31 but the
dimensions are entirely different.

Scoring dimensions for each option (lower total = lower risk = better):
    cp_impact       (0.35) — normalised CP drag hours; 0.0 for defer/escalate
    confidence      (0.15) — 1 − option_confidence; high confidence → low risk
    resource_ready  (0.20) — 0.0 if no resource conflicts, 1.0 if conflicts present
    causal_urgency  (0.20) — action options: 1 − urgency (urgency to act lowers
                              risk of acting); non-action options: urgency
                              (urgency to act increases risk of not acting)
    cost            (0.10) — normalised total_cost_usd (labour + schedule extension
                              + crash premium) across all candidate options
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dackar.outage import policy as _policy

LOGGER = logging.getLogger(__name__)

JsonDict = Dict[str, Any]

# Option type constants
_INSERT_NOW = "insert_now"
_DEFER = "defer_to_post_outage"
_DEFER_IN_OUTAGE = "defer_within_outage"
_PRE_STAGE = "pre_outage_staging"
_CONTINGENCY = "add_contingency_buffer"
_PARALLEL = "parallel_execution"
_SCOPE_REDUCTION = "scope_reduction"
_ESCALATE = "escalate_to_management"

# Option types whose value depends on a computed critical-path impact. When
# cp_impact is unavailable (unknown duration) their confidence is capped so a
# spurious 0-drag estimate cannot make them rank as a cheap, confident choice
# (PR#77 [0]).
_CP_DEPENDENT_OPTION_TYPES = frozenset({_INSERT_NOW, _PARALLEL, _CONTINGENCY})
_CP_UNAVAILABLE_CONFIDENCE_CAP = 0.40

# Scoring weights
_W_CP_IMPACT = 0.35
_W_CONFIDENCE = 0.15
_W_RESOURCE = 0.20
_W_URGENCY = 0.20
_W_COST = 0.10

# Non-action option types — for these, high causal urgency increases risk.
# defer_within_outage is NOT one: the work is still done in this outage, so
# waiting gains nothing a low-urgency posture could reward.  Scored as an
# action, it ties with insert_now on urgency and wins only on its own merits
# (for example a crew conflict it clears).
_NON_ACTION_TYPES = {_DEFER, _ESCALATE}

# Regulatory driver types that prohibit deferral WITHIN the outage.
# Work deferred within the outage is still completed before restart, so the
# "complete this outage" constraints (TS surveillance, NRC commitment, license
# basis inspection) do not block it; a hold point does, because the outage
# cannot pass the hold point until this work is done.
_IN_OUTAGE_DEFER_PROHIBITED_TYPES = {"hold_point"}

# Float (hours) below which an in-outage deferral has no room to move.
_FLOAT_EPSILON = 1e-6

# Stage E's cp_impact.method when a resource-constrained schedule engine gave
# the impact.  Float, displaced tasks and conflicts are then still measured on
# the unconstrained network, so option texts say so.
_RC_METHOD = "resource_constrained_monte_carlo"

# Plan milestones that are never real work to run in parallel with.  Ids are
# compared after stripping spaces and ignoring case ("End", " END").
_PLAN_MILESTONES = {"START", "END"}

# A P80 / P90 delay at or below this is treated as none: it would print as
# "0.0 h" in the texts, and is within the engine's sampling noise.
_TAIL_EPSILON = 0.05


def _is_plan_milestone(task: JsonDict) -> bool:
    """True when a displaced task is one of the plan's START / END milestones.

    Args:
        task: A displaced task from Stage E.

    Returns:
        Whether its id, stripped and upper-cased, is START or END.
    """
    return str(task.get("task_id", "")).strip().upper() in _PLAN_MILESTONES


def _tail_delays(cp_impact: JsonDict) -> Tuple[Optional[float], Optional[float]]:
    """P80 and P90 delay of the outage finish over the baseline, in hours.

    The median delay is ``cp_drag_hours``; a job can have none at the median
    and still delay the outage in a fifth or a tenth of the samples.

    Args:
        cp_impact: Stage E's ``cp_impact`` block.

    Returns:
        ``(p80_delay, p90_delay)``, each at least 0.  Each is ``None`` when the
        percentile or the baseline is not given (for example, the engine's
        P90 is not reached because samples cannot finish).
    """
    base = cp_impact.get("baseline_cp_hours")

    def delay(key: str) -> Optional[float]:
        value = cp_impact.get(key)
        if value is None or base is None:
            return None
        return max(0.0, float(value) - float(base))

    return delay("p80_cp_hours"), delay("p90_cp_hours")


def _p80_unreached(cp_impact: JsonDict) -> bool:
    """True when the engine reached the P50 finish but not the P80.

    More than one resource-constrained sample in five could not finish, so
    the P80 finish is unknown and cannot be shown not to move.

    Args:
        cp_impact: Stage E's ``cp_impact`` block.

    Returns:
        Whether the method is the resource-constrained engine, the P50 finish
        (``estimated_new_cp_hours``) is known, and ``p80_cp_hours`` is null.
    """
    return (cp_impact.get("method") == _RC_METHOD
            and not cp_impact.get("cp_impact_unavailable")
            and cp_impact.get("estimated_new_cp_hours") is not None
            and cp_impact.get("p80_cp_hours") is None)


def _p80_moves(cp_impact: JsonDict) -> bool:
    """True when the P80 finish moves, or the engine did not reach it.

    Args:
        cp_impact: Stage E's ``cp_impact`` block.

    Returns:
        Whether the P80 delay is above :data:`_TAIL_EPSILON`, or the P80 was
        not reached (:func:`_p80_unreached`).
    """
    p80, _ = _tail_delays(cp_impact)
    return (p80 is not None and p80 > _TAIL_EPSILON) or _p80_unreached(cp_impact)


def _label_words(label: str) -> str:
    """A criticality label for text: ``"near_critical"`` -> ``"near-critical"``."""
    return str(label).replace("_", "-")


def _float_words(cp_impact: JsonDict) -> str:
    """How to name the float in option texts.

    Args:
        cp_impact: Stage E's ``cp_impact`` block.

    Returns:
        ``"float"``, or ``"float on the unconstrained network"`` when the
        resource-constrained engine gave the impact (float is then still
        measured on the critical-path network).
    """
    return ("float on the unconstrained network" if cp_impact.get("method") == _RC_METHOD
            else "float")


def _impact_clause(cp_impact: JsonDict, cp_drag_hours: float) -> str:
    """How the outage finish moves: the median, and the P80 / P90 tail when it differs.

    "no critical-path impact" is said only when neither the median nor the
    P80 / P90 finish moves, so an option text never contradicts the tail.
    Tail delays within :data:`_TAIL_EPSILON` of the median are not stated.

    Args:
        cp_impact: Stage E's ``cp_impact`` block.
        cp_drag_hours: The median delay (``cp_drag_hours``), in hours.

    Returns:
        A lower-case clause, for example ``"no critical-path impact at the
        median, but up to 79.0 h at P80 and 79.0 h at P90"``, or one saying
        which percentile finish the engine did not reach.
    """
    p80, p90 = _tail_delays(cp_impact)
    if cp_drag_hours > _FLOAT_EPSILON:
        head = f"{cp_drag_hours:.1f} h critical-path impact at the median"
    else:
        head = "no critical-path impact at the median"
    tail = [f"{d:.1f} h at {name}" for name, d in (("P80", p80), ("P90", p90))
            if d is not None and d > cp_drag_hours + _TAIL_EPSILON]
    if tail:
        return f"{head}, but up to {' and '.join(tail)}"
    if _p80_unreached(cp_impact):
        return f"{head}; the P80 and P90 finishes were not reached, so the tail is unknown"
    if p90 is None and cp_impact.get("p90_cp_hours") is None and cp_impact.get(
            "estimated_new_cp_hours") is not None and cp_impact.get("method") == _RC_METHOD:
        return f"{head}; the P90 finish was not reached, so the tail is unknown"
    if cp_drag_hours > _FLOAT_EPSILON:
        return f"{cp_drag_hours:.1f} h critical-path impact"
    return "no critical-path impact"

def _defer_within_infeasibility(
    intake_result: JsonDict,
    cp_impact: JsonDict,
    room: Optional[float],
    stage_label: str,
) -> Optional[str]:
    """Why the work cannot be deferred within the outage, or ``None``.

    The rules are listed in
    :meth:`InsertionOptionGenerator._generate_defer_within_outage`.

    Args:
        intake_result: Stage A's intake result (LCO clock, regulatory flag).
        cp_impact: Stage E's ``cp_impact`` block.
        room: Float left on the path after insertion, in hours (``None`` when
            unknown).
        stage_label: Stage E's criticality label for the work.

    Returns:
        The infeasibility reason, or ``None`` when the option is feasible.
    """
    active_lco = _policy.is_lco_active(intake_result) or bool(
        intake_result.get("has_regulatory_constraint")
        and _policy.lco_status(intake_result) not in {"", "not_applicable"}
    )
    p80_delay, _ = _tail_delays(cp_impact)
    if active_lco:
        return ("Active LCO entry is in effect — the work cannot wait for a "
                "later window in the outage.")
    if cp_impact.get("cp_impact_unavailable") or room is None:
        return ("The float left on the path after insertion is unknown, so a "
                "later window that does not extend the outage cannot be identified.")
    if room <= _FLOAT_EPSILON:
        return ("No float is left on the path after insertion — any later start "
                "would extend the outage.")
    if stage_label == "critical":
        # Stage E can mark the work critical despite float on the path (the
        # resource-constrained engine raises criticality when crew contention
        # moves the finish).  A later start cannot then be shown to avoid it.
        return ("Stage E reports that this work extends the outage even with "
                "float on its path, so a later window cannot be shown to avoid it.")
    if p80_delay is not None and p80_delay > _TAIL_EPSILON:
        return (f"With the work inserted, the outage finish moves by {p80_delay:.1f} h "
                f"at P80 (in at least one sample in five), although "
                f"{_float_words(cp_impact)} remains on its path, so a later window "
                "cannot be shown to avoid it.")
    if _p80_unreached(cp_impact):
        return ("With the work inserted, the P80 outage finish was not reached (more "
                "than one resource-constrained sample in five could not finish), so "
                "a later window cannot be shown to avoid extending the outage.")
    return None


def _defer_within_placement(
    insertion_point: JsonDict,
    resource_conflicts: List[JsonDict],
    room: float,
    float_words: str,
    cp_clause: str,
) -> Tuple[str, List[JsonDict], float]:
    """Where a feasible deferral within the outage starts, and its text.

    When the float is large enough to start the work after the last
    resource-conflict window ends, those conflicts are cleared.  Every
    conflict needs a readable window end: one that cannot be read could last
    past any later start, so the conflicts are then kept.

    Args:
        insertion_point: Stage E's insertion point (``proposed_start``).
        resource_conflicts: Stage E's conflicts over the insertion window.
        room: Float left on the path after insertion, in hours (positive).
        float_words: How to name the float (:func:`_float_words`).
        cp_clause: The outage-finish clause (:func:`_impact_clause`).

    Returns:
        ``(rationale, conflicts_left, shift_hours)``.
    """
    shift = 0.0
    start = _parse_dt(insertion_point.get("proposed_start"))
    window_known = True
    if resource_conflicts:
        ends = [_parse_dt(c.get("window_end")) for c in resource_conflicts]
        window_known = start is not None and all(e is not None for e in ends)
        if window_known:
            shift = max(0.0, (max(ends) - start).total_seconds() / 3600.0)
    if resource_conflicts and not window_known:
        return (
            f"Defer within the outage — schedule the work later in this "
            f"outage, within the {room:.1f} h of {float_words} left on its path; "
            f"{cp_clause}. The resource-conflict window cannot be read, so "
            f"the conflict(s) remain.",
            resource_conflicts, shift)
    if resource_conflicts and shift <= room + _FLOAT_EPSILON:
        return (
            f"Defer within the outage — start the work at least {shift:.1f} h "
            f"later, after the resource-conflict window, within the "
            f"{room:.1f} h of {float_words} left on its path; {cp_clause}.",
            [], shift)
    if resource_conflicts:
        return (
            f"Defer within the outage — the {room:.1f} h of {float_words} left on "
            f"its path is not enough to move past the {shift:.1f} h "
            f"resource-conflict window; the conflict(s) remain.",
            resource_conflicts, room)
    return (
        f"Defer within the outage — schedule the work later in this "
        f"outage, within the {room:.1f} h of {float_words} left on its path; "
        f"{cp_clause}.",
        resource_conflicts, shift)


# Regulatory driver types that prohibit deferral.
# Must match the driver_type enum in activity_intake_result.json.
# Note: defer_to_post_outage is also blocked when any driver has defer_prohibited=True;
# this set provides a secondary driver_type-based check for consistency.
_DEFER_PROHIBITED_TYPES = {
    "ts_surveillance",
    "nrc_commitment",
    "license_basis_inspection",
    "hold_point",
}

# Regulatory driver types that prohibit scope reduction.
# Scope reduction check does not have a defer_prohibited analogue, so this set
# is the sole gate. Must stay in sync with the driver_type enum.
_SCOPE_REDUCTION_PROHIBITED_TYPES = {
    "ts_surveillance",
    "license_basis_inspection",
}

# Duration distribution confidence tier → confidence float
_TIER_TO_CONFIDENCE: Dict[str, float] = {
    "data_supported": 0.85,
    "sme_informed":   0.65,
    "low_confidence": 0.40,
}

# Causal posture → urgency score used in the causal_urgency dimension
_POSTURE_TO_URGENCY: Dict[str, float] = {
    "supported":                0.80,   # strong causal history — urgency is high
    "contradicted_with_support": 0.75,  # positive evidence present but contradictions
                                        # require analyst review; treat as near-urgent
    "contradicted":             0.70,   # contradictions only, no strong support
    "partial":                  0.50,   # moderate evidence
    "weak":                     0.20,
    "insufficient_data":        0.40,   # neutral
    "not_assessed":             0.50,   # Stage C off (default): the urgency term
                                        # is identical for action and non-action
                                        # options, so it cannot change the ranking
}


@dataclass
class InsertionOptionConfig:
    """Configuration for Stage F."""

    max_options: int = 7
    """Maximum options to generate (one per built-in option type)."""

    include_infeasible_options: bool = True
    """Retain infeasible options with feasible=False and an infeasibility_reason
    so the outage manager can see why they were ruled out."""

    include_regulatory_blocked_options: bool = True
    """Retain regulatory-blocked options with regulatory_cleared=False and a
    block reason.  Hiding them would mask the constraint from the user."""

    escalate_if_cp_drag_exceeds_hours: float = 24.0
    """Automatically generate an escalate_to_management option if the
    insert_now CP drag exceeds this threshold."""

    escalate_decision_delay_hours: float = 4.0
    """Expected hours from escalation trigger to management decision.
    Added as a separate ``decision_latency_cost_usd`` line item in the
    escalate option cost estimate (and included in ``total_cost_usd``) to
    reflect the outage time consumed while waiting for approval.
    Override per-plant based on typical escalation turnaround time."""

    near_critical_float_threshold_hours: float = 8.0
    """Passed down from orchestrator config for option feasibility checks."""

    contingency_buffer_p_level: float = 0.80
    """Percentile to use for contingency buffer sizing.  p80 − p50 of the
    duration distribution sets the buffer width."""

    scope_reduction_fraction: float = 0.60
    """Fraction of the p50 duration estimate used for the scope-reduction option.
    Represents executing minimum required scope only (e.g. 60% of full scope)."""

    # ── Cost model parameters ─────────────────────────────────────────────────
    labor_rate_per_crew_hour: float = 150.0
    """Fully-loaded labour cost per crew-hour (USD).  Default 150 $/crew-hr is a
    reasonable US nuclear outage approximation; override per-plant."""

    outage_day_cost_per_hour: float = 50_000.0
    """Opportunity cost of one hour of additional outage duration (USD/hr).
    Typical range for PWR/BWR: $40k–$80k/hr depending on energy market and
    fuel-cycle position.  Used to price CP drag across all options."""

    crash_premium_multiplier: float = 1.50
    """Overtime / expedite premium applied to the labour cost of the
    ``parallel_execution`` option.  1.5 = 50% premium above standard rate."""

    default_crew_count: int = 2
    """Crew head-count used when Stage E crew_continuity data is unavailable.
    Applied to all options uniformly in that fall-back case."""

    scoring_weights: Dict[str, float] = field(default_factory=lambda: {
        "cp_impact":      _W_CP_IMPACT,
        "confidence":     _W_CONFIDENCE,
        "resource_ready": _W_RESOURCE,
        "causal_urgency": _W_URGENCY,
        "cost":           _W_COST,
    })


class InsertionOptionGenerator:
    """Concrete Stage F implementation.

    Args:
        config: Stage configuration.
        extra_option_generators: Optional list of domain-specific option generator
            callables to supplement the built-in seven option types.  Each callable
            receives the same keyword arguments as ``generate()`` and must return
            one of: a single ``JsonDict`` option, a ``List[JsonDict]`` of options
            (including an empty list to produce zero options), or ``None`` to opt
            out.  Results are appended to the candidate list before regulatory
            clearance, cost estimation, and scoring.

            Example::

                def partial_completion_option(
                    emergent_activity, intake_result, temporal_event_chain,
                    schedule_impact_assessment, historical_analogs, run_context,
                ) -> JsonDict:
                    ...

                generator = InsertionOptionGenerator(
                    extra_option_generators=[partial_completion_option]
                )
    """

    def __init__(
        self,
        config: Optional[InsertionOptionConfig] = None,
        extra_option_generators: Optional[List[Any]] = None,
    ) -> None:
        self.config = config or InsertionOptionConfig()
        self.extra_option_generators: List[Any] = list(extra_option_generators or [])

    def register_option_generator(self, fn: Any) -> None:
        """Register an additional option generator callable.

        Appended to ``extra_option_generators``; called on every ``generate()``
        invocation after the built-in option generators.
        """
        self.extra_option_generators.append(fn)

    # ── Protocol method ───────────────────────────────────────────────────────

    def generate(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        temporal_event_chain: JsonDict,
        schedule_impact_assessment: JsonDict,
        historical_analogs: JsonDict,
        run_context: JsonDict,
    ) -> JsonDict:
        """Execute Stage F for one emergent activity.

        Returns:
            InsertionOptions artifact conforming to
            outage/schemas/insertion_options.json.
        """
        run_id: str = run_context["run_id"]
        activity_id: str = emergent_activity["activity_id"]
        LOGGER.debug(
            "Stage F option generation for %s (run=%s)", activity_id, run_id
        )

        regulatory_drivers: List[JsonDict] = intake_result.get("regulatory_drivers", [])
        causal_posture: str = (
            temporal_event_chain.get("summary", {}).get("causal_posture", "insufficient_data")
        )

        # Generate all candidate options
        candidates: List[JsonDict] = []
        candidates.append(
            self._generate_insert_now(
                emergent_activity, intake_result, schedule_impact_assessment, historical_analogs
            )
        )
        candidates.append(
            self._generate_defer(
                emergent_activity, intake_result, schedule_impact_assessment
            )
        )
        candidates.append(
            self._generate_defer_within_outage(
                emergent_activity, intake_result, schedule_impact_assessment,
                historical_analogs,
            )
        )
        candidates.append(
            self._generate_contingency_buffer(
                emergent_activity, schedule_impact_assessment, historical_analogs
            )
        )
        candidates.extend(  # _generate_parallel_option returns [] or [option]
            self._generate_parallel_option(
                emergent_activity, schedule_impact_assessment, historical_analogs
            )
        )
        candidates.append(
            self._generate_scope_reduction(
                emergent_activity, schedule_impact_assessment, historical_analogs
            )
        )
        cp_drag = (
            schedule_impact_assessment.get("cp_impact", {}).get("cp_drag_hours", 0.0) or 0.0
        )
        # PR#78 [7] (option A): under the fail-closed regulatory/LCO/CP policy
        # Stage F must own the recommendation, so an escalate option must always
        # be available to recommend — not only when CP drag exceeds the
        # threshold.  Generate it whenever fail-closed OR the drag threshold is
        # crossed.  (Shared policy with Stage G via outage.policy.)
        fail_closed = _policy.is_fail_closed(intake_result, schedule_impact_assessment)
        if fail_closed or cp_drag > self.config.escalate_if_cp_drag_exceeds_hours:
            candidates.append(self._generate_escalate(
                emergent_activity, schedule_impact_assessment, intake_result=intake_result
            ))

        # Invoke any registered domain-specific option generators.
        # Each callable receives the full generate() keyword arguments and may
        # return a JsonDict, a List[JsonDict], or None.
        for extra_fn in self.extra_option_generators:
            try:
                result = extra_fn(
                    emergent_activity=emergent_activity,
                    intake_result=intake_result,
                    temporal_event_chain=temporal_event_chain,
                    schedule_impact_assessment=schedule_impact_assessment,
                    historical_analogs=historical_analogs,
                    run_context=run_context,
                )
                if result is None:
                    pass
                elif isinstance(result, list):
                    candidates.extend(result)
                else:
                    candidates.append(result)
            except Exception:  # noqa: BLE001
                LOGGER.warning(
                    "Stage F: extra_option_generator %r raised an exception — skipping",
                    getattr(extra_fn, "__name__", repr(extra_fn)),
                    exc_info=True,
                )

        # Check regulatory clearance for each option
        for option in candidates:
            cleared, block_reason = self._check_regulatory_clearance(
                option, regulatory_drivers, schedule_impact_assessment
            )
            option["regulatory_cleared"] = cleared
            option["regulatory_block_reason"] = block_reason

        # Compute cost estimates (parametric, pre-scoring)
        dist = historical_analogs.get("duration_distribution") or {}
        p50: float = float(dist.get("p50_hours") or 0.0)
        p80: float = float(dist.get("p80_hours") or p50)
        crew_count = self._resolve_crew_count(schedule_impact_assessment)
        for option in candidates:
            option["cost_estimate"] = self._compute_option_cost(
                option, p50=p50, p80=p80, crew_count=crew_count
            )

        # PR#77 [0]: when Stage E could not compute CP impact (unknown duration →
        # cp_impact_unavailable), the cp_drag_hours the option builders read as
        # `or 0.0` is NOT a real zero.  Lower the confidence of CP-dependent
        # options and note it, so a 0-drag/low-cost "insert now" does not rank as
        # a confident cheap choice.  Stage G separately blocks PROCEED/MONITOR and
        # forces analyst review in this case.
        cp_unavailable = bool(
            (schedule_impact_assessment.get("cp_impact") or {}).get("cp_impact_unavailable")
        )
        if cp_unavailable:
            for option in candidates:
                if option.get("option_type") in _CP_DEPENDENT_OPTION_TYPES:
                    option["confidence"] = min(
                        float(option.get("confidence") or 0.0), _CP_UNAVAILABLE_CONFIDENCE_CAP
                    )
                    note = (" Critical-path impact could not be computed "
                            "(unknown duration); schedule risk is unquantified.")
                    option["rationale"] = (option.get("rationale") or "") + note

        # Score and rank (cost normalisation uses all candidates)
        max_cost = max(
            (o["cost_estimate"]["total_cost_usd"] for o in candidates
             if o.get("cost_estimate")),
            default=1.0,
        ) or 1.0
        for option in candidates:
            option["risk_score"] = self._score_option(
                option, schedule_impact_assessment, historical_analogs, causal_posture,
                max_cost=max_cost,
            )

        options = self._rank_options(candidates)

        # I16: the schema requires at least one option (minItems: 1).  If ranking
        # filtered everything out (e.g. all options infeasible with
        # include_infeasible_options=False), fall back to an escalate option so a
        # valid artifact is always produced and Stage G sees an explicit escalation
        # rather than an empty list.
        if not options:
            LOGGER.warning(
                "Stage F (run=%s): no options survived ranking — emitting escalate fallback.",
                run_id,
            )
            # Run the fallback through the SAME clearance / cost / score steps as
            # every other candidate.  _make_option pre-creates
            # regulatory_cleared / risk_score / cost_estimate as None, so
            # setdefault() would be a no-op and the option would ship with None
            # values — failing schema validation and making _select_recommended
            # return INCONCLUSIVE instead of the escalation this block promises
            # (PR#78 [0]).
            fallback = self._generate_escalate(
                emergent_activity, schedule_impact_assessment, intake_result=intake_result
            )
            cleared, block_reason = self._check_regulatory_clearance(
                fallback, regulatory_drivers, schedule_impact_assessment
            )
            fallback["regulatory_cleared"] = cleared
            fallback["regulatory_block_reason"] = block_reason
            fallback["cost_estimate"] = self._compute_option_cost(
                fallback, p50=p50, p80=p80, crew_count=crew_count
            )
            fallback["risk_score"] = self._score_option(
                fallback, schedule_impact_assessment, historical_analogs, causal_posture,
                max_cost=max_cost,
            )
            options = [fallback]

        # PR#78 [7] (Change 2b): under fail-closed the recommendation must be a
        # defer/escalate option (Change 2).  _rank_options caps at max_options, so
        # if enough feasible+cleared options rank ahead, the escalate option built
        # above could be truncated out of `options`, leaving nothing valid to
        # recommend.  Guarantee one survives: if no defer/escalate option is left,
        # re-append the escalate candidate (already costed/cleared/scored in the
        # candidate pass) so `options` and `recommended_option_id` stay consistent.
        if fail_closed and not any(
            o.get("option_type") in (_DEFER, _ESCALATE) for o in options
        ):
            escalate = next(
                (c for c in candidates if c.get("option_type") == _ESCALATE), None
            )
            if escalate is not None and escalate not in options:
                options.append(escalate)

        # Select recommended option: under fail-closed, only defer/escalate are
        # recommendable (Change 2), so decision_status in Stage G derives from the
        # recommended option type and cannot contradict primary_recommendation.
        recommended_id = self._select_recommended(options, fail_closed=fail_closed)

        summary = self._build_ranking_summary(options)

        return {
            "activity_id": activity_id,
            "run_id": run_id,
            "generated_at": run_context.get("started_at", ""),
            "options": options,
            "recommended_option_id": recommended_id,
            "recommendation_confidence": self._recommendation_confidence(
                options, recommended_id, historical_analogs
            ),
            "min_cost_option_id": self._min_cost_option_id(options, fail_closed=fail_closed),
            "ranking_summary": summary,
            "provenance": {
                "generated_by": self.__class__.__name__,
                "run_id": run_id,
                "schedule_impact_assessment_id": schedule_impact_assessment.get("run_id"),
            },
        }

    # ── Option generators ─────────────────────────────────────────────────────

    def _generate_insert_now(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        schedule_impact: JsonDict,
        analogs: JsonDict,
    ) -> JsonDict:
        """Generate the insert_now option.

        Uses the schedule_impact_assessment insertion_point and float_analysis
        to set cp_impact_hours and criticality_label.

        feasible=True unless resource_conflicts are present and cannot be resolved.
        Resource conflicts make the option infeasible only when the conflict type
        is 'crew_unavailable' — tool/scaffold conflicts are usually resolvable
        within the window and are noted in the rationale rather than blocking.
        """
        float_analysis = schedule_impact.get("float_analysis") or {}
        cp_impact = schedule_impact.get("cp_impact") or {}
        insertion_point = schedule_impact.get("insertion_point") or {}
        resource_conflicts = schedule_impact.get("resource_conflicts") or []

        cp_drag_hours: float = float(cp_impact.get("cp_drag_hours") or 0.0)
        criticality_label: str = float_analysis.get("criticality_label", "non_critical")
        float_consumed: float = float(float_analysis.get("float_consumed_hours") or 0.0)

        # Duration confidence from analog distribution
        dist = analogs.get("duration_distribution") or {}
        confidence = _tier_confidence(dist.get("confidence_tier"))

        # Feasibility: hard crew conflicts make insertion infeasible
        hard_conflicts = [
            c for c in resource_conflicts
            if c.get("conflict_type") == "crew_unavailable"
        ]
        feasible = len(hard_conflicts) == 0
        infeasibility_reason: Optional[str] = None
        if not feasible:
            skills = ", ".join(c.get("skill_type", "?") for c in hard_conflicts)
            infeasibility_reason = (
                f"Crew unavailable for required skill(s): {skills}. "
                "Resolve crew conflict before inserting."
            )

        # Rationale
        if criticality_label == "critical":
            rationale = (
                f"Insert immediately on critical path; {cp_drag_hours:.1f} h CP drag expected. "
                f"Insertion point: {insertion_point.get('task_id', 'TBD')}."
            )
        elif criticality_label == "near_critical":
            impact = _impact_clause(cp_impact, cp_drag_hours)
            rationale = (
                f"Insert now — near-critical path; {float_consumed:.1f} h "
                f"{_float_words(cp_impact)} consumed"
                + ("" if impact == "no critical-path impact" else f"; {impact}")
                + ". Monitor closely."
            )
        elif criticality_label == "unknown":
            # Stage E could not label the work (its impact is unavailable):
            # neither the float consumed nor the drag can be stated.
            rationale = (
                "Insert now — the work's criticality is unknown, so the float it "
                "consumes and its critical-path impact cannot be stated."
            )
        elif _p80_moves(cp_impact):
            # Non-critical on float, but the outage finish moves in the tail.
            rationale = (
                f"Insert now — non-critical at the median; {float_consumed:.1f} h "
                f"{_float_words(cp_impact)} consumed, "
                f"{_impact_clause(cp_impact, cp_drag_hours)}."
            )
        else:
            impact = _impact_clause(cp_impact, cp_drag_hours)
            rationale = (
                f"Insert now — non-critical path; {float_consumed:.1f} h "
                f"{_float_words(cp_impact)} consumed, "
                + ("no CP drag anticipated." if impact == "no critical-path impact"
                   else f"{impact}.")
            )

        if resource_conflicts and feasible:
            rationale += f" Note: {len(resource_conflicts)} non-blocking resource conflict(s) to coordinate."

        return _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_INSERT_NOW,
            rationale=rationale,
            feasible=feasible,
            infeasibility_reason=infeasibility_reason,
            cp_impact_hours=cp_drag_hours,
            criticality_label=criticality_label,
            confidence=confidence,
            resource_conflicts=resource_conflicts,
        )

    def _generate_defer(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        schedule_impact: JsonDict,
    ) -> JsonDict:
        """Generate the defer_to_post_outage option.

        feasible is driven by two gates, both read from intake_result (where
        Stage A emits them; emergent_activity.json has additionalProperties:false
        and does not define them):
          * safety classification — ``intake_result.safety_classification ==
            "safety_related"`` blocks deferral (engineering disposition required).
          * LCO clock — infeasible when ``intake_result.lco_clock_status`` is
            active (outage.policy.is_lco_active: expired/critical/urgent/normal/
            unknown), or when ``has_regulatory_constraint`` is set with a running
            clock.
        Regulatory clearance is checked separately by _check_regulatory_clearance.

        cp_impact_hours=0.0 — deferral avoids all in-outage schedule impact.
        Confidence is inherently high (0.85) because the scheduling outcome is
        certain; the residual risk lies in the plant state during the deferral
        period, which is captured in causal_urgency during scoring.
        """
        # PR#78 [4]: safety classification is now produced by Stage A on
        # intake_result (carried through from the source record; defaults to
        # "unknown").  safety_related work cannot be deferred out of the outage
        # without engineering disposition.
        is_safety_related: bool = (
            intake_result.get("safety_classification") == "safety_related"
        )
        # I13: LCO state is produced by Stage A on intake_result.  Deferral is not
        # feasible while the LCO clock is running — shared policy (outage.policy)
        # so Stage F and Stage G agree, including on "unknown" (running clock, no
        # deadline supplied → unsafe).
        active_lco: bool = _policy.is_lco_active(intake_result) or bool(
            intake_result.get("has_regulatory_constraint")
            and _policy.lco_status(intake_result) not in {"", "not_applicable"}
        )

        feasible = not (is_safety_related or active_lco)
        infeasibility_reason: Optional[str] = None
        if is_safety_related:
            infeasibility_reason = (
                "Activity is safety-related — deferral to post-outage is not "
                "permitted without engineering disposition."
            )
        elif active_lco:
            infeasibility_reason = (
                "Active LCO entry is in effect — deferral cannot proceed until "
                "the LCO condition is resolved."
            )

        rationale = (
            "Defer all work to the next planned maintenance window. "
            "No in-outage schedule impact. Residual plant risk must be evaluated "
            "before approving deferral."
        )

        return _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_DEFER,
            rationale=rationale,
            feasible=feasible,
            infeasibility_reason=infeasibility_reason,
            cp_impact_hours=0.0,
            criticality_label="non_critical",
            confidence=0.85,
            resource_conflicts=[],
        )

    def _generate_defer_within_outage(
        self,
        emergent_activity: JsonDict,
        intake_result: JsonDict,
        schedule_impact: JsonDict,
        analogs: JsonDict,
    ) -> JsonDict:
        """Generate the defer_within_outage option (paper section 4.5).

        The work is still done in this outage, but later: it moves into the
        float left on its path after insertion (Stage E's
        ``remaining_float_after``).  The option carries Stage E's median drag
        (never less than inserting now), and is ruled out when the P80 outage
        finish moves.

        Feasibility:
          * the float after insertion must be known and positive — with no float
            (or CP impact unavailable) any later start extends the outage;
          * Stage E must not label the work critical: with the crew-aware
            engine the work can be critical while float remains on its path;
          * the P80 finish must not move, and must have been reached: if the
            work delays the outage in at least one sample in five, or more
            than one sample in five could not finish, a later start cannot be
            shown to avoid it.  A delay only at P90 (or a P90 not reached)
            leaves the option feasible but near-critical, with the delay
            stated;
          * an active LCO clock means the work cannot wait (same gate as
            defer_to_post_outage).
        Safety-related work is NOT blocked: it is still repaired before restart.

        Downstream resource conflicts: Stage E reports conflicts over the
        proposed insertion window.  When the float is large enough to start the
        work after the last conflict window ends, those conflicts are cleared;
        otherwise, or when a window end cannot be read, they stay on the
        option.  Crew availability at the later start is not re-assessed by
        Stage E, and the option says so in its assumptions.

        Hold-point conflicts are checked in _check_regulatory_clearance.
        """
        float_analysis = schedule_impact.get("float_analysis") or {}
        cp_impact = schedule_impact.get("cp_impact") or {}
        insertion_point = schedule_impact.get("insertion_point") or {}
        resource_conflicts = list(schedule_impact.get("resource_conflicts") or [])

        room = float_analysis.get("remaining_float_after")
        if room is None:
            room = float_analysis.get("remaining_float_after_hours")
        room = float(room) if room is not None else None
        cp_drag_hours = float(cp_impact.get("cp_drag_hours") or 0.0)
        stage_label = float_analysis.get("criticality_label", "unknown")
        _, p90_delay = _tail_delays(cp_impact)
        float_words = _float_words(cp_impact)

        dist = analogs.get("duration_distribution") or {}
        confidence = _tier_confidence(dist.get("confidence_tier"))

        infeasibility_reason = _defer_within_infeasibility(
            intake_result, cp_impact, room, stage_label)
        feasible = infeasibility_reason is None

        assumptions = [
            "Work is completed later in this outage, before restart.",
            "Crew and equipment availability at the later start is not "
            "re-assessed by Stage E.",
        ]
        conflicts_after: List[JsonDict] = resource_conflicts
        shift = 0.0
        # Never report less critical-path impact than Stage E computed for the
        # same work (0 h whenever float remains in the critical-path calculation).
        cp_hours = cp_drag_hours
        cp_clause = _impact_clause(cp_impact, cp_drag_hours)
        if cp_clause == f"{cp_drag_hours:.1f} h critical-path impact":
            cp_clause += ", as for inserting now"
        tail_risk = (p90_delay is not None and p90_delay > _TAIL_EPSILON) or (
            "tail is unknown" in cp_clause)
        if not feasible:
            rationale = "Defer within the outage — not possible: " + infeasibility_reason
            criticality_label = stage_label
        else:
            rationale, conflicts_after, shift = _defer_within_placement(
                insertion_point, resource_conflicts, room, float_words, cp_clause)
            remaining = room - shift
            # Never less critical than Stage E's own label.
            criticality_label = (
                "near_critical"
                if remaining <= self.config.near_critical_float_threshold_hours
                or stage_label == "near_critical"
                or tail_risk
                else "non_critical"
            )
            assumptions.append(
                f"Float left on the path after insertion: {room:.1f} h; "
                f"start moved by {shift:.1f} h."
            )

        option = _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_DEFER_IN_OUTAGE,
            rationale=rationale,
            feasible=feasible,
            infeasibility_reason=infeasibility_reason,
            cp_impact_hours=cp_hours,
            criticality_label=criticality_label,
            confidence=confidence,
            resource_conflicts=conflicts_after,
        )
        option["assumptions"] = assumptions
        return option

    def _generate_contingency_buffer(
        self,
        emergent_activity: JsonDict,
        schedule_impact: JsonDict,
        analogs: JsonDict,
    ) -> JsonDict:
        """Generate the add_contingency_buffer option.

        Proposes reserving a float buffer sized at p80 − p50 duration hours
        (from the historical analog distribution) rather than scheduling the full
        scope immediately.  Suitable when scope is uncertain and the activity may
        be shorter than estimated.

        If the activity has not yet started and there is adequate lead time before
        the outage window, the option type is upgraded to pre_outage_staging.
        feasible=True when the buffer fits within the available float.
        """
        dist = analogs.get("duration_distribution") or {}
        p50: float = float(dist.get("p50_hours") or 0.0)
        p80: float = float(dist.get("p80_hours") or 0.0)
        buffer_hours: float = max(0.0, p80 - p50)

        float_analysis = schedule_impact.get("float_analysis") or {}
        float_consumed: float = float(float_analysis.get("float_consumed_hours") or 0.0)
        criticality_label: str = float_analysis.get("criticality_label", "non_critical")

        # Pre-outage staging upgrade: activity not yet started AND detection
        # occurred before the outage window opened (so staging lead time exists).
        actual_start = emergent_activity.get("actual_start")
        detection_ts = emergent_activity.get("detection_timestamp")
        outage_start = emergent_activity.get("outage_start")
        option_type = _CONTINGENCY

        if not actual_start and outage_start and detection_ts:
            dt_detect = _parse_dt(detection_ts)
            dt_outage = _parse_dt(outage_start)
            if dt_detect is not None and dt_outage is not None and dt_detect < dt_outage:
                option_type = _PRE_STAGE

        # Buffer absorbs network float: use available_float_before (actual network
        # float at insertion point) if populated by Stage E; fall back to
        # remaining_float_hours if present.  When neither field is populated
        # default to inf so the option is never marked infeasible due to absent
        # float data (float_consumed_hours records already-consumed float, not
        # available float, and must not be used as a proxy here).
        #
        # IMPORTANT: use explicit `is not None` checks rather than truthiness.
        # available_float_before == 0.0 is falsy in Python — a zero-float schedule
        # (activity already on the critical path) would otherwise fall through to
        # the remaining_float_hours fallback and then to inf, erroneously marking
        # the buffer feasible when there is no float to absorb it.
        _fb_before = float_analysis.get("available_float_before")
        _fb_remaining = float_analysis.get("remaining_float_hours")
        if _fb_before is not None:
            available_float: float = float(_fb_before)
        elif _fb_remaining is not None:
            available_float = float(_fb_remaining)
        else:
            available_float = float("inf")  # unknown → permissive
        remaining_float: float = max(0.0, available_float - p50)
        feasible = buffer_hours <= remaining_float or criticality_label == "non_critical"
        infeasibility_reason: Optional[str] = None
        if not feasible:
            infeasibility_reason = (
                f"Required contingency buffer ({buffer_hours:.1f} h) exceeds "
                f"available remaining float after base scope ({remaining_float:.1f} h)."
            )

        confidence = _tier_confidence(dist.get("confidence_tier")) * 0.80  # slightly lower

        if option_type == _PRE_STAGE:
            rationale = (
                f"Stage work before outage start. Reserve {buffer_hours:.1f} h buffer "
                f"(p80 − p50 from {dist.get('sample_size', '?')} analogues). "
                "Reduces in-outage schedule pressure."
            )
        else:
            rationale = (
                f"Reserve a {buffer_hours:.1f} h contingency buffer "
                f"(p80 − p50 from {dist.get('sample_size', '?')} analogues) "
                "rather than committing full scope now. Reassess after initial work."
            )

        return _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=option_type,
            rationale=rationale,
            feasible=feasible,
            infeasibility_reason=infeasibility_reason,
            cp_impact_hours=buffer_hours,
            criticality_label=criticality_label,
            confidence=round(confidence, 3),
            resource_conflicts=[],
        )

    def _generate_parallel_option(
        self,
        emergent_activity: JsonDict,
        schedule_impact: JsonDict,
        historical_analogs: JsonDict,
    ) -> List[JsonDict]:
        """Generate parallel_execution option(s) if a non-conflicting window exists.

        Returns a **list** (not a single JsonDict like all other generators)
        because this option is conditionally generated: the list is empty when
        no viable parallel window exists, and contains exactly one option
        otherwise.  The caller uses ``candidates.extend(...)`` for this method
        and ``candidates.append(...)`` for all others.  This asymmetry is
        intentional and documented here to prevent future callers from wrapping
        the return value in an extra list.

        A parallel window is viable when:
            - criticality_label is non_critical (activity has float to work in parallel)
            - OR displaced_tasks contains non-critical tasks whose float absorbs
              the new activity without driving the critical path.

        Discipline conflict check: the emergent activity discipline is compared
        against displaced task disciplines — same discipline with same crew means
        parallel execution would create a crew conflict.
        """
        float_analysis = schedule_impact.get("float_analysis") or {}
        criticality_label: str = float_analysis.get("criticality_label", "non_critical")
        displaced_tasks: List[JsonDict] = schedule_impact.get("displaced_tasks") or []
        resource_conflicts = schedule_impact.get("resource_conflicts") or []

        emergent_discipline: Optional[str] = emergent_activity.get("discipline")

        # Identify non-critical displaced tasks with different discipline.  A
        # task counts as non-critical only when Stage E says so (a task with no
        # label could be on the critical path), and the plan's START / END
        # milestones are never work to run in parallel with.
        parallel_candidates = [
            t for t in displaced_tasks
            if t.get("criticality_label") == "non_critical"
            and not _is_plan_milestone(t)
            and t.get("discipline") != emergent_discipline
            and not t.get("has_regulatory_constraint", False)
        ]
        cp_impact = schedule_impact.get("cp_impact") or {}

        # Only viable when non-critical (has float) or parallel candidates exist.
        # With an unknown label nothing about the float or the impact can be
        # stated, so no parallel window is offered.
        if criticality_label == "unknown":
            return []
        if criticality_label == "critical" and not parallel_candidates:
            return []
        # Without displaced tasks to pair with, the option rests on the job's
        # own float absorbing the work; that cannot be claimed when the P80
        # outage finish moves (or was not reached).
        if not parallel_candidates and _p80_moves(cp_impact):
            return []

        # Crew conflict check: if all resource conflicts are hard crew conflicts,
        # parallel execution is not feasible.
        hard_crew_conflicts = [
            c for c in resource_conflicts
            if c.get("conflict_type") == "crew_unavailable"
        ]
        feasible = len(hard_crew_conflicts) == 0
        infeasibility_reason: Optional[str] = None
        if not feasible:
            skills = ", ".join(c.get("skill_type", "?") for c in hard_crew_conflicts)
            infeasibility_reason = (
                f"Crew conflict on required skill(s): {skills} prevents parallel execution."
            )

        impact = _impact_clause(cp_impact, float(cp_impact.get("cp_drag_hours") or 0.0))
        if parallel_candidates:
            task_names = ", ".join(
                t.get("task_name", t.get("task_id", "?"))
                for t in parallel_candidates[:3]
            )
            rationale = (
                f"Execute in parallel with non-critical task(s): {task_names}. "
                "Different discipline avoids crew conflict."
                + ("" if impact == "no critical-path impact" else f" Outage finish: {impact}.")
            )
        elif impact == "no critical-path impact":
            rationale = (
                "Execute in parallel during available float window. "
                f"Activity is {_label_words(criticality_label)} — "
                f"{_float_words(cp_impact)} absorbs concurrent execution."
            )
        else:
            # The finish still moves (at the median or the P90): do not claim
            # the float absorbs the work.
            rationale = (
                "Execute in parallel during available float window. "
                f"Activity is {_label_words(criticality_label)}; {impact}."
            )

        cp_drag = float(cp_impact.get("cp_drag_hours") or 0.0) * 0.5  # parallel halves effective drag

        # Derive confidence from the analog distribution tier so parallel_execution
        # is scored consistently with all other options instead of using a flat 0.65.
        dist = (historical_analogs.get("duration_distribution") or {})
        confidence = _tier_confidence(dist.get("confidence_tier")) if dist else 0.65

        option = _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_PARALLEL,
            rationale=rationale,
            feasible=feasible,
            infeasibility_reason=infeasibility_reason,
            cp_impact_hours=round(cp_drag, 2),
            criticality_label=criticality_label,
            confidence=confidence,
            resource_conflicts=resource_conflicts,
        )
        return [option]

    def _generate_scope_reduction(
        self,
        emergent_activity: JsonDict,
        schedule_impact: JsonDict,
        analogs: JsonDict,
    ) -> JsonDict:
        """Generate the scope_reduction option.

        Proposes performing only the minimum required scope to address the
        immediate safety or operability concern, deferring full corrective action
        to the next planned window.

        Duration estimate = p50 × config.scope_reduction_fraction (default 60%).
        feasible=True by default (scope reduction is always technically possible
        even if not always preferred operationally).  Regulatory clearance for
        TS/surveillance items is checked separately in _check_regulatory_clearance.
        """
        dist = analogs.get("duration_distribution") or {}
        p50: float = float(dist.get("p50_hours") or 0.0)
        reduced_hours: float = round(p50 * self.config.scope_reduction_fraction, 2)

        float_analysis = schedule_impact.get("float_analysis") or {}
        criticality_label: str = float_analysis.get("criticality_label", "non_critical")
        cp_impact = schedule_impact.get("cp_impact") or {}
        cp_drag_full: float = float(cp_impact.get("cp_drag_hours") or 0.0)
        # Scope reduction proportionally reduces CP drag
        cp_drag_reduced = round(cp_drag_full * self.config.scope_reduction_fraction, 2)

        confidence = _tier_confidence(dist.get("confidence_tier")) * 0.70  # scope estimate uncertain

        rationale = (
            f"Execute minimum required scope only (est. {reduced_hours:.1f} h, "
            f"{int(self.config.scope_reduction_fraction * 100)}% of full p50 estimate). "
            "Defer full corrective action to next planned outage. "
            "Requires engineering disposition of minimum-scope adequacy."
        )

        return _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_SCOPE_REDUCTION,
            rationale=rationale,
            feasible=True,  # always technically possible; regulatory clearance checked separately
            infeasibility_reason=None,
            cp_impact_hours=cp_drag_reduced,
            criticality_label=criticality_label,
            confidence=round(confidence, 3),
            resource_conflicts=[],
        )

    def _generate_escalate(
        self,
        emergent_activity: JsonDict,
        schedule_impact: JsonDict,
        intake_result: Optional[JsonDict] = None,
    ) -> JsonDict:
        """Generate the escalate_to_management option.

        Always feasible and regulatory-cleared — escalation is always a valid
        path.  Generated automatically when CP drag exceeds
        config.escalate_if_cp_drag_exceeds_hours.

        cp_impact_hours reflects the full insert_now impact (same work, higher
        authority required to approve it).

        N3 fix: when ``intake_result.has_regulatory_constraint`` is True, the
        rationale is extended with an explicit TS/LCO deadline note so the
        outage manager escalating to management can immediately surface the
        action-level time constraint.  If ``active_lco`` is set on the
        emergent_activity the note includes the LCO number.
        """
        cp_impact = schedule_impact.get("cp_impact") or {}
        cp_drag_hours: float = float(cp_impact.get("cp_drag_hours") or 0.0)
        float_analysis = schedule_impact.get("float_analysis") or {}
        criticality_label: str = float_analysis.get("criticality_label", "critical")

        decision_delay_hours: float = self.config.escalate_decision_delay_hours
        # Lead with the actual cause: the option is also generated under the
        # fail-closed policy, when the drag is below the threshold or unknown.
        if cp_impact.get("cp_impact_unavailable"):
            lead = (
                "Critical-path impact could not be computed, so schedule risk is "
                "unquantified — escalate to outage management for a decision. "
            )
        elif cp_drag_hours > self.config.escalate_if_cp_drag_exceeds_hours:
            lead = (
                f"CP drag ({cp_drag_hours:.1f} h) exceeds the "
                f"{self.config.escalate_if_cp_drag_exceeds_hours:.0f} h threshold — "
                "escalate to outage management for schedule re-baseline decision. "
            )
        else:
            lead = (
                "The fail-closed regulatory / LCO policy requires a management "
                "decision — escalate to outage management. "
            )
        rationale = (
            lead
            + "This option does not resolve the underlying activity; it initiates "
            f"the management review process. A decision latency of "
            f"{decision_delay_hours:.1f} h is included in the cost estimate to "
            "reflect outage time consumed while awaiting approval."
        )

        # N3: append TS/LCO deadline note to rationale when regulatory constraint
        # is present — the manager briefing must lead with the action-level clock.
        has_reg = bool((intake_result or {}).get("has_regulatory_constraint"))
        active_lco = bool(emergent_activity.get("active_lco"))
        lco_number: Optional[str] = emergent_activity.get("lco_number")
        if has_reg or active_lco:
            lco_clause = (
                f" (LCO {lco_number})" if lco_number else ""
            )
            rationale += (
                f" \u26a0 REGULATORY / LCO CONSTRAINT{lco_clause}: "
                "this activity has an active regulatory constraint. "
                "Confirm TS action level clock and hours-to-deadline "
                "with licensing before presenting options to management."
            )

        option = _make_option(
            activity_id=emergent_activity["activity_id"],
            option_type=_ESCALATE,
            rationale=rationale,
            feasible=True,
            infeasibility_reason=None,
            cp_impact_hours=cp_drag_hours,
            criticality_label=criticality_label,
            confidence=0.90,  # high confidence that escalation is available
            resource_conflicts=[],
        )
        option["decision_delay_hours"] = decision_delay_hours
        return option

    # ── Scoring and ranking ───────────────────────────────────────────────────

    def _check_regulatory_clearance(
        self,
        option: JsonDict,
        regulatory_drivers: List[JsonDict],
        schedule_impact: Optional[JsonDict] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Check whether an option is compatible with all regulatory constraints.

        Returns (regulatory_cleared, block_reason).

        Rules:
            defer_to_post_outage — blocked when any driver has defer_prohibited=True
            defer_within_outage  — blocked by a hold-point driver, or when a task
                                   the insertion displaces carries a regulatory
                                   constraint (hold-point conflict, P§4.5); the
                                   "complete this outage" constraints do not
                                   block it, since the work still happens
            scope_reduction      — blocked when any driver type is in
                                   _SCOPE_REDUCTION_PROHIBITED_TYPES (cannot reduce
                                   scope below a TS minimum or surveillance requirement)
            insert_now / contingency / pre_outage_staging / parallel / escalate
                                 — always cleared (these options perform the work)
        """
        option_type = option.get("option_type")

        if option_type == _DEFER:
            blocking = [
                d for d in regulatory_drivers
                if d.get("defer_prohibited", False)
                or d.get("driver_type") in _DEFER_PROHIBITED_TYPES
            ]
            if blocking:
                # Deduplicate driver_type strings so duplicate entries (e.g. two
                # ts_surveillance records) don't produce a repeated message.
                driver_types = ", ".join(
                    list(dict.fromkeys(
                        d.get("driver_type", "unknown") for d in blocking
                    ))[:3]
                )
                return False, (
                    f"Deferral prohibited by regulatory constraint(s): {driver_types}. "
                    "Work must be completed during this outage."
                )

        elif option_type == _DEFER_IN_OUTAGE:
            hold_points = [
                d for d in regulatory_drivers
                if d.get("driver_type") in _IN_OUTAGE_DEFER_PROHIBITED_TYPES
            ]
            if hold_points:
                return False, (
                    "A hold point requires this work before it is released; "
                    "deferring it later in the outage is not permitted."
                )
            constrained = [
                t for t in (schedule_impact or {}).get("displaced_tasks") or []
                if t.get("has_regulatory_constraint")
            ]
            if constrained:
                ids = ", ".join(
                    list(dict.fromkeys(
                        str(t.get("task_id", "?")) for t in constrained
                    ))[:3]
                )
                return False, (
                    f"Hold-point conflict: deferring the work would further delay "
                    f"{ids}, which carry a regulatory constraint. Review the "
                    "constraint before choosing a later window."
                )

        elif option_type == _SCOPE_REDUCTION:
            # Block scope reduction for an explicit prohibited type OR for any
            # driver that prohibits deferral (B5): a defer_prohibited NRC/CAP/
            # hold-point commitment requires the full committed scope, so reducing
            # it is as non-compliant as deferring it.
            blocking = [
                d for d in regulatory_drivers
                if d.get("driver_type") in _SCOPE_REDUCTION_PROHIBITED_TYPES
                or d.get("defer_prohibited", False)
            ]
            if blocking:
                driver_types = ", ".join(
                    list(dict.fromkeys(
                        d.get("driver_type", "unknown") for d in blocking
                    ))[:3]
                )
                return False, (
                    f"Scope reduction not permitted: {driver_types} requires full scope execution. "
                    "Engineering disposition needed to accept reduced scope."
                )

        return True, None

    def _resolve_crew_count(self, schedule_impact: JsonDict) -> int:
        """Extract crew head-count from Stage E crew_continuity, or fall back to config.

        Stage E crew_continuity.utilization_at_window maps skill_type → {committed, ...}.
        We take the maximum committed count across skill types as a proxy for the
        activity crew size.  Falls back to ``config.default_crew_count`` when the
        key is absent (e.g. schedule_impact assessor stub, no LOGOS connection).
        """
        cc = (schedule_impact.get("crew_continuity") or {}).get("utilization_at_window") or {}
        if cc:
            committed = max(
                (v.get("committed", 0) for v in cc.values() if isinstance(v, dict)),
                default=0,
            )
            if committed > 0:
                return committed
        return self.config.default_crew_count

    def _compute_option_cost(
        self,
        option: JsonDict,
        *,
        p50: float,
        p80: float,
        crew_count: int,
    ) -> JsonDict:
        """Derive the effective duration for this option type and call _compute_cost_estimate.

        Duration mapping:
            insert_now / escalate_to_management   → p50  (full scope, standard pacing)
            defer_within_outage                   → p50  (same work, later in the outage)
            defer_to_post_outage                  → in-outage: 0 h; deferred: p50
                                                    (work moves to next cycle, not eliminated)
            add_contingency_buffer / pre_outage_staging → max(0, p80 − p50)
            scope_reduction                       → p50 × scope_reduction_fraction
            parallel_execution                    → p50  (crash premium applied separately)
        """
        option_type = option.get("option_type", "")
        cp_drag = float(option.get("cp_impact_hours") or 0.0)

        deferred_duration = 0.0
        decision_delay = 0.0
        if option_type in (_INSERT_NOW, _ESCALATE, _DEFER_IN_OUTAGE):
            duration = p50
            if option_type == _ESCALATE:
                decision_delay = float(option.get("decision_delay_hours") or 0.0)
        elif option_type == _DEFER:
            duration = 0.0
            deferred_duration = p50   # same work performed in next maintenance cycle
        elif option_type in (_CONTINGENCY, _PRE_STAGE):
            duration = max(0.0, p80 - p50)
        elif option_type == _SCOPE_REDUCTION:
            duration = p50 * self.config.scope_reduction_fraction
        elif option_type == _PARALLEL:
            duration = p50
        else:
            duration = p50

        return _compute_cost_estimate(
            option_type,
            duration,
            crew_count,
            cp_drag,
            labor_rate=self.config.labor_rate_per_crew_hour,
            outage_day_cost=self.config.outage_day_cost_per_hour,
            crash_premium_multiplier=self.config.crash_premium_multiplier,
            deferred_duration_hours=deferred_duration,
            decision_delay_hours=decision_delay,
        )

    def _min_cost_option_id(
        self, options: List[JsonDict], fail_closed: bool = False
    ) -> Optional[str]:
        """Return the option_id of the feasible + cleared option with lowest total_cost_usd.

        Returns None when no feasible options carry a cost_estimate.

        Under ``fail_closed`` (PR#78 [7], edge C) the eligible set is restricted
        to defer/escalate, matching the recommendation — the cheapest *compliant*
        option, not a cheap insert_now that could never be recommended.
        """
        allowed = {_DEFER, _ESCALATE} if fail_closed else None
        # Fail-closed defaults (False), consistent with _select_recommended and
        # Stage G's _select_primary_option; option_id check folded in.
        eligible = [
            o for o in options
            if o.get("feasible", False)
            and o.get("regulatory_cleared", False)
            and isinstance(o.get("cost_estimate"), dict)
            and o.get("option_id")
            and (allowed is None or o.get("option_type") in allowed)
        ]
        if not eligible:
            return None
        return min(
            eligible,
            key=lambda o: o["cost_estimate"].get("total_cost_usd", float("inf")),
        )["option_id"]

    def _score_option(
        self,
        option: JsonDict,
        schedule_impact: JsonDict,
        analogs: JsonDict,
        causal_posture: str,
        *,
        max_cost: float = 1.0,
    ) -> float:
        """Compute a composite risk score in [0, 1] for this option.

        Lower score = lower risk = better option.

        Dimensions:
            cp_impact (W=0.35):
                Normalise cp_impact_hours against baseline_cp_hours.
                0.0 drag → 0.0; drag ≥ baseline → 1.0; clamped to [0, 1].

            confidence (W=0.15):
                1 − option_confidence.  High confidence → low risk contribution.

            resource_ready (W=0.20):
                0.0 = no resource conflicts; 1.0 = conflicts present.

            causal_urgency (W=0.20):
                Action options  (insert_now, contingency, parallel, scope_reduction):
                    1 − urgency (high urgency to act lowers risk of taking action)
                Non-action options (both deferrals, escalate):
                    urgency (high urgency to act increases risk of not acting)
                Weight raised from 0.10 to 0.20 (N4 fix) so high-urgency signals
                dominate cp_impact for sub-48h drag non-TS activities.

            cost (W=0.10):
                total_cost_usd / max_cost across all candidates.
                Normalised to [0, 1]; 0.0 when cost_estimate absent.
        """
        weights = self.config.scoring_weights
        # baseline_cp_hours is nested under cp_impact in the Stage E artifact;
        # fall back to a top-level key for test-helper compatibility.
        baseline_cp: float = float(
            (schedule_impact.get("cp_impact") or {}).get("baseline_cp_hours")
            or schedule_impact.get("baseline_cp_hours")
            or 1.0
        )
        cp_drag: float = float(option.get("cp_impact_hours") or 0.0)
        cp_impact_score = min(1.0, cp_drag / max(baseline_cp, 0.001))

        confidence: float = float(option.get("confidence") or 0.5)
        confidence_score = 1.0 - confidence

        resource_conflicts = option.get("resource_conflicts") or []
        resource_score = 1.0 if resource_conflicts else 0.0

        urgency: float = _POSTURE_TO_URGENCY.get(causal_posture, 0.40)
        option_type = option.get("option_type", "")
        if option_type in _NON_ACTION_TYPES:
            urgency_score = urgency           # high urgency → higher risk for non-action
        else:
            urgency_score = 1.0 - urgency    # high urgency → lower risk for taking action

        cost_estimate = option.get("cost_estimate")
        if isinstance(cost_estimate, dict):
            total_cost = float(cost_estimate.get("total_cost_usd") or 0.0)
            cost_score = min(1.0, total_cost / max(max_cost, 0.01))
        else:
            cost_score = 0.0

        risk = (
            weights.get("cp_impact",      _W_CP_IMPACT)      * cp_impact_score
            + weights.get("confidence",   _W_CONFIDENCE)     * confidence_score
            + weights.get("resource_ready", _W_RESOURCE)     * resource_score
            + weights.get("causal_urgency", _W_URGENCY)      * urgency_score
            + weights.get("cost",          _W_COST)          * cost_score
        )
        return round(min(1.0, max(0.0, risk)), 4)

    def _rank_options(self, candidates: List[JsonDict]) -> List[JsonDict]:
        """Sort options by risk_score ascending.

        Sort key: (infeasible, regulatory_blocked, risk_score).
        Feasible + cleared options appear first, ordered by risk_score.
        Infeasible options are pushed after regulatory-blocked ones.
        """
        def _sort_key(opt: JsonDict) -> Tuple:
            infeasible = 0 if opt.get("feasible", True) else 2
            blocked = 0 if opt.get("regulatory_cleared", True) else 1
            return (infeasible + blocked, opt.get("risk_score", 1.0))

        sorted_options = sorted(candidates, key=_sort_key)

        if not self.config.include_infeasible_options:
            sorted_options = [o for o in sorted_options if o.get("feasible", True)]
        if not self.config.include_regulatory_blocked_options:
            sorted_options = [o for o in sorted_options if o.get("regulatory_cleared", True)]

        return sorted_options[: self.config.max_options]

    def _select_recommended(
        self, options: List[JsonDict], fail_closed: bool = False
    ) -> Optional[str]:
        """Return the option_id of the top-ranked feasible + regulatory-cleared option.

        Returns None if no such option exists (maps to INCONCLUSIVE in Stage G).
        Missing feasible/regulatory_cleared default to False (fail closed),
        consistent with Stage G's _select_primary_option (PR#78 [9]).

        When ``fail_closed`` (PR#78 [7], option A), only ``defer_to_post_outage``
        (not ``defer_within_outage``, which still does the work in this outage)
        and ``escalate_to_management`` are recommendable — never an action option
        such as insert_now/parallel.  This makes Stage G's decision_status (which
        derives from the recommended option type) consistent with
        primary_recommendation: a fail-closed run can only yield DEFER or ESCALATE.
        """
        allowed = {_DEFER, _ESCALATE} if fail_closed else None
        for option in options:
            if option.get("feasible", False) and option.get("regulatory_cleared", False):
                if allowed is not None and option.get("option_type") not in allowed:
                    continue
                # Skip malformed options with no option_id rather than KeyError.
                oid = option.get("option_id")
                if oid:
                    return oid
        return None

    def _recommendation_confidence(
        self,
        options: List[JsonDict],
        recommended_id: Optional[str],
        analogs: JsonDict,
    ) -> Optional[str]:
        """Map to data_supported / sme_informed / low_confidence.

        Derived from the duration distribution confidence_tier of Stage D.
        Degrades to low_confidence when no feasible option is available.
        """
        if recommended_id is None:
            return "low_confidence"
        dist = analogs.get("duration_distribution") or {}
        return dist.get("confidence_tier", "low_confidence")

    def _build_ranking_summary(self, options: List[JsonDict]) -> JsonDict:
        """Compute options_generated, feasible_count, cleared_count, blocked_count."""
        feasible_count = sum(1 for o in options if o.get("feasible", True))
        cleared_count = sum(
            1 for o in options
            if o.get("feasible", True) and o.get("regulatory_cleared", True)
        )
        blocked_count = sum(1 for o in options if not o.get("regulatory_cleared", True))
        infeasible_count = sum(1 for o in options if not o.get("feasible", True))
        best_score = min((o.get("risk_score", 1.0) for o in options), default=None)

        return {
            "options_generated": len(options),
            "feasible_count": feasible_count,
            "regulatory_cleared_count": cleared_count,
            "regulatory_blocked_count": blocked_count,
            "infeasible_count": infeasible_count,
            "best_risk_score": round(best_score, 4) if best_score is not None else None,
        }


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _parse_dt(iso_str: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 string to a timezone-aware datetime.

    Naive datetimes are assumed UTC.  Returns None on invalid or absent input.
    """
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _compute_cost_estimate(
    option_type: str,
    duration_hours: float,
    crew_count: int,
    cp_drag_hours: float,
    *,
    labor_rate: float,
    outage_day_cost: float,
    crash_premium_multiplier: float,
    deferred_duration_hours: float = 0.0,
    decision_delay_hours: float = 0.0,
) -> JsonDict:
    """Compute a parametric cost estimate for one option mode.

    Args:
        option_type:              The option type constant (e.g. ``_INSERT_NOW``).
        duration_hours:           In-outage execution hours (0 for defer).
        crew_count:               Number of crew members assigned to the activity.
        cp_drag_hours:            CP drag from the option (``cp_impact_hours``).
        labor_rate:               Fully-loaded labour rate (USD / crew-hour).
        outage_day_cost:          Opportunity cost of outage extension (USD / hr).
        crash_premium_multiplier: Overtime multiplier applied to parallel_execution.
        deferred_duration_hours:  Duration of the work when performed in the next
                                  maintenance cycle.  Non-zero only for
                                  ``defer_to_post_outage``.  Kept as an informational
                                  field (``deferred_labor_cost_usd``) but intentionally
                                  excluded from ``total_cost_usd`` so that deferred
                                  future-cycle costs do not inflate the cost denominator
                                  used for normalised scoring across all options.
                                  Including it would unfairly raise the cost score of
                                  every non-defer option relative to deferral.
        decision_delay_hours:     Hours of outage time consumed waiting for a
                                  management decision before work can begin.
                                  Non-zero only for ``escalate_to_management``.
                                  Priced at ``outage_day_cost`` and included in
                                  ``total_cost_usd`` since the outage clock runs
                                  during the decision window.

    Returns:
        Dict with keys:
            labor_cost_usd              – in-outage: duration × crew × rate
            schedule_extension_cost_usd – cp_drag × outage_day_cost
            crash_premium_usd           – additional cost for expedite modes
            deferred_labor_cost_usd     – future-cycle labor cost (informational only;
                                          not included in total_cost_usd)
            decision_latency_cost_usd   – decision_delay × outage_day_cost;
                                          non-zero only for escalate_to_management
            total_cost_usd              – labor + schedule_extension + crash_premium
                                          + decision_latency (comparable across all
                                          option types)
            cost_basis                  – always ``"parametric"``
    """
    labor_cost = round(duration_hours * crew_count * labor_rate, 2)

    # Crash premium: parallel_execution carries overtime / coordination overhead.
    crash_premium = 0.0
    if option_type == _PARALLEL:
        crash_premium = round(labor_cost * (crash_premium_multiplier - 1.0), 2)

    schedule_extension_cost = round(cp_drag_hours * outage_day_cost, 2)

    deferred_labor_cost = round(deferred_duration_hours * crew_count * labor_rate, 2)

    # Decision latency: outage time consumed awaiting management approval.
    # Included in total_cost_usd since the outage clock runs during this window.
    decision_latency_cost = round(decision_delay_hours * outage_day_cost, 2)

    # deferred_labor_cost is excluded from total_cost_usd so it does not inflate
    # the max_cost denominator used in normalised scoring across all options.
    # It is returned as a separate informational field for the outage manager.
    total = round(labor_cost + schedule_extension_cost + crash_premium + decision_latency_cost, 2)

    return {
        "labor_cost_usd": labor_cost,
        "schedule_extension_cost_usd": schedule_extension_cost,
        "crash_premium_usd": crash_premium,
        "deferred_labor_cost_usd": deferred_labor_cost,
        "decision_latency_cost_usd": decision_latency_cost,
        "total_cost_usd": total,
        "cost_basis": "parametric",
    }


def _make_option(
    *,
    activity_id: str,
    option_type: str,
    rationale: str,
    feasible: bool,
    infeasibility_reason: Optional[str],
    cp_impact_hours: float,
    criticality_label: str,
    confidence: float,
    resource_conflicts: List[JsonDict],
) -> JsonDict:
    """Build a canonical option dict (pre-scoring, pre-clearance)."""
    return {
        "option_id": f"OPT::{activity_id}::{option_type}::{uuid.uuid4().hex[:6]}",
        "option_type": option_type,
        "rationale": rationale,
        "feasible": feasible,
        "infeasibility_reason": infeasibility_reason,
        "regulatory_cleared": None,       # populated centrally after generation
        "regulatory_block_reason": None,  # populated centrally after generation
        "cp_impact_hours": round(cp_impact_hours, 2),
        "criticality_label": criticality_label,
        "confidence": round(confidence, 3),
        "resource_conflicts": resource_conflicts,
        "cost_estimate": None,            # populated centrally after generation
        "risk_score": None,               # populated centrally after scoring
    }


def _tier_confidence(tier: Optional[str]) -> float:
    """Map a duration distribution confidence_tier string to a float."""
    return _TIER_TO_CONFIDENCE.get(tier or "", 0.50)
