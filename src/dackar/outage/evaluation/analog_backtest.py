"""
Backtest of Stage D: judge analog retrieval by the forecasts it produces.

Similarity scores are only a means; what an outage manager uses is the duration
estimate.  This backtest replays the history in time order — each outage's
emergent jobs are estimated from the outages before it only — and compares
Stage D's P50/P80/P90 with the actual durations.

Per query it records the estimate, the analog count and how many of the analogs
are *relevant* (by default: same component family and task family).  The
summary reports:

``coverage_p80`` / ``coverage_p90``
    Share of analog-based estimates whose actual duration was within the P80 /
    P90.  Targets 0.80 / 0.90; lower means optimistic contingency.
``pinball_p80``
    Mean quantile (pinball) loss at 0.80 divided by the actual duration — a
    scale-free score that rewards a P80 that is both covering and tight.
``median_abs_pct_error_p50``
    Median of ``|P50 - actual| / actual``.
``analog_precision``
    Mean share of relevant analogs among those retrieved.
``n_no_analogs``
    Queries left with no analog (Stage D falls back to a prior; those estimates
    are excluded from the coverage figures and counted here).
``n_single_analog``
    Analog-based estimates resting on a single analog with a duration.  Their
    P80/P90 come from Stage D's inflation of that one value, not from a
    quantile, so they do not depend on the quantile method.
``outage_order``
    The outage order the replay used (see ``backtest_analogs``).

Typical use, comparing configurations on the same history::

    from dackar.outage.evaluation import backtest_analogs
    from dackar.outage.stages.stage_d_analogs import (
        HistoricalAnalogConfig, build_analog_retriever)

    result = backtest_analogs(
        records,
        build=lambda history: build_analog_retriever(
            history, HistoricalAnalogConfig(similarity_threshold=0.5),
            lexical="bm25"),
    )
    print(result["summary"])

The same function runs on plant history once it is available; on small
histories the figures are indicative only (each coverage figure comes with its
count).
"""
from __future__ import annotations

import datetime
import logging
import re
import statistics
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from dackar.outage.stages.stage_d_analogs import history_value

JsonDict = Dict[str, Any]

LOGGER = logging.getLogger(__name__)

# Hours: an actual equal to its percentile counts as covered despite rounding.
_COVERAGE_TOLERANCE_HOURS = 1e-9


def _get(record: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        v = record.get(k)
        if v is not None:
            return v
    return None


def _outage(record: Mapping[str, Any]) -> str:
    return str(history_value(record, "outage_id") or "")


def _duration(record: Mapping[str, Any]) -> Optional[float]:
    v = history_value(record, "actual_duration_hours")
    return float(v) if v is not None else None


def _is_emergent(record: Mapping[str, Any]) -> bool:
    return bool(history_value(record, "is_emergent") or False)


def _text(record: Mapping[str, Any]) -> str:
    return str(history_value(record, "description") or "")


_DATE_KEYS = ("actual_start", "planned_start", "start_date", "created_date", "date")


def _date(record: Mapping[str, Any]) -> Optional[datetime.date]:
    v = _get(record, *_DATE_KEYS)
    if v is None:
        return None
    if isinstance(v, datetime.datetime):
        return v.date()
    if isinstance(v, datetime.date):
        return v
    try:
        return datetime.date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def _natural_key(outage_id: str):
    """``RF-9`` before ``RF-10``: compare digit runs as numbers."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t)
            for t in re.findall(r"\d+|\D+", outage_id)]


def default_outage_order(records: Iterable[Mapping[str, Any]]) -> List[str]:
    """Outage ids, oldest first.

    By each outage's earliest record date (``actual_start``, ``planned_start``,
    ``start_date``, ``created_date`` or ``date``) when every outage has one;
    otherwise by id, comparing numbers as numbers (``RF-9`` before ``RF-10``).
    Pass ``outage_order`` to ``backtest_analogs`` when neither is reliable.

    Args:
        records: History records; each needs an outage id (``outage_id`` or
            an alias) and may carry one of the date fields above.

    Returns:
        The distinct outage ids, oldest first.
    """
    first: Dict[str, Optional[datetime.date]] = {}
    for r in records:
        o = _outage(r)
        d = _date(r)
        if o not in first:
            first[o] = d
        elif d is not None and (first[o] is None or d < first[o]):
            first[o] = d
    if first and all(d is not None for d in first.values()):
        return sorted(first, key=lambda o: (first[o], _natural_key(o)))
    return sorted(first, key=_natural_key)


def same_family(query: Mapping[str, Any], analog: Mapping[str, Any]) -> bool:
    """Default relevance: same component family and same task family.

    Args:
        query: The record being estimated.
        analog: A similar past job Stage D returned.

    Returns:
        True when the query has a component family and the analog has the
        same component family and task family.
    """
    return (
        query.get("component_family") is not None
        and analog.get("component_family") == query.get("component_family")
        and analog.get("task_family") == query.get("task_family")
    )


def pinball_loss(actual: float, estimate: float, q: float) -> float:
    """Quantile (pinball) loss of ``estimate`` as the ``q`` quantile.

    Args:
        actual: The actual duration.
        estimate: The estimated ``q`` quantile.
        q: Quantile level in (0, 1).

    Returns:
        ``q * (actual - estimate)`` when the actual is above the estimate,
        ``(1 - q) * (estimate - actual)`` otherwise; 0 for a perfect
        estimate.
    """
    diff = actual - estimate
    return q * diff if diff >= 0 else (q - 1.0) * diff


def backtest_analogs(
    records: Iterable[Mapping[str, Any]],
    *,
    build: Optional[Callable[[List[Mapping[str, Any]]], Any]] = None,
    outage_order: Optional[Sequence[str]] = None,
    is_query: Callable[[Mapping[str, Any]], bool] = _is_emergent,
    relevant: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] = same_family,
    use_labels: bool = True,
    clean: Optional[Callable[[str], str]] = None,
) -> JsonDict:
    """Replay ``records`` in outage order and score Stage D's estimates.

    Args:
        records: Historical records (mappings in the format accepted by
            ``stage_d_analogs.history_case``), each with an outage id.
        build: ``history -> HistoricalAnalogRetriever``; defaults to
            ``build_analog_retriever(history)`` (default config and scorers).
        outage_order: Outage ids, oldest first.  Defaults to
            ``default_outage_order(records)`` (record dates, else the ids
            sorted with numbers compared as numbers).
        is_query: Which records of a held-out outage are estimated (default:
            emergent records).  Only records with a positive actual duration
            are used.  Records whose outage id is not in ``outage_order`` are
            ignored.
        relevant: ``(query, analog) -> bool`` for ``analog_precision``.
        use_labels: Pass the query's component / task family and discipline
            to Stage D, as Stage A would after resolving the component.  Set
            False to test retrieval from the text alone.
        clean: Optional text cleaner applied to every description (history
            and queries alike), e.g. the ingestion ``ComponentIdRemover``,
            so the backtest sees text as the pipeline does.

    Returns:
        ``{"rows": [...one per query...], "summary": {...}}`` (see module
        docstring for the summary fields).
    """
    if build is None:
        from dackar.outage.stages.stage_d_analogs import build_analog_retriever
        build = build_analog_retriever

    records = list(records)
    if clean is not None:
        records = [{**r, "description": clean(_text(r))} for r in records]
    present = {_outage(r) for r in records}
    order = list(outage_order) if outage_order else default_outage_order(records)
    missing = [o for o in order if o not in present]
    if len(missing) == len(order):
        raise ValueError(
            f"none of the outage ids in outage_order {order!r} appear in the records "
            f"(record outage ids: {sorted(present)!r})"
        )
    if missing:
        LOGGER.warning("backtest_analogs: outage ids with no records: %s", missing)
    rows: List[JsonDict] = []
    for k in range(1, len(order)):
        earlier = set(order[:k])
        history = [r for r in records if _outage(r) in earlier]
        queries = [
            r for r in records
            if _outage(r) == order[k] and is_query(r) and (_duration(r) or 0.0) > 0.0
        ]
        if not queries or not history:
            continue
        retriever = build(history)
        for q in queries:
            rows.append(_score_query(retriever, q, relevant, use_labels))
    summary = summarize(rows)
    summary["outage_order"] = order
    return {"rows": rows, "summary": summary}


def _score_query(retriever: Any, q: Mapping[str, Any], relevant, use_labels: bool) -> JsonDict:
    text = _text(q)
    activity = {
        "activity_id": str(q["activity_id"]),
        "raw_description": text,
        "planned_duration_hours": history_value(q, "planned_duration_hours"),
        "plant_id": q.get("plant_id"),
    }
    intake: JsonDict = {"expanded_description": text}
    if use_labels:
        intake.update({
            "component_family": q.get("component_family"),
            "task_family": q.get("task_family"),
            "discipline": q.get("discipline"),
        })
    out = retriever.retrieve(activity, intake, {"run_id": f"BACKTEST::{q['activity_id']}"})
    dist = out.get("duration_distribution") or {}
    analogs = out.get("analogs") or []
    summary = out.get("retrieval_summary") or {}
    n_analogs = int(summary.get("analog_count") or len(analogs))
    n_relevant = sum(1 for a in analogs if relevant(q, a))
    return {
        "activity_id": str(q["activity_id"]),
        "outage_id": _outage(q),
        "actual_hours": _duration(q),
        "p50_hours": dist.get("p50_hours"),
        "p80_hours": dist.get("p80_hours"),
        "p90_hours": dist.get("p90_hours"),
        "confidence_tier": dist.get("confidence_tier"),
        "sample_size": dist.get("sample_size"),
        "fallback_used": bool(summary.get("fallback_used")),
        "n_analogs": n_analogs,
        "n_relevant": n_relevant,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Aggregate per-query rows into the backtest summary.

    Args:
        rows: The per-query rows of :func:`backtest_analogs`.

    Returns:
        Counts, P80 and P90 coverage, pinball loss at P80 (relative to the
        actual), median P50 error, analog precision and related figures; a
        figure is None when no row supports it.
    """
    based = [r for r in rows if r["n_analogs"] > 0 and r["p80_hours"] is not None]

    def share(pred) -> Optional[float]:
        return round(sum(1 for r in based if pred(r)) / len(based), 3) if based else None

    p90_based = [r for r in based if r["p90_hours"] is not None]
    with_analogs = [r for r in rows if r["n_analogs"] > 0]
    return {
        "n_queries": len(rows),
        "n_analog_based": len(based),
        "n_no_analogs": sum(1 for r in rows if r["n_analogs"] == 0),
        "n_single_analog": sum(1 for r in based if r.get("sample_size") == 1),
        "coverage_p80": share(
            lambda r: r["actual_hours"] <= r["p80_hours"] + _COVERAGE_TOLERANCE_HOURS),
        "coverage_p90": (
            round(sum(1 for r in p90_based
                      if r["actual_hours"] <= r["p90_hours"] + _COVERAGE_TOLERANCE_HOURS)
                  / len(p90_based), 3) if p90_based else None
        ),
        "pinball_p80": (
            round(statistics.fmean(
                pinball_loss(r["actual_hours"], r["p80_hours"], 0.80) / r["actual_hours"]
                for r in based), 4) if based else None
        ),
        "median_abs_pct_error_p50": (
            round(statistics.median(
                abs(r["p50_hours"] - r["actual_hours"]) / r["actual_hours"]
                for r in based if r["p50_hours"] is not None), 3)
            if any(r["p50_hours"] is not None for r in based) else None
        ),
        "analog_precision": (
            round(statistics.fmean(r["n_relevant"] / r["n_analogs"] for r in with_analogs), 3)
            if with_analogs else None
        ),
        "mean_analogs": (
            round(statistics.fmean(r["n_analogs"] for r in rows), 2) if rows else None
        ),
    }
