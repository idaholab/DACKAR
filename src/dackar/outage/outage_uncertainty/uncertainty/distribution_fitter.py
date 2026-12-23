"""
Empirical distribution fitter with weighted percentile support.

Weighted percentiles
--------------------
Each duration in the routine group carries a ``relevance_weight`` assigned by
:class:`~outage_uncertainty.retrieval.neighbor_selector.NeighborSelector`.
High-similarity neighbours receive proportionally more weight, so the P50/P80
estimate is dominated by the closest historical analogs rather than treating
all matches as equally informative.

Algorithm (weighted plotting position + linear interpolation)
    1. Sort ``(duration, weight)`` pairs by duration.
    2. Place each point at a weighted plotting position on the CDF.
    3. Interpolate linearly between adjacent points to find the value at
       quantile *q*; below the first / above the last position the smallest /
       largest duration is returned (no extrapolation).

Two plotting positions are available (``quantile_method``):

``"weibull"`` (default, Hyndman-Fan type 6)
    Point *i* sits at ``C_i / (W + w_i)``, with ``C_i`` the cumulative weight up
    to and including point *i*, ``w_i`` its own weight and ``W`` the total
    weight.  With uniform weights this is ``i / (n + 1)``, i.e. NumPy's
    ``method="weibull"``, and the positions always increase.  The largest
    analog sits at ``W / (W + w_n)``: about 0.83 for weight 1 among five equal
    weights, and close to 1 for a nearly weightless one.  Its weight reaches
    the upper tail through the interpolation: the lighter it is, the further
    the P80 or P90 sits from it on the segment below.  With uniform weights
    this is the position
    with exact *predictive* coverage: a new job falls below the i-th of n past
    durations with probability ``i / (n + 1)`` whatever the distribution.

    That guarantee only holds where a plotting position exists.  The largest
    analog sits at ``n / (n + 1)``, and above it the largest duration is
    returned, so a P80 reaches its nominal coverage from 4 analogs and a P90
    from 9.  With fewer, the estimate is the largest analog and covers about
    ``n / (n + 1)`` of new jobs (with 3 analogs, 75% for both).  With unequal
    weights the coverage is approximate.

    A nearly weightless outlier still moves the tail.  With analogs 9, 10, 11,
    12 and 60 h and the 60 h weight tending to 0, the P90 settles near 36 h
    (36.05 h at weight 0.001; Hazen gives 21.7 h), because the largest point
    stays on the CDF at a position close to 1.  A weight of exactly 0 drops
    the point, and the P90 is then 12 h.  Give a duration zero weight, or
    remove it as an outlier, to keep it out of the estimate.

``"hazen"`` (type 5, the previous default)
    Point *i* sits at ``(C_{i-1} + 0.5 w_i) / W``; uniform weights give
    ``(i - 0.5) / n``.  Slightly optimistic in the tails for small samples.

The paper's Type-7 (NumPy's default ``linear``) is deliberately not offered:
it is the most optimistic of the three on small samples (with 5 analogs a
Type-7 P80 covers about 72% of new jobs, P90 about 79%).
"""
from __future__ import annotations

import logging

from dackar.outage.outage_uncertainty.domain.duration import DurationDistribution
from dackar.outage.outage_uncertainty.uncertainty.outlier_handler import OutlierSeparation

logger = logging.getLogger(__name__)

QUANTILE_METHODS = ("weibull", "hazen")
"""Supported weighted plotting positions (see the module docstring)."""

DEFAULT_QUANTILE_METHOD = "weibull"


class DistributionFitter:
    """Fit an empirical :class:`DurationDistribution` from a sample.

    Args:
        percentiles: Quantile levels to compute.  Default ``(0.10, 0.50,
            0.80, 0.90)``.
        quantile_method: Weighted plotting position, ``"weibull"`` (default)
            or ``"hazen"``; see the module docstring.
    """

    def __init__(
        self,
        percentiles: tuple[float, ...] = (0.10, 0.50, 0.80, 0.90),
        quantile_method: str = DEFAULT_QUANTILE_METHOD,
    ) -> None:
        if quantile_method not in QUANTILE_METHODS:
            raise ValueError(
                f"quantile_method must be one of {QUANTILE_METHODS}; got {quantile_method!r}"
            )
        self.percentiles = percentiles
        self.quantile_method = quantile_method

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        durations: list[float],
        weights: list[float] | None = None,
    ) -> DurationDistribution:
        """Fit a distribution from *durations* with optional *weights*.

        Args:
            durations: Duration values (hours).
            weights: Relevance weights for each duration.  If ``None``,
                uniform weights are assumed.

        Returns:
            A :class:`DurationDistribution` with ``distribution_type``
            ``"empirical"`` and weighted p10/p50/p80/p90 percentiles.
        """
        if not durations:
            return DurationDistribution(distribution_type="empirical")

        if weights is not None and len(weights) != len(durations):
            logger.warning(
                "DistributionFitter.fit: weights length %d != durations length %d; "
                "falling back to uniform weights",
                len(weights),
                len(durations),
            )
            weights = None
        w = weights if weights is not None else [1.0 / len(durations)] * len(durations)

        # Map each configured quantile to its named p10/p50/p80/p90 field when it
        # matches; always keep the full set under parameters["percentiles"] so a
        # non-default ``percentiles`` tuple neither crashes on unpacking nor is
        # silently lost.
        quantile_values = {
            q: _weighted_percentile(durations, w, q, method=self.quantile_method)
            for q in self.percentiles
        }
        named = {0.10: "p10", 0.50: "p50", 0.80: "p80", 0.90: "p90"}
        field_kwargs = {
            named[q]: v for q, v in quantile_values.items() if q in named
        }
        dist = DurationDistribution(
            distribution_type="empirical",
            samples=sorted(durations),
            **field_kwargs,
        )
        dist.parameters["percentiles"] = {str(q): v for q, v in quantile_values.items()}
        dist.parameters["quantile_method"] = self.quantile_method
        return dist

    def fit_from_separation(self, separation: OutlierSeparation) -> DurationDistribution:
        """Fit a two-component mixture distribution from an :class:`OutlierSeparation`.

        The routine group drives the primary percentile estimates (``p10`` …
        ``p90``).  When an extended group is also present:

        * ``dist.extended_samples`` and ``dist.mixture_weight`` are populated so
          that :meth:`~DurationDistribution.sample`, :meth:`~DurationDistribution.mean`,
          and :meth:`~DurationDistribution.variance` reflect the full mixture.
        * Mixture-aware ``p80`` / ``p90`` (combining both pools with their
          respective mixture weights) are stored under
          ``parameters["mixture_p80"]`` / ``"mixture_p90"]`` for planners who
          want a single tail quantile that accounts for disrupted executions.
        """
        dist = self.fit(separation.routine, weights=separation.routine_weights)
        dist.parameters["extended_fraction"] = separation.extended_fraction
        dist.parameters["n_routine"] = float(separation.n_routine)
        dist.parameters["n_total"] = float(separation.n_total)
        dist.parameters["outlier_method"] = separation.method
        if separation.threshold is not None:
            dist.parameters["outlier_threshold"] = separation.threshold

        # Gap 1: populate mixture fields when disruption-driven samples exist
        if separation.extended:
            ef = separation.extended_fraction
            dist.extended_samples = list(separation.extended)
            dist.mixture_weight = ef

            # Mixture-aware percentiles: combine both pools with mass-weighted weights.
            # Routine samples carry total mass (1 - ef); extended carry ef.
            # Fall back to uniform extended weights when extended_weights is
            # empty (e.g. OutlierSeparation constructed directly without
            # populating the field) so mixture percentiles are never silently
            # skipped just because the weight list was omitted.
            if ef > 0.0:
                ext_w = (
                    separation.extended_weights
                    if separation.extended_weights
                    else [1.0 / len(separation.extended)] * len(separation.extended)
                )
                combined_d = separation.routine + separation.extended
                combined_w = (
                    [w * (1.0 - ef) for w in separation.routine_weights]
                    + [w * ef for w in ext_w]
                )
                dist.parameters["mixture_p80"] = _weighted_percentile(
                    combined_d, combined_w, 0.80, method=self.quantile_method
                )
                dist.parameters["mixture_p90"] = _weighted_percentile(
                    combined_d, combined_w, 0.90, method=self.quantile_method
                )

        return dist


# ---------------------------------------------------------------------------
# Weighted percentile helper
# ---------------------------------------------------------------------------

def _weighted_percentile(
    values: list[float],
    weights: list[float],
    q: float,
    method: str = DEFAULT_QUANTILE_METHOD,
) -> float:
    """Compute the *q*-th weighted percentile of *values*.

    Uses linear interpolation between adjacent CDF points placed at weighted
    plotting positions: ``"weibull"`` (default) ``C_i / (W + w_i)``, uniform
    weights giving NumPy's ``method="weibull"``; ``"hazen"``
    ``(C_{i-1} + 0.5 w_i) / W``, uniform weights giving ``method="hazen"``.

    Args:
        values: Data points.
        weights: Non-negative weights (need not sum to 1).
        q: Quantile in [0, 1].
        method: ``"weibull"`` or ``"hazen"``.

    Returns:
        Interpolated percentile value.
    """
    if not values:
        return 0.0

    # Sort by value, keeping weights aligned
    pairs = sorted(zip(values, weights), key=lambda p: p[0])
    sorted_vals = [p[0] for p in pairs]
    sorted_w = [p[1] for p in pairs]

    # Validate non-negative weights before any fallback.  Negative weights
    # produce a non-monotone CDF and silently incorrect interpolation; raise
    # early so callers are forced to fix the upstream source rather than
    # receiving wrong percentiles.
    if any(w < 0.0 for w in sorted_w):
        min_w = min(sorted_w)
        raise ValueError(
            f"_weighted_percentile: all weights must be non-negative; "
            f"got minimum weight {min_w:.6g}.  Check the upstream weight "
            f"source (e.g. NeighborSelector relevance_weights or manual "
            f"weight lists passed to DistributionFitter)."
        )

    if method not in QUANTILE_METHODS:
        raise ValueError(f"method must be one of {QUANTILE_METHODS}; got {method!r}")

    if sum(sorted_w) <= 0.0:
        # Degenerate case: all zero weights -> uniform
        sorted_w = [1.0] * len(sorted_vals)
    else:
        # A zero-weight point carries no evidence; drop it so it cannot set
        # the clamp value at either end.
        kept = [(v, w) for v, w in zip(sorted_vals, sorted_w) if w > 0.0]
        sorted_vals = [v for v, _ in kept]
        sorted_w = [w for _, w in kept]
    n = len(sorted_vals)
    total = sum(sorted_w)

    # Weighted plotting positions (see the module docstring).
    cdf: list[float] = []
    cumulative = 0.0
    if method == "weibull":
        # Weighted analogue of i / (n + 1): C_i / (W + w_i).  Increasing in i
        # (C_i grows by w_i while W + w_i changes by w_i - w_{i-1}, and
        # C_i <= W), and equal to i / (n + 1) for uniform weights.
        for w in sorted_w:
            cumulative += w
            cdf.append(cumulative / (total + w))
    else:
        # Hazen midpoint: (C_{i-1} + 0.5 w_i) / W, the analogue of (i - 0.5) / n.
        for w in sorted_w:
            cdf.append((cumulative + 0.5 * w) / total)
            cumulative += w

    # Clamp q to the data range
    if q <= cdf[0]:
        return sorted_vals[0]
    if q >= cdf[-1]:
        return sorted_vals[-1]

    # Linear interpolation between adjacent CDF points
    for i in range(1, n):
        if cdf[i] >= q:
            # Interpolate between i-1 and i
            span = cdf[i] - cdf[i - 1]
            if span <= 0.0:
                return sorted_vals[i]
            frac = (q - cdf[i - 1]) / span
            return sorted_vals[i - 1] + frac * (sorted_vals[i] - sorted_vals[i - 1])

    return sorted_vals[-1]
