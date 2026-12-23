"""
Unit tests for the pre-outage planning scores.

- ``RiskTierService.assign_tier``: a component enters the register through
  ``causal_score >= 0.5`` or an escalating trend; weaker causal evidence is
  listed as MONITOR.
- ``TrendAnalysisService``: the overrun term counts only when the mean ratio is
  above 1.15 *and* worsening; the frequency term compares the most
  recent half of the training cycles with the earliest half.
"""
from __future__ import annotations

import pytest

from dackar.outage.outage_uncertainty.services.risk_tier_service import (
    TIER_PRIORITY,
    RiskTierService,
)
from dackar.outage.outage_uncertainty.services.trend_analysis_service import (
    TrendAnalysisService,
)


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------

class TestAssignTier:

    @pytest.mark.parametrize("score,trend,tier,reason", [
        (2.0, "no_signal", "data_supported", "strong_causal_evidence"),
        (1.5, "no_signal", "data_supported", "strong_causal_evidence"),
        (0.8, "no_signal", "sme_informed", "partial_causal_evidence"),
        (0.5, "moderate", "sme_informed", "partial_causal_evidence"),
        (0.4, "escalating", "sme_informed", "escalating_trend_weak_causal_evidence"),
        (0.0, "escalating", "sme_informed", "escalating_trend_no_emergent_precedent"),
        (0.4, "moderate", "monitor", "weak_causal_evidence"),
        (0.2, "insufficient_data", "monitor", "weak_causal_evidence"),
        (0.0, "moderate", "low_confidence_watch", "weak_trend_signal"),
        (0.0, "stable", None, None),
        (0.0, "no_signal", None, None),
    ])
    def test_rules(self, score, trend, tier, reason):
        assert RiskTierService().assign_tier("C1", score, trend) == (tier, reason)

    def test_sme_override_still_applies_to_strong_evidence(self):
        svc = RiskTierService(sme_override_ids={"C1"})
        assert svc.assign_tier("C1", 1.6, "no_signal") == (
            "sme_informed", "sme_override_predictable_progressive_degradation")
        assert svc.assign_tier("C2", 1.6, "no_signal")[0] == "data_supported"

    def test_monitor_ranks_between_sme_informed_and_watch(self):
        order = sorted(TIER_PRIORITY, key=TIER_PRIORITY.get)
        assert order == ["data_supported", "sme_informed", "monitor",
                         "low_confidence_watch", None]


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------

def _history(deg, obs=None, ratios=None):
    """Component history over cycles C0..Cn-1 (deg / obs CRs per cycle)."""
    obs = obs or [0] * len(deg)
    crs = {}
    for i, (d, o) in enumerate(zip(deg, obs)):
        crs[f"C{i} prep"] = ([{"cr_category": "degradation"}] * d
                             + [{"cr_category": "observation"}] * o)
    wos = {}
    for i, r in enumerate(ratios or []):
        wos.setdefault(f"C{i} prep", []).append({
            "planned_duration_hrs": 10.0, "actual_duration_hrs": 10.0 * r,
            "created_date": f"2020-01-{i + 1:02d}"})
    return {"crs_by_cycle": crs, "wos_by_cycle": wos}


def _trend(history, n_training, n_cycles=None):
    n_cycles = n_cycles or n_training + 1
    cycles = [f"C{i} prep" for i in range(n_cycles)]
    training = [f"C{i}" for i in range(n_training)]
    return TrendAnalysisService().compute({"X": history}, cycles, training)["X"]


class TestFrequencyTrend:

    def test_two_training_cycles_compare_later_with_earlier(self):
        assert _trend(_history([1, 3, 0]), 2)["freq_slope"] == pytest.approx(2.0)
        assert _trend(_history([3, 1, 0]), 2)["freq_slope"] == pytest.approx(-2.0)

    def test_halves_of_five_cycles_leave_out_the_middle(self):
        # Earliest half C0+C1, recent half C3+C4; C2 is not counted.
        assert _trend(_history([0, 3, 9, 0, 0, 0]), 5)["freq_slope"] == pytest.approx(-3.0)
        assert _trend(_history([1, 0, 9, 0, 1, 0]), 5)["freq_slope"] == pytest.approx(0.0)
        assert _trend(_history([0, 0, 0, 1, 1, 0]), 5)["freq_slope"] == pytest.approx(2.0)

    def test_halves_of_four_cycles(self):
        assert _trend(_history([1, 0, 1, 2, 0]), 4)["freq_slope"] == pytest.approx(2.0)

    def test_early_burst_does_not_score(self):
        t = _trend(_history([0, 3, 1, 0, 0, 0]), 5)
        assert t["freq_slope"] < 0
        assert t["trend_score"] == pytest.approx(0.0)

    def test_rising_frequency_scores(self):
        t = _trend(_history([0, 0, 1, 1, 2, 0]), 5)
        assert t["trend_score"] == pytest.approx(0.4)
        assert t["trend_label"] == "moderate"

    def test_cycle_order_not_training_order_sets_time(self):
        # Training outages listed out of time order are sorted by cycle_order.
        cycles = ["C0 prep", "C1 prep", "C2 prep"]
        hist = _history([0, 2, 0])
        t = TrendAnalysisService().compute({"X": hist}, cycles, ["C1", "C0"])["X"]
        assert t["freq_slope"] == pytest.approx(2.0)

    def test_training_cycle_missing_from_cycle_order_is_ignored(self, caplog):
        # CX has no place in time; counted as the most recent cycle it would
        # turn the rising C0 -> C1 trend into a falling one.
        cycles = ["C0 prep", "C1 prep", "C2 prep"]
        hist = _history([1, 2, 0])
        with caplog.at_level("WARNING"):
            t = TrendAnalysisService().compute({"X": hist}, cycles, ["C0", "C1", "CX"])["X"]
        assert t["freq_slope"] == pytest.approx(1.0)
        assert "CX prep" in caplog.text

    def test_missing_training_cycle_is_reported_once_per_call(self, caplog):
        cycles = ["C0 prep", "C1 prep", "C2 prep"]
        histories = {cid: _history([1, 2, 0]) for cid in ("X", "Y", "Z")}
        with caplog.at_level("WARNING"):
            TrendAnalysisService().compute(histories, cycles, ["C0", "C1", "CX"])
        assert sum("CX prep" in r.getMessage() for r in caplog.records) == 1

    def test_one_training_cycle_has_no_trend(self):
        assert _trend(_history([2, 0]), 1)["freq_slope"] is None

    def test_only_current_cycle_crs_still_count(self):
        # No training CRs: the pre-outage cycle's count is the signal.
        assert _trend(_history([0, 0, 2]), 2)["freq_slope"] == pytest.approx(2.0)


class TestOverrunTrend:

    def test_high_and_worsening_counts(self):
        t = _trend(_history([0, 0, 0], ratios=[1.2, 1.3]), 2)
        assert t["overrun_slope_positive"] is True
        assert t["trend_score"] == pytest.approx(0.3)

    def test_high_but_stable_does_not_count(self):
        t = _trend(_history([0, 0, 0], ratios=[1.34, 1.30, 1.27]), 2)
        assert t["overrun_mean"] > 1.15 and t["overrun_slope_positive"] is False
        assert t["trend_score"] == pytest.approx(0.0)

    def test_worsening_but_low_does_not_count(self):
        t = _trend(_history([0, 0, 0], ratios=[0.9, 1.1]), 2)
        assert t["overrun_slope_positive"] is True
        assert t["trend_score"] == pytest.approx(0.0)
