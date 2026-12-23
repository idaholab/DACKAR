"""
Regression test: the published results of the PHM outage paper.

Mandelli & Wang, "Data-driven prognostics for nuclear outage emergent work"
(PHM Society, 2026).  This module pins the paper's reported outcomes, so a
change to the analytics that alters them fails here and has to be made on
purpose (update the expected value in the same commit and say why).

What is pinned
--------------
Computed by the code from data in this repository:

- Table 3 and Fig. 3 (execution pipeline, ``unexpected_act_workflow_1``): the
  decision, p80, confidence tier, emergence type and regulatory flag for the
  three holdout scenarios.
- Fig. 4 (planning pipeline, ``unexpected_act_workflow_2``): the RF-22 risk
  register on the 5-component RHR dataset (training outages RF-20 and RF-21):
  ranking, tiers, trend labels, risk scores (Eq. 2) and the ground-truth
  comparison.

Scenario fixtures, not computed (pinned so the paper's inputs stay as
published):

- Criticality, critical-path drag and remaining float.  Without
  ``schedule_data_root`` and LOGOS, Stage E returns each scenario's pre-built
  ``schedule_impact`` artifact (``demo_scenarios.py``), so these values are
  read back, not recomputed.
- Analog counts (5 / 5 / 0).  They equal the number of analogs in each
  scenario's fixture list.  The demo injects no similarity engine, so Stage D
  scores every candidate as a placeholder and applies no similarity
  threshold; the count only checks that the stub index's analogs pass through
  Stage D unchanged.

Known deviations from the paper
-------------------------------
1. Fig. 4 shows a risk score of 2.00 for 1RHS-E-001A; the code gives 1.0.
   The paper's figure predates the fix (#74, Oct 2026) that conditions the
   second factor of Eq. 2 on the cycles with a degradation CR, as Eq. 2 is
   written.  1.0 is the Eq. 2 value; the tier (SME-INFORMED) is unchanged.
2. Scenario 3 (zero analogs): the paper reports no duration estimate ("—"),
   while the code still returns a population fallback p80.  Item D.5 (the
   zero-analog rule) removes it for non-critical, non-regulatory work; the
   strict xfail below turns red once D.5 lands, as a reminder to drop it.

Not reproduced
--------------
- Table 1 (RCP-A, SBR-14, CHG-03 on a 22-component, 150-WO dataset with
  training cycles RF-17 to RF-21).  That dataset is not in the repository, and
  its risk scores cannot come from Eq. 2 as the paper describes the
  components: with N = 5 training cycles, Eq. 2 reduces to
  ``(cycles with degradation CR and emergent work) / N x w``, so two prior
  emergent records give at most 2/5 x 2.0 = 0.8 (Table 1: 1.70) and one gives
  at most 0.4 (Table 1: 0.80).  ``TestTable1Bound`` records this.  The trend
  scores in Table 1 (1.00, 0.40, 0.70) are consistent with Eq. 1.
- The cross-phase saving (37%, 23 h to 14.5 h) is arithmetic on scenario
  constants (8.5 h mobilization) in the cross-phase notebook, not library code.
"""
from __future__ import annotations

import contextlib
import io

import pytest

import demo_scenarios
import pipeline as planning_pipeline
from dackar.outage.outage_uncertainty.services.causal_scoring_service import CausalScoringService


# ---------------------------------------------------------------------------
# Table 3 and Fig. 3: execution pipeline
# ---------------------------------------------------------------------------

# Scenario → expected values, from Table 3, Fig. 3 and Section 6.2.
TABLE_3 = {
    "SCENARIO_RCP_SEAL": dict(
        decision="ESCALATE", analogs=5, p80=54.0, tier="data_supported",
        emergence_type="regulatory_driven", regulatory=True,
        criticality="critical", cp_drag=48.0),
    "SCENARIO_SNUBBER_EXT": dict(
        decision="DEFER", analogs=5, p80=9.5, tier="data_supported",
        emergence_type="scope_expansion", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=28.0),
    "SCENARIO_UNKNOWN_COMPONENT": dict(
        decision="MONITOR", analogs=0, p80=None, tier="low_confidence",
        emergence_type="truly_unplanned", regulatory=False,
        criticality="non_critical", cp_drag=0.0),
}


@pytest.fixture(scope="module")
def execution_results():
    """Stage A-G artifacts of the three Table 3 scenarios, keyed by scenario name."""
    return {name: demo_scenarios.run_pipeline(getattr(demo_scenarios, name))
            for name in TABLE_3}


@pytest.mark.parametrize("scenario", list(TABLE_3))
class TestTable3:

    def test_decision(self, execution_results, scenario):
        rec = execution_results[scenario]["recommendation"]
        assert rec["decision_status"] == TABLE_3[scenario]["decision"]

    def test_analog_count(self, execution_results, scenario):
        # Equals the fixture list length: the stub index's analogs pass through
        # Stage D unchanged (no similarity threshold without a similarity engine).
        analogs = execution_results[scenario]["analogs"]["analogs"]
        assert len(analogs) == TABLE_3[scenario]["analogs"]

    def test_p80(self, execution_results, scenario):
        expected = TABLE_3[scenario]["p80"]
        if expected is None:
            pytest.skip("zero-analog case: see test_zero_analog_case_has_no_estimate")
        dd = execution_results[scenario]["analogs"]["duration_distribution"]
        assert dd["p80_hours"] == pytest.approx(expected)

    def test_confidence_tier(self, execution_results, scenario):
        dd = execution_results[scenario]["analogs"]["duration_distribution"]
        assert dd["confidence_tier"] == TABLE_3[scenario]["tier"]
        summary = execution_results[scenario]["recommendation"]["executive_summary"]
        assert summary["confidence_tier"] == TABLE_3[scenario]["tier"]

    def test_emergence_type_and_regulatory_flag(self, execution_results, scenario):
        intake = execution_results[scenario]["intake"]
        assert intake["emergence_type"] == TABLE_3[scenario]["emergence_type"]
        assert intake["has_regulatory_constraint"] is TABLE_3[scenario]["regulatory"]

    def test_criticality_and_cp_drag(self, execution_results, scenario):
        # Fixture values: Stage E returns the scenario's pre-built artifact
        # (see the module docstring).
        schedule = execution_results[scenario]["schedule"]
        assert schedule["float_analysis"]["criticality_label"] == TABLE_3[scenario]["criticality"]
        assert schedule["cp_impact"]["cp_drag_hours"] == pytest.approx(TABLE_3[scenario]["cp_drag"])


def test_snubber_float_remaining_after_insertion(execution_results):
    # Section 6.2: "28 h of schedule float remaining after insertion".  A
    # fixture value, like the drag above.
    fa = execution_results["SCENARIO_SNUBBER_EXT"]["schedule"]["float_analysis"]
    assert fa["remaining_float_after"] == pytest.approx(TABLE_3["SCENARIO_SNUBBER_EXT"]["remaining_float"])


@pytest.mark.xfail(strict=True, reason="D.5: the zero-analog rule removes the fallback "
                                       "estimate for non-critical, non-regulatory work")
def test_zero_analog_case_has_no_estimate(execution_results):
    # Table 3 reports no p80 ("—") for the zero-analog scenario.
    dd = execution_results["SCENARIO_UNKNOWN_COMPONENT"]["analogs"]["duration_distribution"]
    assert dd.get("p80_hours") is None


# ---------------------------------------------------------------------------
# Fig. 4: planning pipeline risk register (RF-22 holdout)
# ---------------------------------------------------------------------------

# (component, tier, trend label, risk score Eq. 2), in register order.
FIG_4 = [
    ("1RHS-P-001A", "data_supported", "escalating", 2.0),
    ("1RHS-E-001A", "sme_informed", "escalating", 1.0),   # paper: 2.00, see deviation 1
    ("1CSP-P-001B", "sme_informed", "escalating", 0.0),
    ("1CCW-P-002A", None, "insufficient_data", 0.0),
    ("1RHS-V-001A", None, "insufficient_data", 0.0),
]


@pytest.fixture(scope="module")
def planning_results():
    """The planning pipeline's results on the 5-component RHR dataset (Fig. 4)."""
    # run_pipeline prints a report; keep the test output clean.
    with contextlib.redirect_stdout(io.StringIO()):
        return planning_pipeline.run_pipeline(include_ground_truth=True)


class TestFig4:

    def test_setup(self, planning_results):
        assert planning_results["training_outages"] == ["RF-20", "RF-21"]
        assert planning_results["holdout_outage"] == "RF-22"

    def test_register_order_tiers_and_trends(self, planning_results):
        register = planning_results["stage_g"]["risk_register"]
        got = [(e["component_id"], e["confidence_tier"], e["trend_label"]) for e in register]
        assert got == [row[:3] for row in FIG_4]

    def test_risk_scores(self, planning_results):
        register = planning_results["stage_g"]["risk_register"]
        scores = {e["component_id"]: e["causal_score"] for e in register}
        for cid, _, _, score in FIG_4:
            assert scores[cid] == pytest.approx(score), cid

    def test_trend_path_entry(self, planning_results):
        # Fig. 4 marks 1CSP-P-001B "SME-INFORMED (T)": in the register through
        # the trend path only, with no emergent precedent.
        entry = next(e for e in planning_results["stage_g"]["risk_register"]
                     if e["component_id"] == "1CSP-P-001B")
        assert entry["tier_reason"] == "escalating_trend_no_emergent_precedent"
        assert entry["trend_score"] >= 0.5

    def test_ground_truth(self, planning_results):
        gt = planning_results["ground_truth_comparison"]
        assert sorted(gt["true_positives"]) == ["1RHS-E-001A", "1RHS-P-001A"]
        assert gt["false_positives"] == ["1CSP-P-001B"]
        assert gt["false_negatives"] == []
        assert sorted(gt["true_negatives_confirmed"]) == ["1CCW-P-002A", "1RHS-V-001A"]


# ---------------------------------------------------------------------------
# Table 1: why its risk scores cannot be reproduced
# ---------------------------------------------------------------------------

def _history(n_training, n_emergent):
    """Degradation CR before every training outage; critical-path emergent
    work in the last ``n_emergent`` of them.

    Args:
        n_training: Number of training outages (RF-17 onwards).
        n_emergent: How many of the last outages have emergent work.

    Returns:
        ``(outage ids, the component's history records)``.
    """
    outages = [f"RF-{17 + i}" for i in range(n_training)]
    emergent = set(outages[n_training - n_emergent:])
    return outages, {
        "crs_by_cycle": {f"{o} prep": [{"cr_id": f"CR-{o}", "cr_category": "degradation"}]
                         for o in outages},
        "activities_by_outage": {
            o: [{"activity_id": f"ACT-{o}", "emergent_flag": True, "on_critical_path": True}]
            if o in emergent else []
            for o in outages},
    }


class TestEq2Conditioning:
    """Deviation 1: Eq. 2's second factor counts only the outages that had both
    a degradation CR and emergent work."""

    def test_emergent_work_without_a_cr_does_not_count(self):
        # CRs before cycles 1, 3 and 5; critical-path emergent work in cycles
        # 2 and 3.  Only cycle 3 has both: 3/5 x 1/3 x 2.0 = 0.4.  The
        # unconditioned count (emergent work in 2 cycles) would give 0.8.
        outages = [f"RF-{17 + i}" for i in range(5)]
        deg, emergent = {outages[0], outages[2], outages[4]}, {outages[1], outages[2]}
        history = {
            "crs_by_cycle": {f"{o} prep": [{"cr_id": f"CR-{o}", "cr_category": "degradation"}]
                             for o in deg},
            "activities_by_outage": {
                o: [{"activity_id": f"ACT-{o}", "emergent_flag": True, "on_critical_path": True}]
                if o in emergent else []
                for o in outages},
        }
        result = CausalScoringService().compute({"X": history}, {}, outages)["X"]
        assert result["n_outages_with_degradation_cr"] == 3
        assert result["n_outages_with_emergent_activity"] == 2
        assert result["criticality_weight"] == 2.0
        assert result["causal_score"] == pytest.approx(0.4)


class TestTable1Bound:
    """Eq. 2 with N = 5 bounds the score by (emergent cycles / 5) x 2.0."""

    # Table 1 reports 1.70 for two prior emergent records and 0.80 for one;
    # Eq. 2 gives exactly 0.8 and 0.4.
    @pytest.mark.parametrize("n_emergent", [pytest.param(2, id="table1-1.70"),
                                            pytest.param(1, id="table1-0.80")])
    def test_prior_emergent_records_cap_the_score(self, n_emergent):
        outages, history = _history(5, n_emergent)
        score = CausalScoringService().compute({"X": history}, {}, outages)["X"]["causal_score"]
        assert score == pytest.approx(n_emergent / 5 * 2.0)
