"""
Regression test: the published results of the PHM outage paper.

Mandelli & Wang, "Data-driven prognostics for nuclear outage emergent work"
(PHM Society, 2026).  This module pins the paper's reported outcomes that the
code reproduces from data in this repository, so a change to the analytics
that alters them fails here and has to be made on purpose (update the expected
value in the same commit and say why).

What is pinned
--------------
- Table 3 and Fig. 3 (execution pipeline, ``unexpected_act_workflow_1``): the
  decision, analog count, p80, confidence tier, emergence type, regulatory
  flag, criticality, critical-path drag and remaining float for the three
  holdout scenarios.
- Fig. 4 (planning pipeline, ``unexpected_act_workflow_2``): the RF-22 risk
  register on the 5-component RHR dataset (training outages RF-20 and RF-21):
  ranking, tiers, trend labels, risk scores (Eq. 2) and the ground-truth
  comparison.

Known deviations from the paper
-------------------------------
1. Fig. 4 shows a risk score of 2.00 for 1RHS-E-001A; the code gives 1.0.
   The paper's figure predates the fix (#74, Oct 2026) that conditions the
   second factor of Eq. 2 on the cycles with a degradation CR, as Eq. 2 is
   written.  1.0 is the Eq. 2 value; the tier (SME-INFORMED) is unchanged.
2. Scenario 3 (zero analogs): the paper reports no duration estimate ("—").
   With the zero-analog rule the recommendation presents none on
   MONITOR; Stage D still carries the planned-duration fallback internally,
   labelled reference-only, because Stage E needs a duration.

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
        criticality="critical", cp_drag=48.0, feasible_options=2),
    "SCENARIO_SNUBBER_EXT": dict(
        decision="DEFER", analogs=5, p80=9.5, tier="data_supported",
        emergence_type="scope_expansion", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=28.0, feasible_options=5),
    "SCENARIO_UNKNOWN_COMPONENT": dict(
        decision="MONITOR", analogs=0, p80=None, tier="low_confidence",
        emergence_type="discovery", regulatory=False,
        criticality="non_critical", cp_drag=0.0, feasible_options=4),
}


@pytest.fixture(scope="module")
def execution_results():
    return {name: demo_scenarios.run_pipeline(getattr(demo_scenarios, name))
            for name in TABLE_3}


@pytest.mark.parametrize("scenario", list(TABLE_3))
class TestTable3:

    def test_decision(self, execution_results, scenario):
        rec = execution_results[scenario]["recommendation"]
        assert rec["decision_status"] == TABLE_3[scenario]["decision"]

    def test_analog_count(self, execution_results, scenario):
        analogs = execution_results[scenario]["analogs"]["analogs"]
        assert len(analogs) == TABLE_3[scenario]["analogs"]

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
        schedule = execution_results[scenario]["schedule"]
        assert schedule["float_analysis"]["criticality_label"] == TABLE_3[scenario]["criticality"]
        assert schedule["cp_impact"]["cp_drag_hours"] == pytest.approx(TABLE_3[scenario]["cp_drag"])


# The zero-analog scenario has no p80 in Table 3; see
# test_zero_analog_case_has_no_estimate.
@pytest.mark.parametrize("scenario", [s for s in TABLE_3 if TABLE_3[s]["p80"] is not None])
def test_p80(execution_results, scenario):
    dd = execution_results[scenario]["analogs"]["duration_distribution"]
    assert dd["p80_hours"] == pytest.approx(TABLE_3[scenario]["p80"])


@pytest.mark.parametrize("scenario", list(TABLE_3))
def test_feasible_option_count(execution_results, scenario):
    # Fig. 3 counts the feasible insertion options (2 / 5 / 4).  The
    # defer-within-the-outage option is newer than the paper and is counted
    # separately: feasible whenever float remains and nothing blocks it.
    options = execution_results[scenario]["options"]["options"]
    paper_set = [o for o in options if o["option_type"] != "defer_within_outage"]
    assert sum(1 for o in paper_set if o["feasible"]) == TABLE_3[scenario]["feasible_options"]
    within = [o for o in options if o["option_type"] == "defer_within_outage"]
    assert [o["feasible"] for o in within] == [scenario != "SCENARIO_RCP_SEAL"]


def test_snubber_float_remaining_after_insertion(execution_results):
    # Section 6.2: "28 h of schedule float remaining after insertion".
    fa = execution_results["SCENARIO_SNUBBER_EXT"]["schedule"]["float_analysis"]
    assert fa["remaining_float_after"] == pytest.approx(TABLE_3["SCENARIO_SNUBBER_EXT"]["remaining_float"])


def test_zero_analog_case_has_no_estimate(execution_results):
    # Table 3 reports no p80 ("—") for the zero-analog scenario.  Under the
    # zero-analog rule the recommendation presents no estimate on
    # MONITOR; Stage D keeps its planned-duration fallback, labelled
    # reference-only, for Stage E.
    rec = execution_results["SCENARIO_UNKNOWN_COMPONENT"]["recommendation"]
    assert rec["decision_status"] == "MONITOR"
    assert rec["history_summary"]["duration_p80_hours"] is None
    assert rec["executive_summary"]["duration_p50_hours"] is None
    dd = execution_results["SCENARIO_UNKNOWN_COMPONENT"]["analogs"]["duration_distribution"]
    assert dd["reference_only"] is True


def test_zero_analog_on_the_critical_path_escalates():
    # Zero-analog rule, critical case: the same zero-analog scenario, but the job lands on
    # the critical path.  No automatic PROCEED: ESCALATE, with the fallback
    # shown as reference only.
    import copy
    scenario = copy.deepcopy(demo_scenarios.SCENARIO_UNKNOWN_COMPONENT)
    fa = scenario["schedule_impact"]["float_analysis"]
    fa.update(criticality_label="critical", is_critical_path_impact=True,
              available_float_before_hours=0.0, remaining_float_after_hours=0.0)
    scenario["schedule_impact"]["cp_impact"].update(cp_drag_hours=6.0)
    rec = demo_scenarios.run_pipeline(scenario)["recommendation"]
    assert rec["decision_status"] == "ESCALATE"
    assert rec["executive_summary"]["duration_reference_only"] is True
    assert rec["history_summary"]["duration_p80_hours"] is not None
    assert any(e["source_type"] == "reference_estimate" for e in rec["evidence_chain"])
    assert rec["analyst_review"]["required"] is True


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
    work in the last ``n_emergent`` of them."""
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


class TestTable1Bound:
    """Eq. 2 with N = 5 bounds the score by (emergent cycles / 5) x 2.0."""

    @pytest.mark.parametrize("n_emergent,table_1_score", [(2, 1.70), (1, 0.80)])
    def test_prior_emergent_records_cap_the_score(self, n_emergent, table_1_score):
        outages, history = _history(5, n_emergent)
        score = CausalScoringService().compute({"X": history}, {}, outages)["X"]["causal_score"]
        assert score == pytest.approx(n_emergent / 5 * 2.0)
        assert score < table_1_score
