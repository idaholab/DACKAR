"""
Regression and acceptance test: the synthetic Millbrook Unit 2 case.

Millbrook Unit 2 (``examples/outage/millbrook_u2/``) is a synthetic plant built
from the PHM paper's description of its planning case study (22 components in
four systems, about 150 work orders, training outages RF-17 to RF-21, RF-22
holdout) and the record formats of the Millbrook Unit 1 demo.  Its RF-22
outage is the LOGOS 68-activity outage example (``rf22_schedule.json``).  It is
a new benchmark, not the paper's Table 1 dataset (see
``test_paper_regression.py``).

What this pins
--------------
- The dataset: it is reproducible from its seed, and the copied RF-22
  schedule is unchanged.
- Planning pipeline: the full RF-22 risk register (order, tiers, trend labels
  and scores, Eq. 1 and Eq. 2) and the comparison with what emerged in RF-22.
- Execution pipeline: decision, analogs, p80, tiers, emergence type,
  regulatory flag, criticality and critical-path drag for three RF-22
  scenarios, with Stage E from an unconstrained CPM on the RF-22 schedule.

Expected values are today's code.  A change to the analytics that alters them
fails here and has to be made on purpose: update the value in the same commit
and say why.

Acceptance tests for the Phase 1-D items
----------------------------------------
Components in the dataset exercise specific planned changes (risk platform
plan, items D.5, D.8, D.10 and D.11).  Each has a strict xfail that describes
the intended behavior; it turns red when the item lands, as a reminder to drop
the marker and update the pinned register.

- D.8  (2FWS-P-001A, rs 0.4; 2CCW-P-001A, rs 0.2): one emergent outage and no
  escalating trend should be listed as MONITOR, not SME-INFORMED.
- D.10 (2TBS-B-003A): a high but stable overrun (about 1.30, not worsening)
  should not add to the trend score.
- D.11 (2AFW-P-001A): a burst of degradation CRs in RF-18 that has died out
  should not read as a rising frequency; today the slope compares only the
  first two training cycles.
- D.5  (AFW_DRAIN_VALVE): zero analogs, non-critical, non-regulatory work
  should give MONITOR with no duration estimate; today it gives DEFER.
"""
from __future__ import annotations

import contextlib
import io

import pytest

import generate_dataset
import millbrook_u2_case as u2
import pipeline as planning_pipeline


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def test_dataset_is_reproducible_from_its_seed():
    fresh = generate_dataset._finalize(generate_dataset.generate())
    assert fresh == generate_dataset.OUTPUT.read_text(encoding="utf-8"), (
        "millbrook_u2_dataset.json is out of date: run generate_dataset.py")


def test_dataset_size_matches_the_paper_description():
    counts = u2.load_dataset()["metadata"]["counts"]
    assert counts["components"] == 22
    assert counts["work_orders"] == 151
    assert counts["condition_reports"] == 98
    assert counts["rf22_ground_truth"] == 7
    groups = {c["system_group"] for c in u2.load_dataset()["components"]}
    assert groups == {"Reactor coolant", "ECCS/RHR", "Emergency AC power", "Secondary/BOP"}


def test_rf22_schedule_is_the_logos_outage_example():
    # Copied from LOGOS doc/demos/rcpsp/outage_demo/npp_outage.json (see
    # README).  The digest is of the parsed JSON, so it does not depend on the
    # line endings git checks the file out with.
    assert generate_dataset.content_digest(u2.SCHEDULE_FILE).startswith("75688d09250c4182")
    schedule = u2.load_rf22_schedule()
    assert schedule["outage"]["start_date"].startswith("2025-04-07")
    assert len(schedule["tasks"]) == 68


def test_rf22_unconstrained_cpm_duration():
    result = generate_dataset.cpm(u2.load_rf22_schedule()["tasks"])
    assert result["duration"] == pytest.approx(238.0)
    assert u2.load_dataset()["metadata"]["rf22_unconstrained_cpm_hours"] == pytest.approx(238.0)


def test_every_component_maps_to_rf22_tasks_that_exist():
    task_ids = {t["task_id"] for t in u2.load_rf22_schedule()["tasks"]}
    for comp in u2.load_dataset()["components"]:
        assert set(comp["rf22_logos_tasks"]) <= task_ids, comp["component_id"]


# ---------------------------------------------------------------------------
# Planning pipeline: RF-22 risk register
# ---------------------------------------------------------------------------

# (component, tier, trend label, trend score Eq. 1, risk score Eq. 2), in
# register order.
REGISTER = [
    ("2RCS-P-001A", "data_supported", "escalating", 0.7, 2.0),
    ("2EGS-G-001A", "data_supported", "moderate", 0.3, 1.6),
    ("2RCS-E-001A", "sme_informed", "no_signal", 0.0, 1.6),       # SME override
    ("2RHS-P-001A", "sme_informed", "moderate", 0.4, 0.8),
    ("2RCS-S-014A", "sme_informed", "moderate", 0.3, 0.6),
    ("2FWS-P-001A", "sme_informed", "insufficient_data", 0.0, 0.4),  # D.8
    ("2CCW-P-001A", "sme_informed", "insufficient_data", 0.0, 0.2),  # D.8
    ("2SIS-V-012A", "sme_informed", "escalating", 0.7, 0.0),      # first failure
    ("2TBS-B-003A", "sme_informed", "escalating", 0.6, 0.0),      # D.10
    ("2AFW-P-001A", "sme_informed", "escalating", 0.7, 0.0),      # D.11
    ("2RCS-H-001A", "low_confidence_watch", "moderate", 0.3, 0.0),
    ("2EPS-B-001B", None, "insufficient_data", 0.0, 0.0),         # no precursor
    ("2RCS-P-001B", None, "no_signal", 0.0, 0.0),
    ("2RCS-E-001B", None, "no_signal", 0.0, 0.0),
    ("2SIS-V-012B", None, "no_signal", 0.0, 0.0),
    ("2RHS-P-001B", None, "no_signal", 0.0, 0.0),
    ("2CTS-V-028A", None, "no_signal", 0.0, 0.0),
    ("2EGS-G-001B", None, "no_signal", 0.0, 0.0),
    ("2EPS-B-001A", None, "insufficient_data", 0.0, 0.0),
    ("2EPS-M-001A", None, "insufficient_data", 0.0, 0.0),
    ("2DCS-B-001A", None, "no_signal", 0.0, 0.0),
    ("2SFC-P-001A", None, "no_signal", 0.0, 0.0),
]

TIER_REASONS = {
    "2RCS-P-001A": "strong_causal_evidence",
    "2RCS-E-001A": "sme_override_predictable_progressive_degradation",
    "2RHS-P-001A": "partial_causal_evidence",
    "2SIS-V-012A": "escalating_trend_no_emergent_precedent",
    "2RCS-H-001A": "weak_trend_signal",
}


@pytest.fixture(scope="module")
def planning_results():
    """The planning pipeline's results on the Millbrook Unit 2 dataset."""
    with contextlib.redirect_stdout(io.StringIO()):
        return planning_pipeline.run_pipeline(
            include_ground_truth=True, dataset=u2.load_planning_dataset())


def _entry(results, cid):
    """The risk-register entry of component *cid* in the planning results."""
    return next(e for e in results["stage_g"]["risk_register"] if e["component_id"] == cid)


class TestPlanningRegister:

    def test_setup(self, planning_results):
        assert planning_results["plant"] == "Millbrook Nuclear Station Unit 2"
        assert planning_results["training_outages"] == ["RF-17", "RF-18", "RF-19", "RF-20", "RF-21"]
        assert planning_results["holdout_outage"] == "RF-22"

    def test_stage_a_and_b_quality_gates(self, planning_results):
        assert planning_results["stage_a"]["quality_summary"]["quality_gate_passed"]
        nlp = planning_results["stage_b"]["nlp_quality"]
        assert nlp["quality_gate_passed"] and not nlp["quality_gate_warning"]

    def test_register_order_tiers_and_trends(self, planning_results):
        got = [(e["component_id"], e["confidence_tier"], e["trend_label"])
               for e in planning_results["stage_g"]["risk_register"]]
        assert got == [row[:3] for row in REGISTER]

    def test_scores(self, planning_results):
        for cid, _, _, trend, risk in REGISTER:
            e = _entry(planning_results, cid)
            assert e["trend_score"] == pytest.approx(trend), cid
            assert e["causal_score"] == pytest.approx(risk), cid

    def test_tier_reasons(self, planning_results):
        for cid, reason in TIER_REASONS.items():
            assert _entry(planning_results, cid)["tier_reason"] == reason, cid

    def test_emergent_work_without_a_degradation_cr_scores_zero(self, planning_results):
        # 2EPS-B-001B had critical-path emergent work in RF-19 with no CR
        # before it: Eq. 2 gives 0 and RF-22's repeat is missed.  (With no
        # degradation CR at all the score is 0 under either form of Eq. 2;
        # the conditioning itself is tested in
        # test_paper_regression.py::TestEq2Conditioning.)
        e = planning_results["stage_e"]["2EPS-B-001B"]
        assert e["n_outages_with_emergent_activity"] == 1
        assert e["n_outages_with_degradation_cr"] == 0
        assert e["causal_score"] == 0.0

    def test_ground_truth(self, planning_results):
        gt = planning_results["ground_truth_comparison"]
        assert sorted(gt["true_positives"]) == [
            "2EGS-G-001A", "2RCS-E-001A", "2RCS-P-001A", "2RCS-S-014A", "2SIS-V-012A"]
        assert sorted(gt["false_positives"]) == [
            "2AFW-P-001A", "2CCW-P-001A", "2FWS-P-001A", "2RCS-H-001A",
            "2RHS-P-001A", "2TBS-B-003A"]
        # 2AFW-V-033A is not in the component list (uncatalogued), so no
        # register can flag it.
        assert sorted(gt["false_negatives"]) == ["2AFW-V-033A", "2EPS-B-001B"]
        assert len(gt["true_negatives_confirmed"]) == 10

    def test_current_trend_details_behind_d10_and_d11(self, planning_results):
        d = planning_results["stage_d"]
        # D.11: today's slope = RF-18 minus RF-17 degradation CRs (3 - 0).
        assert d["2AFW-P-001A"]["freq_slope"] == pytest.approx(3.0)
        assert d["2AFW-P-001A"]["deg_counts_by_cycle"]["RF-21 prep"] == 0
        # D.10: high mean overrun, but not worsening.
        assert d["2TBS-B-003A"]["overrun_mean"] == pytest.approx(1.3022)
        assert d["2TBS-B-003A"]["overrun_slope_positive"] is False


class TestPhase1DAcceptance:
    """Strict xfails: the intended behavior once each plan item lands."""

    @pytest.mark.xfail(strict=True, reason="D.8: 0 < rs < 0.5 without an escalating trend "
                                           "is listed as MONITOR, not SME-INFORMED")
    @pytest.mark.parametrize("cid", ["2FWS-P-001A", "2CCW-P-001A"])
    def test_d8_single_event_is_monitor(self, planning_results, cid):
        e = _entry(planning_results, cid)
        assert e["confidence_tier"] not in ("data_supported", "sme_informed")
        assert "monitor" in str(e["confidence_tier"]).lower()

    @pytest.mark.xfail(strict=True, reason="D.10: overrun adds to the trend only when it is "
                                           "above 1.15 and worsening")
    def test_d10_stable_overrun_does_not_count(self, planning_results):
        # This case must show no CR-frequency trend of its own, so that it
        # tests only the overrun rule.  The expected values need three things
        # together: the overrun rule (a stable overrun adds nothing), the
        # frequency rule that compares the recent half of the training cycles
        # with the earliest half, and CR histories for 2TBS-B-003A and
        # 2RCS-H-001A under which this case keeps no frequency trend of its
        # own under that rule (adjusting them moves one or two CRs between
        # cycles and keeps the totals).
        e = _entry(planning_results, "2TBS-B-003A")
        assert e["trend_score"] == pytest.approx(0.3)
        assert e["trend_label"] == "moderate"

    @pytest.mark.xfail(strict=True, reason="D.11: the frequency trend compares the recent "
                                           "half of the training cycles with the earlier half")
    def test_d11_early_burst_is_not_rising(self, planning_results):
        e = _entry(planning_results, "2AFW-P-001A")
        assert e["trend_label"] != "escalating"


# ---------------------------------------------------------------------------
# Execution pipeline: RF-22 emergent-work scenarios
# ---------------------------------------------------------------------------

SCENARIOS = {
    "RCP1_SEAL_LEAK": dict(
        decision="ESCALATE", analogs=5, p80=51.0, tier="data_supported",
        emergence_type="regulatory_driven", regulatory=True,
        criticality="critical", cp_drag=51.0, remaining_float=0.0),
    "SNUBBER_SCOPE": dict(
        decision="DEFER", analogs=3, p80=9.5, tier="sme_informed",
        emergence_type="scope_expansion", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=166.5),
    "AFW_DRAIN_VALVE": dict(
        decision="DEFER", analogs=0, p80=5.2, tier="low_confidence",
        emergence_type="truly_unplanned", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=206.8),
}


@pytest.fixture(scope="module")
def execution_results():
    """Stage A-G artifacts of every RF-22 scenario, keyed by scenario name."""
    return {name: u2.run_scenario(name) for name in SCENARIOS}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
class TestExecutionScenarios:

    def test_decision(self, execution_results, scenario):
        rec = execution_results[scenario]["recommendation"]
        assert rec["decision_status"] == SCENARIOS[scenario]["decision"]

    def test_analogs(self, execution_results, scenario):
        res = execution_results[scenario]
        assert len(res["analogs"]["analogs"]) == SCENARIOS[scenario]["analogs"]
        dd = res["analogs"]["duration_distribution"]
        assert dd["p80_hours"] == pytest.approx(SCENARIOS[scenario]["p80"])
        assert dd["confidence_tier"] == SCENARIOS[scenario]["tier"]

    def test_intake(self, execution_results, scenario):
        intake = execution_results[scenario]["intake"]
        assert intake["emergence_type"] == SCENARIOS[scenario]["emergence_type"]
        assert intake["has_regulatory_constraint"] is SCENARIOS[scenario]["regulatory"]

    def test_schedule_impact(self, execution_results, scenario):
        schedule = execution_results[scenario]["schedule"]
        fa = schedule["float_analysis"]
        assert fa["criticality_label"] == SCENARIOS[scenario]["criticality"]
        assert fa["remaining_float_after"] == pytest.approx(SCENARIOS[scenario]["remaining_float"])
        assert schedule["cp_impact"]["cp_drag_hours"] == pytest.approx(SCENARIOS[scenario]["cp_drag"])
        assert schedule["cp_impact"]["baseline_cp_hours"] == pytest.approx(238.0)


def test_analogs_come_from_the_generated_history(execution_results):
    # The RCP-1 analogs are the five training-outage emergent seal jobs.
    analogs = execution_results["RCP1_SEAL_LEAK"]["analogs"]["analogs"]
    history = {a["activity_id"] for a in u2.load_dataset()["activities"]
               if a["component_id"] == "2RCS-P-001A" and a["emergent_flag"]}
    assert len(history) == 5
    ids = {a["source_activity_id"] for a in analogs}
    assert ids == history


@pytest.mark.xfail(strict=True, reason="D.5: zero analogs on non-critical, non-regulatory "
                                       "work gives MONITOR, never an automatic DEFER")
def test_d5_zero_analog_is_monitor(execution_results):
    rec = execution_results["AFW_DRAIN_VALVE"]["recommendation"]
    assert rec["decision_status"] == "MONITOR"


@pytest.mark.xfail(strict=True, reason="D.5: no duration estimate without analogs for "
                                       "non-critical, non-regulatory work")
def test_d5_zero_analog_has_no_estimate(execution_results):
    dd = execution_results["AFW_DRAIN_VALVE"]["analogs"]["duration_distribution"]
    assert dd.get("p80_hours") is None
