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

Acceptance tests for four rule changes
----------------------------------------
Components in the dataset exercise four rule changes (the zero-analog rule,
the MONITOR tier, the stable-overrun rule and the frequency-trend rule), all
implemented; ``TestPlanningRuleAcceptance`` checks each.

- MONITOR tier (2FWS-P-001A, rs 0.4; 2CCW-P-001A, rs 0.2): one emergent outage and no
  escalating trend is listed as MONITOR (previously SME-INFORMED).
- Stable overrun (2TBS-B-003A): a high but stable overrun (about 1.30, not worsening)
  does not add to the trend score (previously 0.6, escalating).
- Frequency trend (2AFW-P-001A): a burst of degradation CRs in RF-18 that has died out
  reads as a falling frequency: the recent half of the training cycles is
  compared with the earliest half (previously only the first two training
  cycles, which read it as rising).
- Zero-analog rule (AFW_DRAIN_VALVE): zero analogs on non-critical, non-regulatory work
  gives MONITOR with no duration estimate presented (previously an automatic
  DEFER with a 5.2 h estimate).
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest

import dackar.outage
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
    ("2EGS-G-001A", "data_supported", "escalating", 0.7, 1.6),
    ("2RCS-E-001A", "sme_informed", "no_signal", 0.0, 1.6),       # SME override
    ("2RHS-P-001A", "sme_informed", "moderate", 0.4, 0.8),
    ("2RCS-S-014A", "sme_informed", "moderate", 0.3, 0.6),
    ("2SIS-V-012A", "sme_informed", "escalating", 0.7, 0.0),      # first failure
    ("2FWS-P-001A", "monitor", "insufficient_data", 0.0, 0.4),    # MONITOR tier
    ("2CCW-P-001A", "monitor", "insufficient_data", 0.0, 0.2),    # MONITOR tier
    ("2RCS-H-001A", "low_confidence_watch", "moderate", 0.3, 0.0),
    ("2TBS-B-003A", "low_confidence_watch", "moderate", 0.3, 0.0),  # stable overrun
    ("2AFW-P-001A", "low_confidence_watch", "moderate", 0.3, 0.0),  # frequency trend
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
    "2FWS-P-001A": "weak_causal_evidence",
    "2CCW-P-001A": "weak_causal_evidence",
    "2TBS-B-003A": "weak_trend_signal",
    "2AFW-P-001A": "weak_trend_signal",
}


@pytest.fixture(scope="module")
def planning_results():
    with contextlib.redirect_stdout(io.StringIO()):
        return planning_pipeline.run_pipeline(
            include_ground_truth=True, dataset=u2.load_planning_dataset())


def test_planning_cards_use_the_generic_text(planning_results):
    # Unit 2 has no hand-written narratives, so every flagged component's card
    # is built from its own tier and scores.
    recs = planning_results["stage_g"]["recommendations"]
    assert recs
    for cid, rec in recs.items():
        comp = next(c for c in u2.load_planning_dataset()["components"] if c["component_id"] == cid)
        assert rec["finding"].startswith(f"{comp['description']}: tier '{rec['confidence_tier']}'")
        assert rec["recommendation"] == (
            "Review the evidence chain with the cognizant engineer before the outage.")


def test_planning_dataset_missing_a_key_is_rejected():
    dataset = dict(u2.load_planning_dataset())
    del dataset["cycle_order"]
    with pytest.raises(ValueError, match="cycle_order"):
        planning_pipeline.run_pipeline(dataset=dataset)


def _entry(results, cid):
    return next(e for e in results["stage_g"]["risk_register"] if e["component_id"] == cid)


class TestPlanningRegister:

    def test_setup(self, planning_results):
        assert planning_results["plant"] == "Millbrook Nuclear Station Unit 2"
        assert planning_results["training_outages"] == ["RF-17", "RF-18", "RF-19", "RF-20", "RF-21"]
        assert planning_results["holdout_outage"] == "RF-22"

    def test_stage_a_and_b_quality_gates(self, planning_results):
        # The NLP gate passes because workflow 2's known-word set includes the
        # Unit 2 equipment and test terms (pipeline.py); without them about
        # 17.5% of the tokens are unknown and the gate warns.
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

    def test_eq2_is_conditioned_on_degradation_crs(self, planning_results):
        # 2EPS-B-001B had critical-path emergent work in RF-19 with no CR
        # before it: Eq. 2 gives 0 and RF-22's repeat is missed.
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

    def test_trend_details_behind_the_trend_rules(self, planning_results):
        d = planning_results["stage_d"]
        # Frequency trend: recent half (RF-20, RF-21: 0 + 0) minus earliest half
        # (RF-17, RF-18: 0 + 3) degradation CRs.
        assert d["2AFW-P-001A"]["freq_slope"] == pytest.approx(-3.0)
        assert d["2AFW-P-001A"]["deg_counts_by_cycle"]["RF-18 prep"] == 3
        # Stable overrun: high mean overrun, but not worsening; flat CR frequency.
        assert d["2TBS-B-003A"]["overrun_mean"] > 1.15
        assert d["2TBS-B-003A"]["overrun_slope_positive"] is False
        assert d["2TBS-B-003A"]["freq_slope"] == pytest.approx(0.0)
        # Generator: rising CR frequency (RF-17/18: 2 -> RF-20/21: 3).
        assert d["2EGS-G-001A"]["freq_slope"] == pytest.approx(1.0)


class TestPlanningRuleAcceptance:
    """The behavior each planning rule change asks for."""

    @pytest.mark.parametrize("cid", ["2FWS-P-001A", "2CCW-P-001A"])
    def test_single_event_is_monitor(self, planning_results, cid):
        # 0 < rs < 0.5 without an escalating trend: on the register, but as
        # MONITOR, with no pre-staging action.
        e = _entry(planning_results, cid)
        assert e["confidence_tier"] == "monitor"
        rec = planning_results["stage_g"]["recommendations"][cid]
        assert rec["category"] == "Monitor"

    def test_d10_stable_overrun_does_not_count(self, planning_results):
        e = _entry(planning_results, "2TBS-B-003A")
        assert e["trend_score"] == pytest.approx(0.3)
        assert e["trend_label"] == "moderate"

    def test_early_burst_is_not_rising(self, planning_results):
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
        decision="DEFER", analogs=3, p80=11.85, tier="sme_informed",
        emergence_type="scope_expansion", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=164.15),
    "AFW_DRAIN_VALVE": dict(
        decision="MONITOR", analogs=0, p80=5.2, tier="low_confidence",
        emergence_type="discovery", regulatory=False,
        criticality="non_critical", cp_drag=0.0, remaining_float=206.8),
}


@pytest.fixture(scope="module")
def execution_results():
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

    def test_artifacts_match_their_schemas(self, execution_results, scenario):
        import jsonschema
        schemas = Path(dackar.outage.__file__).parent / "schemas"

        def check(artifact, name):
            schema = json.loads((schemas / f"{name}.json").read_text(encoding="utf-8"))
            errors = [e.message for e in jsonschema.Draft7Validator(schema).iter_errors(artifact)]
            assert not errors, f"{name}: {errors[:3]}"

        check(u2._activity(scenario), "emergent_activity")
        res = execution_results[scenario]
        for key, name in [("intake", "activity_intake_result"),
                          ("timeline", "component_event_timeline"),
                          ("temporal", "temporal_event_chain"),
                          ("analogs", "historical_analogs"),
                          ("schedule", "schedule_impact_assessment"),
                          ("options", "insertion_options"),
                          ("recommendation", "outage_activity_recommendation")]:
            check(res[key], name)


def test_analogs_come_from_the_generated_history(execution_results):
    # The RCP-1 analogs are the five training-outage emergent seal jobs.
    analogs = execution_results["RCP1_SEAL_LEAK"]["analogs"]["analogs"]
    history = {a["activity_id"] for a in u2.load_dataset()["activities"]
               if a["component_id"] == "2RCS-P-001A" and a["emergent_flag"]}
    assert len(history) == 5
    ids = {a["source_activity_id"] for a in analogs}
    assert ids == history


def test_zero_analog_is_monitor_with_no_estimate(execution_results):
    # Zero-analog rule: zero analogs on non-critical, non-regulatory work gives MONITOR,
    # never an automatic DEFER, and no duration estimate is presented.  Stage
    # D keeps a planned-duration reference (Stage E still needs a duration to
    # size the schedule impact), labelled reference-only.
    res = execution_results["AFW_DRAIN_VALVE"]
    rec = res["recommendation"]
    assert rec["decision_status"] == "MONITOR"
    assert rec["executive_summary"]["duration_p50_hours"] is None
    assert rec["history_summary"]["duration_p80_hours"] is None
    # Stage F's top option is kept for reference but marked not recommended.
    assert rec["primary_recommendation"]["decision_note"].startswith("Not recommended")
    dd = res["analogs"]["duration_distribution"]
    assert dd["reference_only"] is True and dd["estimate_basis"] == "planned_duration"
