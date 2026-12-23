"""
Generate the synthetic Millbrook Unit 2 outage-history dataset.

Millbrook Unit 2 is a fictional PWR unit.  Its RF-22 refueling outage is the
68-activity LOGOS outage example (``rf22_schedule.json``, copied from LOGOS
``doc/demos/rcpsp/outage_demo/npp_outage.json``; see ``README.md``).  This
script builds five training cycles of plant history before it (RF-17 to RF-21)
for 22 components in four systems, plus the RF-22 holdout: what really emerged
during RF-22.

The dataset follows the PHM paper's description of its planning case study
(Section 6.1: 22 components, about 150 work orders, training cycles RF-17 to
RF-21, RF-22 holdout) and the record formats of the Millbrook Unit 1 demo
(``unexpected_act_workflow_2/demo_data.py``).  It is NOT the paper's Table 1
dataset, which is not available; every score it produces follows from Eq. 1 and
Eq. 2 applied to the history written here.

Each component's history is written out explicitly in ``PROFILES`` (degradation
and observation CRs per cycle, and whether emergent work occurred and was on
the critical path), so the expected tier of every component can be read from
the table.  The random generator (fixed seed) only fills in dates, durations,
floats and identifiers.

Usage::

    python generate_dataset.py            # rewrites millbrook_u2_dataset.json
    python generate_dataset.py --check    # fails if the committed file differs

All data is synthetic.  No plant records were used.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "millbrook_u2_dataset.json"
SCHEDULE_FILE = HERE / "rf22_schedule.json"
SEED = 20261222

PLANT = "Millbrook Nuclear Station Unit 2"
PLANT_ID = "MILLBROOK-U2"

# Outage start dates, 18 months apart; RF-22 matches rf22_schedule.json.
OUTAGE_START = {
    "RF-17": dt.date(2017, 10, 9),
    "RF-18": dt.date(2019, 4, 8),
    "RF-19": dt.date(2020, 10, 5),
    "RF-20": dt.date(2022, 4, 4),
    "RF-21": dt.date(2023, 10, 9),
    "RF-22": dt.date(2025, 4, 7),
}
TRAINING_OUTAGES = ["RF-17", "RF-18", "RF-19", "RF-20", "RF-21"]
HOLDOUT_OUTAGE = "RF-22"
ALL_OUTAGES = TRAINING_OUTAGES + [HOLDOUT_OUTAGE]
CYCLE_ORDER = [f"{o} prep" for o in ALL_OUTAGES]
OUTAGE_LENGTH_DAYS = 17

# Components whose high-score evidence comes from a predictable progressive
# degradation mechanism: the SME override in RiskTierService applies.
SME_OVERRIDE_IDS = ["2RCS-E-001A"]

# ---------------------------------------------------------------------------
# Components: 22 components in four systems.  ``rf22_tasks`` are the LOGOS
# activities in rf22_schedule.json that work on the component (empty when the
# component has no planned RF-22 work).
# ---------------------------------------------------------------------------
COMPONENTS: List[Dict[str, Any]] = [
    # --- Reactor coolant system -------------------------------------------
    dict(component_id="2RCS-P-001A", description="Reactor Coolant Pump 1 (RCP-1) seal package",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Pump", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.13 (RCS operational leakage)", rf22_tasks=["T24", "T25"],
         family="pump_mechanical_seal", task_family="seal_replacement", discipline="MECH"),
    dict(component_id="2RCS-P-001B", description="Reactor Coolant Pump 2 (RCP-2) seal package",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Pump", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.13 (RCS operational leakage)", rf22_tasks=["T26", "T27"],
         family="pump_mechanical_seal", task_family="seal_replacement", discipline="MECH"),
    dict(component_id="2RCS-H-001A", description="Pressurizer heater bank A",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Heater", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.9 (pressurizer)", rf22_tasks=["T29", "T30"],
         family="heater_element", task_family="heater_replacement", discipline="ELEC"),
    dict(component_id="2RCS-E-001A", description="Steam Generator 1 tube bundle",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Heat Exchanger", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.17 (SG tube integrity)", rf22_tasks=["T20", "T21"],
         family="sg_tube_bundle", task_family="tube_plugging", discipline="MECH"),
    dict(component_id="2RCS-E-001B", description="Steam Generator 2 tube bundle",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Heat Exchanger", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.17 (SG tube integrity)", rf22_tasks=["T22", "T23"],
         family="sg_tube_bundle", task_family="tube_plugging", discipline="MECH"),
    dict(component_id="2RCS-S-014A", description="RCS loop piping snubber group 14",
         system="Reactor Coolant", system_code="RCS", system_group="Reactor coolant",
         component_type="Snubber", regulatory_constraint_flag=False,
         notes="Snubber program (no active Tech Spec action level)", rf22_tasks=[],
         family="snubber", task_family="functional_test", discipline="MECH"),
    # --- ECCS / RHR ----------------------------------------------------------
    dict(component_id="2SIS-V-012A", description="ECCS Train A injection valve (MOV)",
         system="Safety Injection", system_code="SIS", system_group="ECCS/RHR",
         component_type="Valve", regulatory_constraint_flag=True,
         notes="Tech Spec 3.5.2 (ECCS operating)", rf22_tasks=["T12", "T13", "T14", "T15"],
         family="motor_operated_valve", task_family="valve_repair", discipline="MECH"),
    dict(component_id="2SIS-V-012B", description="ECCS Train B injection valve (MOV)",
         system="Safety Injection", system_code="SIS", system_group="ECCS/RHR",
         component_type="Valve", regulatory_constraint_flag=True,
         notes="Tech Spec 3.5.2 (ECCS operating)", rf22_tasks=["T16", "T17", "T18", "T19"],
         family="motor_operated_valve", task_family="valve_repair", discipline="MECH"),
    dict(component_id="2RHS-P-001A", description="RHR Pump A",
         system="Residual Heat Removal", system_code="RHS", system_group="ECCS/RHR",
         component_type="Pump", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.8 / 3.9.5 (RHR)", rf22_tasks=["T46", "T47", "T48"],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
    dict(component_id="2RHS-P-001B", description="RHR Pump B",
         system="Residual Heat Removal", system_code="RHS", system_group="ECCS/RHR",
         component_type="Pump", regulatory_constraint_flag=True,
         notes="Tech Spec 3.4.8 / 3.9.5 (RHR)", rf22_tasks=["T49", "T50"],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
    dict(component_id="2CTS-V-028A", description="Containment isolation valve 28A",
         system="Containment Isolation", system_code="CTS", system_group="ECCS/RHR",
         component_type="Valve", regulatory_constraint_flag=True,
         notes="Tech Spec 3.6.3 (containment isolation valves)", rf22_tasks=["T28"],
         family="air_operated_valve", task_family="valve_test", discipline="MECH"),
    # --- Emergency AC power ------------------------------------------------
    dict(component_id="2EGS-G-001A", description="Emergency Diesel Generator 1 (EDG-1)",
         system="Emergency Diesel Generator", system_code="EGS", system_group="Emergency AC power",
         component_type="Diesel Generator", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.1 / 3.8.2 (AC sources)", rf22_tasks=["T40", "T41", "T42"],
         family="diesel_engine", task_family="engine_overhaul", discipline="MECH"),
    dict(component_id="2EGS-G-001B", description="Emergency Diesel Generator 2 (EDG-2)",
         system="Emergency Diesel Generator", system_code="EGS", system_group="Emergency AC power",
         component_type="Diesel Generator", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.1 / 3.8.2 (AC sources)", rf22_tasks=["T43", "T44", "T45"],
         family="diesel_engine", task_family="engine_overhaul", discipline="MECH"),
    dict(component_id="2EPS-B-001A", description="4160V Class 1E bus 1A breakers",
         system="Electrical Power", system_code="EPS", system_group="Emergency AC power",
         component_type="Switchgear", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.9 (distribution systems)", rf22_tasks=["T64"],
         family="medium_voltage_breaker", task_family="breaker_maintenance", discipline="ELEC"),
    dict(component_id="2EPS-B-001B", description="4160V Class 1E bus 1B breakers",
         system="Electrical Power", system_code="EPS", system_group="Emergency AC power",
         component_type="Switchgear", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.9 (distribution systems)", rf22_tasks=["T65"],
         family="medium_voltage_breaker", task_family="breaker_maintenance", discipline="ELEC"),
    dict(component_id="2EPS-M-001A", description="480V safety-related MCC",
         system="Electrical Power", system_code="EPS", system_group="Emergency AC power",
         component_type="Motor Control Center", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.9 (distribution systems)", rf22_tasks=["T66"],
         family="motor_control_center", task_family="breaker_maintenance", discipline="ELEC"),
    dict(component_id="2DCS-B-001A", description="Class 1E battery bank A",
         system="DC Power", system_code="DCS", system_group="Emergency AC power",
         component_type="Battery", regulatory_constraint_flag=True,
         notes="Tech Spec 3.8.4 (DC sources)", rf22_tasks=["T62"],
         family="battery", task_family="capacity_test", discipline="ELEC"),
    # --- Secondary / balance of plant ----------------------------------------
    dict(component_id="2FWS-P-001A", description="Main Feedwater Pump A",
         system="Main Feedwater", system_code="FWS", system_group="Secondary/BOP",
         component_type="Pump", regulatory_constraint_flag=False,
         notes="Balance of plant (no Tech Spec)", rf22_tasks=["T51", "T52", "T53", "T54"],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
    dict(component_id="2TBS-B-003A", description="Main turbine bearing 3",
         system="Main Turbine", system_code="TBS", system_group="Secondary/BOP",
         component_type="Bearing", regulatory_constraint_flag=False,
         notes="Balance of plant (no Tech Spec)", rf22_tasks=["T32"],
         family="journal_bearing", task_family="bearing_replacement", discipline="MECH"),
    dict(component_id="2CCW-P-001A", description="Component Cooling Water Pump A",
         system="Component Cooling Water", system_code="CCW", system_group="Secondary/BOP",
         component_type="Pump", regulatory_constraint_flag=False,
         notes="No active Tech Spec action level", rf22_tasks=["T55", "T56"],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
    dict(component_id="2SFC-P-001A", description="Spent fuel pool cooling pump 1",
         system="Spent Fuel Pool Cooling", system_code="SFC", system_group="Secondary/BOP",
         component_type="Pump", regulatory_constraint_flag=False,
         notes="No active Tech Spec action level", rf22_tasks=["T36"],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
    dict(component_id="2AFW-P-001A", description="Auxiliary Feedwater Pump A",
         system="Auxiliary Feedwater", system_code="AFW", system_group="Secondary/BOP",
         component_type="Pump", regulatory_constraint_flag=True,
         notes="Tech Spec 3.7.5 (AFW)", rf22_tasks=[],
         family="centrifugal_pump", task_family="pump_overhaul", discipline="MECH"),
]

# ---------------------------------------------------------------------------
# Component histories.
#
# Per cycle RF-17 ... RF-22 (six entries; the last is the RF-22 prep window and
# the RF-22 outage itself, i.e. the holdout):
#   deg  degradation CRs raised in the prep window before that outage
#   obs  observation CRs raised in the same window
#   emg  emergent work during that outage: None, "cp" (on the critical path)
#        or "nc" (off the critical path).  The RF-22 entry is ground truth only.
#   ovr  ratio band for planned WOs: "normal" (0.90-1.10), "high" (1.20-1.40,
#        worsening), or an explicit list of five training ratios.
#
# ``case`` names the behavior the component is there to exercise; the tiers
# are what Eq. 1 / Eq. 2 and RiskTierService give.  Eq. 1's frequency term
# compares the degradation CRs of the earliest two training cycles (RF-17,
# RF-18) with the most recent two (RF-20, RF-21); RF-19 is the middle cycle.
# ---------------------------------------------------------------------------
PROFILES: Dict[str, Dict[str, Any]] = {
    # Strong evidence: emergent work in all 5 training outages, critical path.
    # Eq. 2 = 5/5 x 2.0 = 2.0 -> DATA-SUPPORTED.
    "2RCS-P-001A": dict(case="strong_evidence", deg=[1, 2, 2, 2, 3, 2], obs=[1, 0, 0, 0, 0, 0],
                        emg=["cp", "cp", "cp", "cp", "cp", "cp"], ovr="high"),
    # Strong evidence in 4 of 5, critical path: 4/5 x 2.0 = 1.6 -> DATA-SUPPORTED
    # (and a rising CR frequency, 2 -> 3).
    "2EGS-G-001A": dict(case="strong_evidence", deg=[1, 1, 0, 1, 2, 1], obs=[0, 0, 1, 0, 0, 0],
                        emg=["cp", "cp", None, "cp", "cp", "cp"], ovr="normal"),
    # Same strength (1.6), but SG tube wear is a predictable progressive
    # mechanism: SME override -> SME-INFORMED.
    "2RCS-E-001A": dict(case="sme_override", deg=[1, 1, 1, 1, 1, 1], obs=[0, 0, 0, 0, 0, 0],
                        emg=["cp", "cp", "cp", None, "cp", "cp"], ovr="normal"),
    # Moderate evidence: 2 of 5, critical path: 2/5 x 2.0 = 0.8 -> SME-INFORMED.
    "2RHS-P-001A": dict(case="moderate_evidence", deg=[0, 1, 0, 1, 1, 1], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None, "cp", None, "cp", None, None], ovr="normal"),
    # Moderate evidence: 3 of 5, off the critical path: 3/5 x 1.0 = 0.6.
    "2RCS-S-014A": dict(case="moderate_evidence", deg=[1, 0, 1, 0, 1, 1], obs=[0, 1, 0, 1, 0, 0],
                        emg=["nc", None, "nc", None, "nc", "nc"], ovr="normal"),
    # MONITOR-tier boundary: one emergent outage, critical path, no trend: 1/5 x 2.0 = 0.4
    # -> MONITOR (below 0.5, not escalating).
    "2FWS-P-001A": dict(case="d8_single_event", deg=[0, 0, 1, 0, 0, 0], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None, None, "cp", None, None, None], ovr="normal"),
    # MONITOR-tier boundary: one emergent outage, off the critical path: 1/5 x 1.0 = 0.2
    # -> MONITOR.
    "2CCW-P-001A": dict(case="d8_single_event", deg=[0, 0, 1, 0, 0, 0], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None, None, "nc", None, None, None], ovr="normal"),
    # First failure: escalating CR trend, no emergent history (Eq. 2 = 0)
    # -> SME-INFORMED on trend alone.  It does emerge in RF-22.
    "2SIS-V-012A": dict(case="first_failure", deg=[0, 1, 1, 1, 2, 2], obs=[1, 1, 0, 0, 0, 0],
                        emg=[None, None, None, None, None, "cp"], ovr="normal"),
    # Weak trend only (one obs-only cycle followed by a degradation cycle, in
    # the middle of the window so the frequency term stays flat)
    # -> trend 0.3, moderate -> WATCH.
    "2RCS-H-001A": dict(case="weak_trend", deg=[0, 0, 1, 0, 0, 0], obs=[0, 1, 0, 0, 0, 1],
                        emg=[None, None, None, None, None, None], ovr="normal"),
    # Stable overrun: overrun high (about 1.30) but stable, not worsening (the last
    # ratio is below the first, with margin for half-hour rounding), and a
    # flat CR frequency (1 -> 1).  The overrun no longer counts: trend 0.3
    # (escalation only), moderate -> WATCH.  Counting any mean above 1.15
    # would give 0.6, escalating.
    "2TBS-B-003A": dict(case="d10_stable_overrun", deg=[1, 0, 1, 0, 1, 0], obs=[0, 1, 0, 0, 0, 1],
                        emg=[None, None, None, None, None, None],
                        ovr=[1.34, 1.30, 1.32, 1.29, 1.27]),
    # Frequency trend: burst of degradation CRs early (RF-18), quiet since: the frequency
    # trend is falling (3 -> 0), so only the escalation counts (0.3, WATCH).
    # Comparing just the first two training cycles read it as rising.
    "2AFW-P-001A": dict(case="d11_early_burst", deg=[0, 3, 1, 0, 0, 0], obs=[1, 0, 0, 0, 0, 1],
                        emg=[None, None, None, None, None, None], ovr="normal"),
    # Emergent work with no preceding CRs (truly unplanned): Eq. 2 is
    # conditioned on degradation CRs, so this stays invisible -> false negative
    # in RF-22.
    "2EPS-B-001B": dict(case="unplanned_no_precursor", deg=[0, 0, 0, 0, 0, 0], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None, None, "cp", None, None, "cp"], ovr="normal"),
    # Stable components (true negatives).  RCP-2 and EDG-2 carry known,
    # managed degradation every cycle with no emergent work: Eq. 2 = 0.
    "2RCS-P-001B": dict(case="managed_degradation", deg=[1, 1, 1, 1, 1, 1], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None] * 6, ovr="normal"),
    "2EGS-G-001B": dict(case="managed_degradation", deg=[1, 1, 1, 1, 1, 1], obs=[0, 0, 0, 0, 0, 0],
                        emg=[None] * 6, ovr="normal"),
    "2RCS-E-001B": dict(case="stable", deg=[0] * 6, obs=[1, 1, 1, 1, 1, 1], emg=[None] * 6, ovr="normal"),
    "2RHS-P-001B": dict(case="stable", deg=[0] * 6, obs=[1, 0, 1, 0, 1, 0], emg=[None] * 6, ovr="normal"),
    "2SIS-V-012B": dict(case="stable", deg=[0] * 6, obs=[0, 1, 0, 1, 0, 1], emg=[None] * 6, ovr="normal"),
    "2CTS-V-028A": dict(case="stable", deg=[0] * 6, obs=[1, 1, 0, 1, 1, 0], emg=[None] * 6, ovr="normal"),
    "2EPS-B-001A": dict(case="stable", deg=[0] * 6, obs=[0, 0, 1, 0, 0, 0], emg=[None] * 6, ovr="normal"),
    "2EPS-M-001A": dict(case="stable", deg=[0] * 6, obs=[0] * 6, emg=[None] * 6, ovr="normal"),
    "2DCS-B-001A": dict(case="stable", deg=[0] * 6, obs=[1, 1, 1, 1, 1, 1], emg=[None] * 6, ovr="normal"),
    "2SFC-P-001A": dict(case="stable", deg=[0] * 6, obs=[0, 1, 1, 0, 0, 0], emg=[None] * 6, ovr="normal"),
}

# RF-22 emergent work: the RF-22 activity it follows (anchor) and, for the
# three execution scenarios, the work-order text.  Components not listed here
# follow their last RF-22 task.  Start time, float and critical-path flag come
# from inserting the job after the anchor in the unconstrained CPM.
RF22_EMERGENT_ANCHORS = {
    "2RCS-P-001A": ("T11", "2RCS-P-001A MECH SEAL REPL — EMERGENT — SEAL LEAKAGE ~2 GPM FOUND "
                           "DURING RCS LEAK CHECK. TS 3.4.13 ENTRY. REF {cr}"),
    "2RCS-S-014A": ("T28", "2RCS-S-014A ADDL SNUBBER FUNCTIONAL TEST — EMERGENT — SCOPE EXPANSION "
                           "TO 2 ADDL SNUBBERS FOLLOWING TEST FAILURE. REF {cr}"),
}

# The RF-22 emergent work on a component that is not in the component list
# (no history, no analogs): the zero-analog execution scenario.
UNCATALOGUED_RF22 = dict(
    component_id="2AFW-V-033A", description="AFW pump A discharge drain valve",
    system_code="AFW", discipline="MECH", duration=4.0, anchor="T56",
    text="2AFW-V-033A DRAIN VLV PACKING LKG NOTED DURING WALKDOWN — EMERGENT — "
         "REPACK VLV. NO PRIOR HISTORY ON THIS VALVE.",
)

# ---------------------------------------------------------------------------
# Text templates (kept within the Stage B NLP vocabulary of the planning demo)
# ---------------------------------------------------------------------------
# obs / deg are lists of variants; the variant is chosen by the cycle index and
# the CR's position in the cycle, so a component's history reads as a
# progression rather than one repeated sentence.  {v} is a reading that rises
# with each degradation CR on the component.
_FAMILY_TEXT = {
    "pump_mechanical_seal": dict(
        obs=["{tag} seal leakoff flow noted above baseline during monthly surveillance. Monitor.",
             "{tag} minor seal drip noted during walkdown. Monitor."],
        deg=["{tag} seal leakoff flow elevated ({v} gpm vs 0.5 gpm baseline). Seal face wear possible. Recommend repl next outage.",
             "{tag} mechanical seal leakage trending high ({v} gpm). Seal face wear possible. Recommend repl next outage.",
             "{tag} seal leakoff {v} gpm, above prior readings. Repeat seal degradation. Recommend full seal repl next outage."],
        v=(0.8, 0.15),
        planned="{tag} MECH SEAL INSP & PARTIAL REPL PER PROC",
        emergent="{tag} MECH SEAL REPL — EMERGENT — SEAL LEAKAGE ABOVE LIMITS FOUND DURING INSP. REF {cr}",
        base_hours=16.0, emergent_hours=(40.0, 56.0)),
    "sg_tube_bundle": dict(
        obs=["{tag} eddy current results acceptable. Minor tube wear indications noted. Monitor."],
        deg=["{tag} eddy current found tube wall loss on {v} tubes above prior results. Tube wear trending. Plugging possible.",
             "{tag} eddy current found {v} tubes with wear above limits. Plugging required next outage."],
        v=(4, 2),
        planned="{tag} EDDY CURRENT TUBE INSP & PLUG PER PROC",
        emergent="{tag} ADDL TUBE PLUGGING — EMERGENT — EDDY CURRENT FOUND NEW TUBE WEAR ABOVE LIMITS. REF {cr}",
        base_hours=24.0, emergent_hours=(14.0, 22.0)),
    "heater_element": dict(
        obs=["{tag} heater current reading low on one element during surveillance. Monitor."],
        deg=["{tag} heater element current below limits on {v} elements. Repl recommended."],
        v=(2, 1),
        planned="{tag} HEATER ELEMENT INSP & TEST",
        emergent="{tag} HEATER ELEMENT REPL — EMERGENT — FOUND FAILED ELEMENT DURING TEST. REF {cr}",
        base_hours=20.0, emergent_hours=(10.0, 16.0)),
    "snubber": dict(
        obs=["{tag} snubber walkdown found minor oil seepage on housing. Monitor.",
             "{tag} snubber visual inspection acceptable. Minor oil seepage noted. Monitor."],
        deg=["{tag} snubber functional test results marginal. Oil leakage on housing. Repair possible.",
             "{tag} snubber functional test failed on {v} snubbers. Scope expansion possible next outage."],
        v=(1, 1),
        planned="{tag} SNUBBER INSP & FUNCTIONAL TEST PER PROC",
        emergent="{tag} ADDL SNUBBER FUNCTIONAL TEST — EMERGENT — SCOPE EXPANSION FOLLOWING TEST FAILURE. REF {cr}",
        base_hours=8.0, emergent_hours=(6.0, 12.0)),
    "motor_operated_valve": dict(
        obs=["{tag} valve stroke time noted marginally above baseline during quarterly surveillance. Monitor.",
             "{tag} valve stroke time within limits but above prior readings. Monitor."],
        deg=["{tag} valve stroke time {v} s, above limits. Motor current elevated. Valve repair recommended.",
             "{tag} valve stroke time {v} s, trending high. Repeat degradation. Valve repair recommended next outage."],
        v=(11.5, 0.6),
        planned="{tag} VLV DIAGNOSTIC TEST & INSP PER PROC",
        emergent="{tag} VLV REPAIR — EMERGENT — STROKE TIME ABOVE LIMITS FOUND DURING TEST. REF {cr}",
        base_hours=20.0, emergent_hours=(16.0, 28.0)),
    "air_operated_valve": dict(
        obs=["{tag} valve seat leakage reading acceptable. Monitor.",
             "{tag} valve leakage test results acceptable. Monitor."],
        deg=["{tag} valve seat leakage elevated during test. Repair possible."],
        v=(1, 0),
        planned="{tag} VLV LEAKAGE TEST PER PROC",
        emergent="{tag} VLV SEAT REPAIR — EMERGENT — LEAKAGE ABOVE LIMITS. REF {cr}",
        base_hours=8.0, emergent_hours=(8.0, 14.0)),
    "centrifugal_pump": dict(
        obs=["{tag} noted vibration above baseline during quarterly surveillance. Maint notified. Monitor.",
             "{tag} vibration reading within limits, above prior readings. Monitor."],
        deg=["{tag} bearing vibration high ({v} in/s vs 0.30 in/s baseline) and trending. Bearing wear possible. Recommend bearing repl next outage.",
             "{tag} bearing vibration {v} in/s, above limits. Bearing wear confirmed. Recommend bearing repl next outage.",
             "{tag} bearing vibration {v} in/s during surveillance, rising since prior outage. Repeat degradation."],
        v=(0.42, 0.05),
        planned="{tag} PUMP BEARING INSP & LUBE PER PROC",
        emergent="{tag} BEARING & IMPELLER REPL — EMERGENT — INSP FOUND BEARING WEAR BEYOND LIMITS. REF {cr}",
        base_hours=16.0, emergent_hours=(14.0, 24.0)),
    "diesel_engine": dict(
        obs=["{tag} engine vibration reading noted above baseline during monthly surveillance. Monitor.",
             "{tag} monthly surveillance results acceptable. Minor oil seepage noted. Monitor."],
        deg=["{tag} engine bearing temp high ({v} F) during monthly surveillance. Bearing wear possible. Repair recommended.",
             "{tag} engine bearing temp {v} F, above prior readings. Repeat degradation. Bearing insp recommended next outage."],
        v=(195, 4),
        planned="{tag} ENGINE INSP & BEARING INSP PER PROC",
        emergent="{tag} ENGINE BEARING REPL — EMERGENT — INSP FOUND BEARING WEAR BEYOND LIMITS. REF {cr}",
        base_hours=20.0, emergent_hours=(18.0, 30.0)),
    "medium_voltage_breaker": dict(
        obs=["{tag} breaker test results acceptable. Minor wear noted. Monitor."],
        deg=["{tag} breaker trip time above limits during test. Repair recommended."],
        v=(1, 0),
        planned="{tag} BREAKER INSP & TEST PER PROC",
        emergent="{tag} BREAKER REPL — EMERGENT — FOUND FAILED BREAKER DURING TEST. NO PRIOR CR.",
        base_hours=16.0, emergent_hours=(10.0, 18.0)),
    "motor_control_center": dict(
        obs=["{tag} test results acceptable. Monitor."],
        deg=["{tag} breaker test results marginal. Repair possible."],
        v=(1, 0),
        planned="{tag} BREAKER INSP & TEST PER PROC",
        emergent="{tag} BREAKER REPL — EMERGENT. REF {cr}",
        base_hours=12.0, emergent_hours=(6.0, 10.0)),
    "battery": dict(
        obs=["{tag} battery capacity test results acceptable. Monitor.",
             "{tag} monthly surveillance results acceptable. Monitor."],
        deg=["{tag} battery capacity below limits. Repl possible."],
        v=(1, 0),
        planned="{tag} BATTERY CAPACITY TEST PER PROC",
        emergent="{tag} BATTERY REPL — EMERGENT. REF {cr}",
        base_hours=20.0, emergent_hours=(12.0, 20.0)),
    "journal_bearing": dict(
        obs=["{tag} bearing oil temp noted above baseline. Monitor.",
             "{tag} bearing vibration reading acceptable. Monitor."],
        deg=["{tag} bearing vibration high and bearing temp elevated. Bearing wear possible.",
             "{tag} bearing temp elevated, above prior readings. Bearing wear possible."],
        v=(1, 0),
        planned="{tag} BEARING INSP & REPL PER PROC",
        emergent="{tag} BEARING REPL — EMERGENT — BEARING WEAR BEYOND LIMITS. REF {cr}",
        base_hours=12.0, emergent_hours=(10.0, 16.0)),
}

_OVERRUN_BANDS = {"normal": (0.90, 1.10), "high": (1.20, 1.40)}


# ---------------------------------------------------------------------------
# Unconstrained CPM on the RF-22 schedule (pure Python; no LOGOS import)
# ---------------------------------------------------------------------------

def _successor_links(task: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Return (task_id, lag_hours); successors are strings or {task_id, lag_hours}."""
    links = []
    for s in task.get("successors", []) or []:
        if isinstance(s, str):
            links.append((s, 0.0))
        else:
            links.append((s["task_id"], float(s.get("lag_hours", 0.0) or 0.0)))
    return links


def cpm(tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Forward/backward pass with finish-to-start lags.

    This is the unconstrained critical-path calculation (no resources), the
    same baseline LOGOS ``Pert`` computes before resource leveling.

    Args:
        tasks: Plan tasks with ``task_id``, ``duration`` (hours) and
            ``successors`` (ids or ``{task_id, lag_hours}`` mappings).

    Returns:
        ``{"duration": float, "tasks": {task_id: {es, ef, ls, lf, tf}}}``,
        times in hours from the plan start.

    Raises:
        ValueError: If the successor links contain a cycle.
    """
    by_id = {t["task_id"]: t for t in tasks}
    preds: Dict[str, List[Tuple[str, float]]] = {tid: [] for tid in by_id}
    for t in tasks:
        for succ, lag in _successor_links(t):
            preds[succ].append((t["task_id"], lag))
    order: List[str] = []
    indeg = {tid: len(p) for tid, p in preds.items()}
    ready = [tid for tid, n in indeg.items() if n == 0]
    while ready:
        tid = ready.pop(0)
        order.append(tid)
        for succ, _ in _successor_links(by_id[tid]):
            indeg[succ] -= 1
            if indeg[succ] == 0:
                ready.append(succ)
    if len(order) != len(by_id):
        raise ValueError("RF-22 schedule has a cycle")
    es: Dict[str, float] = {}
    ef: Dict[str, float] = {}
    for tid in order:
        es[tid] = max((ef[p] + lag for p, lag in preds[tid]), default=0.0)
        ef[tid] = es[tid] + float(by_id[tid]["duration"])
    duration = max(ef.values())
    lf: Dict[str, float] = {}
    ls: Dict[str, float] = {}
    for tid in reversed(order):
        links = _successor_links(by_id[tid])
        lf[tid] = min((ls[s] - lag for s, lag in links), default=duration)
        ls[tid] = lf[tid] - float(by_id[tid]["duration"])
    return {
        "duration": duration,
        "tasks": {
            tid: dict(es=es[tid], ef=ef[tid], ls=ls[tid], lf=lf[tid],
                      tf=round(ls[tid] - es[tid], 6))
            for tid in order
        },
    }


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def _round_half(x: float) -> float:
    """Round to the nearest half hour."""
    return round(x * 2.0) / 2.0


def _fmt_ts(d: dt.datetime) -> str:
    """Timestamp in the dataset's ``YYYY-MM-DD HH:MM`` form."""
    return d.strftime("%Y-%m-%d %H:%M")


def insert_job_after(tasks: List[Dict[str, Any]], anchor: str, duration: float,
                     job_id: str = "EMG") -> Tuple[List[Dict[str, Any]], List[Any]]:
    """Insert a job in series after *anchor*, ahead of the anchor's successors.

    Args:
        tasks: Plan tasks (not modified).
        anchor: Task the job follows.
        duration: Job duration in hours.
        job_id: Task id for the job.

    Returns:
        ``(tasks_with_job, downstream)``: a copy of *tasks* with the job
        added, and the anchor's original successors, which now follow the job.

    Raises:
        ValueError: If *anchor* is not a task id.
    """
    by_id = {t["task_id"]: t for t in tasks}
    if anchor not in by_id:
        raise ValueError(f"insertion task {anchor!r} is not in the schedule")
    downstream = list(by_id[anchor]["successors"])
    inserted = copy.deepcopy(tasks)
    for t in inserted:
        if t["task_id"] == anchor:
            t["successors"] = [job_id]
    inserted.append({"task_id": job_id, "duration": duration, "successors": downstream})
    return inserted, downstream


def _insert_after(tasks: List[Dict[str, Any]], anchor: str, duration: float) -> Dict[str, Any]:
    """Unconstrained CPM with a job of *duration* inserted after *anchor*.

    Returns the job's earliest start (hours from outage start), its total
    float and the change in project duration.
    """
    base = cpm(tasks)
    inserted, _ = insert_job_after(tasks, anchor, duration)
    new = cpm(inserted)
    return {
        "start_hours": new["tasks"]["EMG"]["es"],
        "float_hours": new["tasks"]["EMG"]["tf"],
        "drag_hours": new["duration"] - base["duration"],
    }


def _renumber(records: List[Dict[str, Any]], id_key: str, prefix: str,
              rng: random.Random) -> Dict[str, str]:
    """Assign CR-/WO-YYYY-NNNNN numbers in date order (one sequence per year)."""
    mapping: Dict[str, str] = {}
    counters: Dict[int, int] = {}
    for rec in sorted(records, key=lambda r: (r["created_date"], r[id_key])):
        year = int(rec["created_date"][:4])
        if year not in counters:
            counters[year] = rng.randint(1000, 3000) if prefix == "CR" else rng.randint(20000, 30000)
        counters[year] += rng.randint(3, 60)
        mapping[rec[id_key]] = f"{prefix}-{year}-{counters[year]:05d}"
    return mapping


def generate(seed: int = SEED) -> Dict[str, Any]:
    """Build the whole dataset from *seed*.

    Walks every component profile in ``PROFILES`` through the six outages,
    writing its CRs, work orders, outage activities and schedule records,
    then the RF-22 events and ground truth; finally numbers the records in
    date order.

    Args:
        seed: Random seed; the committed dataset uses ``SEED``.

    Returns:
        The dataset dict, before ``_finalize`` adds the record counts.
    """
    rng = random.Random(seed)
    schedule_doc = json.loads(SCHEDULE_FILE.read_text(encoding="utf-8"))
    rf22_tasks = {t["task_id"]: t for t in schedule_doc["tasks"]}
    rf22_cpm = cpm(schedule_doc["tasks"])
    rf22_t0 = dt.datetime.combine(OUTAGE_START["RF-22"], dt.time(0))

    components_out: List[Dict[str, Any]] = []
    crs: List[Dict[str, Any]] = []
    wos: List[Dict[str, Any]] = []
    activities: List[Dict[str, Any]] = []
    schedule: List[Dict[str, Any]] = []
    ground_truth: List[Dict[str, Any]] = []
    seq = {o: 100 for o in ALL_OUTAGES}
    tmp = {"CR": 0, "WO": 0}

    def tmp_id(prefix: str) -> str:
        # Placeholder IDs; renumbered in date order at the end.
        tmp[prefix] += 1
        return f"{prefix}-TMP-{tmp[prefix]:05d}"

    def next_activity_id(outage: str, discipline: str) -> str:
        seq[outage] += rng.randint(1, 9)
        return f"{outage.replace('-', '')}-{discipline}-{seq[outage]:04d}"

    for comp in COMPONENTS:
        cid = comp["component_id"]
        prof = PROFILES[cid]
        text = _FAMILY_TEXT[comp["family"]]
        components_out.append({
            "component_id": cid,
            "description": comp["description"],
            "system": comp["system"],
            "system_code": comp["system_code"],
            "system_group": comp["system_group"],
            "plant_tag": cid,
            "component_type": comp["component_type"],
            "regulatory_constraint_flag": comp["regulatory_constraint_flag"],
            "notes": comp["notes"],
            "component_family": comp["family"],
            "task_family": comp["task_family"],
            "rf22_logos_tasks": list(comp["rf22_tasks"]),
        })

        if isinstance(prof["ovr"], list):
            ratios = list(prof["ovr"])
        else:
            lo, hi = _OVERRUN_BANDS[prof["ovr"]]
            ratios = [rng.uniform(lo, hi) for _ in TRAINING_OUTAGES]
            if prof["ovr"] == "high":
                ratios.sort()  # worsening

        primary = comp["rf22_tasks"][0] if comp["rf22_tasks"] else None
        v0, dv = text["v"]
        n_deg_seen = 0

        for k, outage in enumerate(ALL_OUTAGES):
            start = OUTAGE_START[outage]
            prev_end = (OUTAGE_START[ALL_OUTAGES[k - 1]] if k else start - dt.timedelta(days=548)) \
                + dt.timedelta(days=OUTAGE_LENGTH_DAYS)
            # CRs are raised during the operating cycle, at least ~4 months
            # before the outage, so the outage work orders can cite them.
            window_days = (start - prev_end).days - 120
            cycle = f"{outage} prep"
            is_holdout = outage == HOLDOUT_OUTAGE

            # --- Condition reports in the prep window --------------------
            # Readings restart near baseline after each outage's repair and
            # drift up slowly from cycle to cycle (repeat degradation).
            reading = v0 + 0.5 * dv * k
            cycle_crs: List[Dict[str, Any]] = []
            for category, n in (("observation", prof["obs"][k]), ("degradation", prof["deg"][k])):
                variants = text["obs" if category == "observation" else "deg"]
                # Dates first, in order, so readings rise with time.
                dates = sorted(prev_end + dt.timedelta(days=rng.randint(10, window_days))
                               for _ in range(n))
                for j, created in enumerate(dates):
                    if category == "degradation":
                        value = reading
                        reading = reading + dv
                        variant = variants[min(n_deg_seen, len(variants) - 1)]
                        n_deg_seen += 1
                    else:
                        value = None
                        variant = variants[(k + j) % len(variants)]
                    v_text = f"{round(value, 2):g}" if value is not None else ""
                    cycle_crs.append({
                        "cr_id": tmp_id("CR"),
                        "component_id": cid,
                        "created_date": created.isoformat(),
                        "outage_cycle": cycle,
                        "description_raw": variant.format(tag=cid, v=v_text),
                        "cr_category": category,
                        "linked_wo_id": None,
                    })
            cycle_crs.sort(key=lambda c: c["created_date"])
            deg_crs = [c for c in cycle_crs if c["cr_category"] == "degradation"]

            # --- Planned work order + activity ---------------------------
            has_planned = (not is_holdout) or bool(primary)
            planned_act: Optional[Dict[str, Any]] = None
            if has_planned:
                if is_holdout:
                    task = rf22_tasks[primary]
                    tc = rf22_cpm["tasks"][primary]
                    planned_hrs = float(task["duration"])
                    p_start = rf22_t0 + dt.timedelta(hours=tc["es"])
                    float_avail = tc["tf"]
                    on_cp = tc["tf"] <= 1e-6
                    planned_text = f"{cid} {task['description'].upper()}"
                    actual_hrs = None
                else:
                    planned_hrs = _round_half(text["base_hours"] * rng.uniform(0.85, 1.15))
                    p_start = dt.datetime.combine(start, dt.time(8)) + dt.timedelta(hours=rng.randint(24, 200))
                    float_avail = float(rng.choice([0, 8, 12, 18, 24, 36, 48]))
                    on_cp = float_avail == 0.0
                    planned_text = text["planned"].format(tag=cid)
                    actual_hrs = _round_half(planned_hrs * ratios[k])
                wo_created = start - dt.timedelta(days=rng.randint(45, 90))
                wo_id = tmp_id("WO")
                ref = f" REF {deg_crs[0]['cr_id']}." if deg_crs else ""
                wos.append({
                    "wo_id": wo_id,
                    "component_id": cid,
                    "created_date": wo_created.isoformat(),
                    "outage_cycle": outage,
                    "description_raw": planned_text + "." + ref,
                    "wo_type": "corrective" if deg_crs else "preventive",
                    "planned_duration_hrs": planned_hrs,
                    "actual_duration_hrs": actual_hrs,
                    "completed_flag": not is_holdout,
                    "emergent_flag": False,
                })
                if deg_crs:
                    deg_crs[0]["linked_wo_id"] = wo_id
                planned_act = {
                    "activity_id": next_activity_id(outage, comp["discipline"]),
                    "outage_id": outage,
                    "component_id": cid,
                    "linked_wo_id": wo_id,
                    "description_raw": planned_text,
                    "discipline": comp["discipline"],
                    "planned_start": _fmt_ts(p_start),
                    "planned_end": _fmt_ts(p_start + dt.timedelta(hours=planned_hrs)),
                    "actual_start": None if is_holdout else _fmt_ts(p_start + dt.timedelta(minutes=30)),
                    "actual_end": None if is_holdout else _fmt_ts(
                        p_start + dt.timedelta(minutes=30) + dt.timedelta(hours=actual_hrs)),
                    "planned_duration_hrs": planned_hrs,
                    "actual_duration_hrs": actual_hrs,
                    "emergent_flag": False,
                    "emergence_category": None,
                    "on_critical_path": on_cp,
                    "float_available_hrs": float_avail,
                    "logos_task_id": primary if is_holdout else None,
                }
                activities.append(planned_act)

            # --- Emergent work -------------------------------------------
            emg = prof["emg"][k]
            emergent_act: Optional[Dict[str, Any]] = None
            if emg:
                lo, hi = text["emergent_hours"]
                dur = _round_half(rng.uniform(lo, hi))
                cr_ref = deg_crs[-1]["cr_id"] if deg_crs else "NONE"
                category = "SCOPE_EXPANSION" if comp["family"] == "snubber" else "DISCOVERY"
                e_text = text["emergent"]
                if is_holdout:
                    if cid in RF22_EMERGENT_ANCHORS:
                        anchor, custom = RF22_EMERGENT_ANCHORS[cid]
                    else:
                        anchor, custom = comp["rf22_tasks"][-1], None
                    e_text = custom or e_text
                    ins = _insert_after(schedule_doc["tasks"], anchor, dur)
                    e_start = rf22_t0 + dt.timedelta(hours=ins["start_hours"])
                    on_cp = ins["float_hours"] <= 1e-6
                    float_avail = round(ins["float_hours"] + dur, 2) if not on_cp else 0.0
                else:
                    anchor = None
                    e_start = dt.datetime.combine(start, dt.time(6)) + dt.timedelta(hours=rng.randint(48, 240))
                    on_cp = emg == "cp"
                    float_avail = 0.0 if on_cp else float(rng.choice([24, 28, 36, 48]))
                emergent_act = {
                    "activity_id": next_activity_id(outage, comp["discipline"]),
                    "outage_id": outage,
                    "component_id": cid,
                    "linked_wo_id": None,
                    "description_raw": e_text.format(tag=cid, cr=cr_ref),
                    "discipline": comp["discipline"],
                    "planned_start": None,
                    "planned_end": None,
                    "actual_start": _fmt_ts(e_start),
                    "actual_end": _fmt_ts(e_start + dt.timedelta(hours=dur)),
                    "planned_duration_hrs": None,
                    "actual_duration_hrs": dur,
                    "emergent_flag": True,
                    "emergence_category": category,
                    "on_critical_path": on_cp,
                    "float_available_hrs": float_avail,
                }
                if is_holdout:
                    emergent_act["logos_anchor_task"] = anchor
                    ground_truth.append(emergent_act)
                else:
                    wo_id = tmp_id("WO")
                    emergent_act["linked_wo_id"] = wo_id
                    wos.append({
                        "wo_id": wo_id,
                        "component_id": cid,
                        "created_date": e_start.date().isoformat(),
                        "outage_cycle": outage,
                        "description_raw": emergent_act["description_raw"],
                        "wo_type": "corrective",
                        "planned_duration_hrs": None,
                        "actual_duration_hrs": dur,
                        "completed_flag": True,
                        "emergent_flag": True,
                    })
                    activities.append(emergent_act)

            crs.extend(cycle_crs)

            # --- Schedule records ----------------------------------------
            if not is_holdout:
                if planned_act:
                    schedule.append({
                        "activity_id": planned_act["activity_id"],
                        "outage_id": outage,
                        "on_critical_path": planned_act["on_critical_path"],
                        "float_available_hrs": planned_act["float_available_hrs"],
                        "float_consumed_hrs": 0.0,
                        "predecessor_activity_id": None,
                        "successor_activity_id": emergent_act["activity_id"] if emergent_act else None,
                    })
                if emergent_act:
                    dur = emergent_act["actual_duration_hrs"]
                    consumed = dur if emergent_act["on_critical_path"] else _round_half(
                        min(dur, emergent_act["float_available_hrs"]) * rng.uniform(0.3, 0.7))
                    schedule.append({
                        "activity_id": emergent_act["activity_id"],
                        "outage_id": outage,
                        "on_critical_path": emergent_act["on_critical_path"],
                        "float_available_hrs": emergent_act["float_available_hrs"],
                        "float_consumed_hrs": consumed,
                        "predecessor_activity_id": planned_act["activity_id"] if planned_act else None,
                        "successor_activity_id": None,
                    })
            elif planned_act:
                schedule.append({
                    "activity_id": planned_act["activity_id"],
                    "outage_id": outage,
                    "on_critical_path": planned_act["on_critical_path"],
                    "float_available_hrs": planned_act["float_available_hrs"],
                    "float_consumed_hrs": None,
                    "predecessor_activity_id": None,
                    "successor_activity_id": None,
                })

    # The uncatalogued RF-22 emergent item (zero analogs).
    u = UNCATALOGUED_RF22
    ins = _insert_after(schedule_doc["tasks"], u["anchor"], u["duration"])
    e_start = rf22_t0 + dt.timedelta(hours=ins["start_hours"])
    ground_truth.append({
        "activity_id": next_activity_id("RF-22", u["discipline"]),
        "outage_id": "RF-22",
        "component_id": u["component_id"],
        "linked_wo_id": None,
        "description_raw": u["text"],
        "discipline": u["discipline"],
        "planned_start": None,
        "planned_end": None,
        "actual_start": _fmt_ts(e_start),
        "actual_end": _fmt_ts(e_start + dt.timedelta(hours=u["duration"])),
        "planned_duration_hrs": None,
        "actual_duration_hrs": u["duration"],
        "emergent_flag": True,
        "emergence_category": "DISCOVERY",
        "on_critical_path": ins["float_hours"] <= 1e-6,
        "float_available_hrs": round(ins["float_hours"] + u["duration"], 2),
        "logos_anchor_task": u["anchor"],
        "uncatalogued_component": True,
    })

    # Renumber CRs and WOs in date order, then rewrite every reference.
    id_map = _renumber(crs, "cr_id", "CR", rng)
    id_map.update(_renumber(wos, "wo_id", "WO", rng))

    def _sub(text: str) -> str:
        return re.sub(r"(?:CR|WO)-TMP-\d{5}", lambda m: id_map[m.group(0)], text)

    for cr in crs:
        cr["cr_id"] = id_map[cr["cr_id"]]
        cr["linked_wo_id"] = id_map.get(cr["linked_wo_id"]) if cr["linked_wo_id"] else None
    for wo in wos:
        wo["wo_id"] = id_map[wo["wo_id"]]
        wo["description_raw"] = _sub(wo["description_raw"])
    for act in activities + ground_truth:
        if act.get("linked_wo_id"):
            act["linked_wo_id"] = id_map[act["linked_wo_id"]]
        act["description_raw"] = _sub(act["description_raw"])
    crs.sort(key=lambda r: (r["created_date"], r["cr_id"]))
    wos.sort(key=lambda r: (r["created_date"], r["wo_id"]))

    return {
        "metadata": {
            "plant": PLANT,
            "plant_id": PLANT_ID,
            "description": (
                "Synthetic outage history for a fictional PWR unit. No plant records were "
                "used. RF-22 is the LOGOS 68-activity outage example; see README.md."
            ),
            "generator": "examples/outage/millbrook_u2/generate_dataset.py",
            "seed": seed,
            "synthetic": True,
            "training_outages": TRAINING_OUTAGES,
            "holdout_outage": HOLDOUT_OUTAGE,
            "cycle_order": CYCLE_ORDER,
            "outage_start_dates": {o: d.isoformat() for o, d in OUTAGE_START.items()},
            "sme_override_ids": SME_OVERRIDE_IDS,
            "rf22_schedule": SCHEDULE_FILE.name,
            "rf22_unconstrained_cpm_hours": rf22_cpm["duration"],
            "component_profiles": {cid: p["case"] for cid, p in PROFILES.items()},
            "counts": {},
        },
        "components": components_out,
        "condition_reports": crs,
        "work_orders": wos,
        "activities": activities,
        "schedule": schedule,
        "rf22_ground_truth": ground_truth,
    }


def content_digest(path: Path) -> str:
    """SHA-256 of a JSON file's content, independent of line endings and layout.

    Git may check text files out with CRLF line endings (Windows), so a hash
    of the raw bytes is not stable across platforms; this hashes the parsed
    JSON in canonical form instead.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _finalize(data: Dict[str, Any]) -> str:
    """Add the record counts to the metadata and serialize as committed."""
    data["metadata"]["counts"] = {
        k: len(data[k]) for k in
        ("components", "condition_reports", "work_orders", "activities", "schedule", "rf22_ground_truth")
    }
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    """Command line: rewrite the dataset, or with ``--check`` compare it.

    Returns:
        0 on success, 1 when ``--check`` finds the committed file out of date.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="fail if the committed dataset differs from a fresh generation")
    args = parser.parse_args(argv)
    text = _finalize(generate())
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT.name} is out of date; run generate_dataset.py", file=sys.stderr)
            return 1
        print(f"{OUTPUT.name} is up to date")
        return 0
    # UTF-8 and LF on every platform, so the file is identical on Windows.
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    counts = json.loads(text)["metadata"]["counts"]
    print(f"wrote {OUTPUT.name}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
