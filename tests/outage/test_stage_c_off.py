"""
Stage C (temporal event chain) is off by default.

Causal attribution from CR/WO timing is not reliable enough on plant data, so
the orchestrator no longer runs Stage C unless asked to
(``OutageOrchestratorConfig.run_temporal_chain``).  Downstream stages receive
an empty chain with ``causal_posture = "not_assessed"``.

These tests pin that:
    * the default is off, and the injected scorer is not called;
    * switching it on calls the scorer;
    * the stand-in chain is schema-valid;
    * ``not_assessed`` is neutral in Stage F — options rank exactly as if the
      causal-urgency term had zero weight;
    * the recommendation's confidence tier never depends on Stage C;
    * on the Millbrook Unit 2 scenarios, decisions are the same with it on or off.
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import jsonschema
import pytest

import demo_scenarios
import millbrook_u2_case as u2
from dackar.outage.orchestrators.outage_activity_orchestrator import OutageActivityOrchestrator
from dackar.outage.orchestrators.protocols import (
    FileArtifactStore,
    NoOpSchemaValidator,
    OutageOrchestratorConfig,
)
from dackar.outage.stages.stage_c_temporal_chain import NOT_ASSESSED, not_assessed_chain
from dackar.outage.stages.stage_f_options import (
    _POSTURE_TO_URGENCY,
    InsertionOptionConfig,
    InsertionOptionGenerator,
)
from dackar.outage.stages.stage_g_recommendation import RecommendationSynthesizer

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[2] / "src" / "dackar" / "outage" / "schemas"
     / "temporal_event_chain.json").read_text(encoding="utf-8"))

RUN_CTX = {"run_id": "TEST-STAGE-C", "started_at": "2025-04-06T10:00:00Z"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _RecordingScorer:
    """Stage C stand-in that records calls and returns a 'supported' chain."""

    def __init__(self):
        self.calls = 0

    def score(self, emergent_activity, component_event_timeline, run_context):
        self.calls += 1
        chain = not_assessed_chain(emergent_activity, component_event_timeline, run_context)
        chain["summary"]["causal_posture"] = "supported"
        chain["provenance"]["generated_by"] = "_RecordingScorer"
        return chain


class _NoOpStage:
    def process(self, *a, **kw): return {}
    def build(self, *a, **kw): return {}
    def retrieve(self, *a, **kw): return {}
    def assess(self, *a, **kw): return {}
    def generate(self, *a, **kw): return {}
    def synthesize(self, *a, **kw): return {}


def _orchestrator(scorer, **config):
    stub = _NoOpStage()
    return OutageActivityOrchestrator(
        validator=NoOpSchemaValidator(),
        artifact_store=FileArtifactStore(tempfile.mkdtemp()),
        intake_processor=stub,
        kg_timeline_builder=stub,
        temporal_chain_scorer=scorer,
        analog_retriever=stub,
        schedule_impact_assessor=stub,
        option_generator=stub,
        recommendation_synthesizer=stub,
        config=OutageOrchestratorConfig(persist_intermediate_artifacts=False, **config),
    )


def _stage_c(orch):
    return orch._stage_c_temporal_chain(
        run_id=RUN_CTX["run_id"],
        emergent_activity={"activity_id": "ACT-C", "detection_timestamp": "2025-04-06T10:00:00Z"},
        component_event_timeline={"component_id": "2RCS-P-001A"},
        run_context=RUN_CTX,
        precomputed=None,
    )


def _run(scenario):
    result = dict(demo_scenarios.run_pipeline(scenario))
    result["_activity"] = scenario["activity"]
    return result


@pytest.fixture(scope="module")
def unit1_rcp():
    """Unit 1 RCP seal scenario, run with Stage C on (posture 'partial')."""
    return _run(demo_scenarios.SCENARIO_RCP_SEAL)


@pytest.fixture(scope="module", params=["SCENARIO_RCP_SEAL", "SCENARIO_SNUBBER_EXT"])
def unit1_scenario(request):
    """Two Unit 1 scenarios with different decisions, run with Stage C on."""
    return _run(getattr(demo_scenarios, request.param))


def _with_posture(chain, posture):
    out = copy.deepcopy(chain)
    out["summary"]["causal_posture"] = posture
    return out


def _options(r, chain, generator=None):
    return (generator or InsertionOptionGenerator()).generate(
        _activity(r), r["intake"], chain, r["schedule"], r["analogs"], {"run_id": r["run_id"]})


def _activity(r):
    return r["_activity"]


def _ranking(options):
    return [o["option_type"] for o in sorted(options["options"], key=lambda o: o["risk_score"])]


# ---------------------------------------------------------------------------
# Orchestrator switch
# ---------------------------------------------------------------------------

class TestOrchestratorSwitch:
    def test_off_by_default(self):
        assert OutageOrchestratorConfig().run_temporal_chain is False

    def test_default_does_not_call_the_scorer(self):
        scorer = _RecordingScorer()
        chain = _stage_c(_orchestrator(scorer))
        assert scorer.calls == 0
        assert chain["summary"]["causal_posture"] == NOT_ASSESSED
        assert chain["chain_links"] == []
        assert chain["provenance"]["stage_c_enabled"] is False

    def test_switching_on_calls_the_scorer(self):
        scorer = _RecordingScorer()
        chain = _stage_c(_orchestrator(scorer, run_temporal_chain=True))
        assert scorer.calls == 1
        assert chain["summary"]["causal_posture"] == "supported"

    def test_a_precomputed_chain_is_always_used(self):
        scorer = _RecordingScorer()
        orch = _orchestrator(scorer)
        given = _with_posture(not_assessed_chain(
            {"activity_id": "ACT-C"}, {"component_id": "X"}, RUN_CTX), "weak")
        out = orch._stage_c_temporal_chain(
            run_id="TEST", emergent_activity={"activity_id": "ACT-C"},
            component_event_timeline={}, run_context=RUN_CTX, precomputed=given)
        assert out is given and scorer.calls == 0

    @pytest.mark.parametrize("enabled", [False, True])
    def test_run_manifest_records_the_setting(self, enabled):
        orch = _orchestrator(_RecordingScorer(), run_temporal_chain=enabled)
        ctx = orch._build_run_context("TEST", {"activity_id": "ACT-C"})
        assert ctx["config"]["run_temporal_chain"] is enabled


# ---------------------------------------------------------------------------
# The stand-in chain
# ---------------------------------------------------------------------------

class TestNotAssessedChain:
    @pytest.mark.parametrize("activity", [
        {"activity_id": "A1", "detection_timestamp": "2025-04-06T10:00:00Z"},
        {"activity_id": "A2", "actual_start": "2025-04-06T10:00:00Z",
         "actual_finish": "2025-04-06T18:00:00Z"},
        {"activity_id": "A3", "detection_timestamp": "2025-04-06T10:00:00Z",
         "planned_duration_hours": 6},
    ])
    def test_is_schema_valid(self, activity):
        chain = not_assessed_chain(activity, {"component_id": "2AFW-V-033A"}, RUN_CTX)
        jsonschema.validate(chain, SCHEMA)
        assert chain["summary"]["chain_length"] == 0
        assert chain["summary"]["has_temporal_contradiction"] is False

    def test_tolerates_a_timeline_without_a_component(self):
        chain = not_assessed_chain({"activity_id": "A"}, {}, RUN_CTX)
        assert chain["component_id"] == ""
        jsonschema.validate(chain, SCHEMA)


# ---------------------------------------------------------------------------
# Stage F: not_assessed is neutral
# ---------------------------------------------------------------------------

class TestStageFNeutral:
    def test_urgency_is_one_half(self):
        assert _POSTURE_TO_URGENCY[NOT_ASSESSED] == 0.5

    def test_ranks_as_if_the_urgency_term_had_no_weight(self, unit1_rcp):
        chain = not_assessed_chain(_activity(unit1_rcp), unit1_rcp["timeline"],
                                   {"run_id": unit1_rcp["run_id"]})
        cfg = InsertionOptionConfig()
        cfg.scoring_weights = dict(cfg.scoring_weights, causal_urgency=0.0)
        no_urgency = InsertionOptionGenerator(config=cfg)
        assert _ranking(_options(unit1_rcp, chain)) == _ranking(
            _options(unit1_rcp, chain, no_urgency))

    def test_shifts_every_score_by_the_same_amount(self, unit1_rcp):
        chain = not_assessed_chain(_activity(unit1_rcp), unit1_rcp["timeline"],
                                   {"run_id": unit1_rcp["run_id"]})
        cfg = InsertionOptionConfig()
        weight = cfg.scoring_weights["causal_urgency"]
        cfg.scoring_weights = dict(cfg.scoring_weights, causal_urgency=0.0)
        a = {o["option_type"]: o["risk_score"] for o in _options(unit1_rcp, chain)["options"]}
        b = {o["option_type"]: o["risk_score"]
             for o in _options(unit1_rcp, chain, InsertionOptionGenerator(config=cfg))["options"]}
        shifts = {round(a[k] - b[k], 3) for k in a}
        assert shifts == {round(0.5 * weight, 3)}


# ---------------------------------------------------------------------------
# Stage G: the confidence tier never depends on Stage C
# ---------------------------------------------------------------------------

class TestConfidenceTierIndependent:
    @pytest.mark.parametrize("posture", [
        "supported", "partial", "weak", "contradicted", "contradicted_with_support",
        "insufficient_data", NOT_ASSESSED])
    def test_same_tier_for_every_posture(self, unit1_scenario, posture):
        r = unit1_scenario
        chain = _with_posture(r["temporal"], posture)
        options = _options(r, chain)
        rec = RecommendationSynthesizer().synthesize(
            _activity(r), r["intake"], r["timeline"], chain,
            r["analogs"], r["schedule"], options, {"run_id": r["run_id"]})
        expected = r["recommendation"]["executive_summary"]["confidence_tier"]
        assert rec["executive_summary"]["confidence_tier"] == expected

    def test_the_posture_does_reach_the_options(self, unit1_scenario):
        # Guards the test above: the postures must change what Stage G is
        # given (the option scores), or an unchanged tier would prove nothing.
        scores = set()
        for posture in ("supported", "weak", "insufficient_data", NOT_ASSESSED):
            chain = _with_posture(unit1_scenario["temporal"], posture)
            options = _options(unit1_scenario, chain)["options"]
            scores.add(tuple(sorted((o["option_type"], o["risk_score"]) for o in options)))
        assert len(scores) > 1


# ---------------------------------------------------------------------------
# Millbrook Unit 2: same decisions with Stage C on or off
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(u2.SCENARIO_SPECS))
def test_millbrook_u2_decision_does_not_depend_on_stage_c(name):
    off = u2.run_scenario(name)
    on = u2.run_scenario(name, run_temporal_chain=True)
    assert off["temporal"]["summary"]["causal_posture"] == NOT_ASSESSED
    assert on["temporal"]["summary"]["causal_posture"] != NOT_ASSESSED
    for key in ("decision_status", "confidence_tier"):
        assert (off["recommendation"]["executive_summary"][key]
                == on["recommendation"]["executive_summary"][key])
    assert (off["recommendation"]["primary_recommendation"]["option_type"]
            == on["recommendation"]["primary_recommendation"]["option_type"])
