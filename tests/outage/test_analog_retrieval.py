"""Tests for the analog-retrieval changes: Weibull quantiles, BM25,
the Stage D builder over history records, and the forecast backtest.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dackar.outage.evaluation.analog_backtest import (
    backtest_analogs,
    default_outage_order,
    pinball_loss,
    same_family,
    summarize,
)
from dackar.outage.outage_uncertainty.domain.activity import ActivityCase
from dackar.outage.outage_uncertainty.retrieval.bm25 import (
    BM25LexicalScorer,
    BM25Model,
    tokenize,
)
from dackar.outage.outage_uncertainty.retrieval.retrieval_index import (
    HistoricalActivityIndex,
    LexicalContextPrescorer,
)
from dackar.outage.outage_uncertainty.uncertainty.distribution_fitter import (
    DEFAULT_QUANTILE_METHOD,
    QUANTILE_METHODS,
    DistributionFitter,
    _weighted_percentile,
)
from dackar.outage.stages.stage_d_analogs import (
    HistoricalAnalogConfig,
    HistoricalAnalogRetriever,
    _manual_distribution,
    build_analog_retriever,
    history_case,
)


def _case(aid, text, **kw):
    return ActivityCase(activity_id=aid, outage_id=kw.pop("outage_id", "O1"),
                        plant_id="P", raw_description=text, cleaned_description=text, **kw)


# ===========================================================================
# Weighted plotting positions
# ===========================================================================

class TestWeightedPercentile:

    def test_weibull_is_the_default(self):
        assert DEFAULT_QUANTILE_METHOD == "weibull"
        assert set(QUANTILE_METHODS) == {"weibull", "hazen"}

    @pytest.mark.parametrize("method", ["weibull", "hazen"])
    @pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 17])
    def test_uniform_weights_match_numpy(self, method, n):
        rng = np.random.default_rng(n)
        for _ in range(20):
            v = list(rng.lognormal(2.0, 0.5, n))
            for q in (0.1, 0.5, 0.8, 0.9):
                assert _weighted_percentile(v, [1.0] * n, q, method=method) == pytest.approx(
                    float(np.percentile(v, q * 100, method=method)))

    def test_weibull_is_more_conservative_than_hazen_in_the_tail(self):
        v = list(range(1, 11))
        assert _weighted_percentile(v, [1] * 10, 0.9, method="weibull") == pytest.approx(9.9)
        assert _weighted_percentile(v, [1] * 10, 0.9, method="hazen") == pytest.approx(9.5)

    def test_no_extrapolation_beyond_the_sample(self):
        v = [4.0, 6.0, 9.0]
        assert _weighted_percentile(v, [1, 1, 1], 0.9) == 9.0
        assert _weighted_percentile(v, [1, 1, 1], 0.1) == 4.0

    def test_weights_shift_the_quantile(self):
        v = [2.0, 4.0, 6.0, 8.0, 10.0]
        heavy_low = _weighted_percentile(v, [5, 1, 1, 1, 1], 0.5)
        heavy_high = _weighted_percentile(v, [1, 1, 1, 1, 5], 0.5)
        assert heavy_low < 6.0 < heavy_high

    def test_scaling_weights_changes_nothing(self):
        v = [3.0, 1.0, 7.0, 5.0]
        a = _weighted_percentile(v, [1, 2, 3, 4], 0.8)
        b = _weighted_percentile(v, [10, 20, 30, 40], 0.8)
        assert a == pytest.approx(b)

    def test_monotone_in_q(self):
        v, w = [1.0, 2.5, 4.0, 9.0, 12.0], [0.3, 1.0, 0.2, 2.0, 0.5]
        qs = [i / 20 for i in range(21)]
        vals = [_weighted_percentile(v, w, q) for q in qs]
        assert vals == sorted(vals)

    def test_weight_of_the_largest_analog_reaches_the_tail(self):
        """A lightly weighted largest analog pulls the P80 less."""
        v = [9.0, 10.0, 11.0, 12.0, 60.0]
        p80 = [_weighted_percentile(v, [1, 1, 1, 1, w], 0.8) for w in (1.0, 0.2, 0.05, 0.001)]
        assert p80 == sorted(p80, reverse=True)
        assert p80[0] == pytest.approx(50.4)
        assert p80[1] == pytest.approx(19.970, abs=1e-3)
        assert p80[-1] < 12.1
        # The P90 still interpolates toward the largest point; with weight
        # 0.001 it is about 36 h, against 12 h without the job.
        assert _weighted_percentile(v, [1, 1, 1, 1, 0.2], 0.9) < 60.0

    def test_zero_weight_point_is_dropped(self):
        v = [9.0, 10.0, 11.0, 12.0, 60.0]
        for q in (0.1, 0.5, 0.8, 0.9):
            assert _weighted_percentile(v, [1, 1, 1, 1, 0], q) == pytest.approx(
                _weighted_percentile(v[:4], [1, 1, 1, 1], q))

    def test_negative_weight_is_rejected_even_when_the_total_is_not_positive(self):
        with pytest.raises(ValueError, match="non-negative"):
            _weighted_percentile([1.0, 2.0], [0.0, -1.0], 0.5)

    def test_weibull_positions_increase_and_stay_below_one(self):
        rng = np.random.default_rng(11)
        for _ in range(300):
            n = int(rng.integers(2, 9))
            v = list(np.arange(1.0, n + 1))
            w = list(rng.random(n) + 1e-3)
            qs = [i / 50 for i in range(51)]
            vals = [_weighted_percentile(v, w, q, method="weibull") for q in qs]
            assert vals == sorted(vals)

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            _weighted_percentile([1.0, 2.0], [1, 1], 0.5, method="linear")
        with pytest.raises(ValueError):
            DistributionFitter(quantile_method="linear")

    def test_predictive_coverage_is_near_nominal(self):
        """The reason for Weibull: a P80 from 10 past jobs covers ~80% of new ones."""
        rng = np.random.default_rng(3)
        hits = {"weibull": 0, "hazen": 0}
        trials = 4000
        for _ in range(trials):
            past = list(rng.lognormal(2.3, 0.5, 10))
            new = rng.lognormal(2.3, 0.5)
            for m in hits:
                hits[m] += new <= _weighted_percentile(past, [1.0] * 10, 0.8, method=m)
        assert abs(hits["weibull"] / trials - 0.80) < 0.03
        assert hits["hazen"] < hits["weibull"]

    @pytest.mark.parametrize("n", [2, 3, 4, 9])
    def test_small_sample_coverage(self, n):
        """Nominal P80 coverage from 4 analogs, P90 from 9; below
        that the estimate is the largest analog and covers n / (n + 1)."""
        rng = np.random.default_rng(100 + n)
        trials = 6000
        hits = {0.8: 0, 0.9: 0}
        for _ in range(trials):
            past = list(rng.lognormal(2.3, 0.5, n))
            new = rng.lognormal(2.3, 0.5)
            for q in hits:
                hits[q] += new <= _weighted_percentile(past, [1.0] * n, q)
        for q, h in hits.items():
            assert h / trials == pytest.approx(min(q, n / (n + 1)), abs=0.025)


class TestQuantileMethodWiring:

    def test_fitter_records_its_method(self):
        dist = DistributionFitter(quantile_method="hazen").fit([1.0, 2.0, 3.0, 4.0])
        assert dist.parameters["quantile_method"] == "hazen"

    def test_stage_d_config_sets_the_injected_fitter(self):
        fitter = DistributionFitter(quantile_method="hazen")
        r = HistoricalAnalogRetriever(HistoricalAnalogConfig(), distribution_fitter=fitter)
        assert r.distribution_fitter.quantile_method == "weibull"

    def test_a_shared_fitter_is_not_overwritten(self):
        # Each retriever sets the method on its own copy, so the one built
        # last does not decide it for both.
        shared = DistributionFitter()
        hazen = HistoricalAnalogRetriever(HistoricalAnalogConfig(quantile_method="hazen"),
                                          distribution_fitter=shared)
        weibull = HistoricalAnalogRetriever(HistoricalAnalogConfig(),
                                            distribution_fitter=shared)
        assert hazen.distribution_fitter.quantile_method == "hazen"
        assert weibull.distribution_fitter.quantile_method == "weibull"
        assert shared.quantile_method == "weibull"

    def test_fallback_policy_uses_its_method(self):
        from dackar.outage.outage_uncertainty.uncertainty.fallback_policy import (
            HierarchicalFallbackPolicy,
        )
        history = [_case(f"H{i}", "repack valve", task_family="valve_repack",
                         actual_duration_hours=float(d))
                   for i, d in enumerate([2, 4, 6, 8, 30])]
        query = _case("Q", "repack valve", task_family="valve_repack")
        p80 = {}
        for method in ("weibull", "hazen"):
            est = HierarchicalFallbackPolicy(quantile_method=method).estimate(query, history)
            dist = est.estimated_distribution
            assert dist.parameters["quantile_method"] == method
            p80[method] = dist.p80
        assert p80["weibull"] > p80["hazen"]   # P80: about 25.6 h against 19 h

    def test_fallback_policy_rejects_an_unknown_method(self):
        from dackar.outage.outage_uncertainty.uncertainty.fallback_policy import (
            HierarchicalFallbackPolicy,
        )
        with pytest.raises(ValueError, match="quantile_method"):
            HierarchicalFallbackPolicy(quantile_method="type7")

    @pytest.mark.parametrize("method", ["weibull", "hazen"])
    def test_facade_passes_the_method_to_both_estimates(self, method):
        from dackar.outage.outage_uncertainty.api.config import AppConfig
        from dackar.outage.outage_uncertainty.api.facade import (
            build_duration_uncertainty_service,
        )
        service = build_duration_uncertainty_service(
            AppConfig(quantile_method=method, embedding_enabled=False))
        estimator = service.similarity_workflow.duration_estimator
        assert estimator.fitter.quantile_method == method
        assert estimator.fallback_policy.quantile_method == method

    def test_unknown_config_method_is_rejected_at_build(self):
        with pytest.raises(ValueError, match="quantile_method"):
            HistoricalAnalogRetriever(HistoricalAnalogConfig(quantile_method="type7"))

    def test_manual_distribution_follows_the_method(self):
        d = [float(x) for x in range(1, 11)]
        w = [1.0] * 10
        assert _manual_distribution(d, w, 10)["p90_hours"] == pytest.approx(9.9)
        assert _manual_distribution(d, w, 10, method="hazen")["p90_hours"] == pytest.approx(9.5)

    def test_paper_demo_keeps_hazen(self):
        import demo_scenarios
        assert demo_scenarios.PAPER_QUANTILE_METHOD == "hazen"


# ===========================================================================
# BM25
# ===========================================================================

class TestTokenize:

    def test_drops_stopwords_short_and_digit_tokens(self):
        assert tokenize("The 2RCS-P-001A seal REPL per CR-2016-02170, TS 3.4.13") == [
            "seal", "repl", "per", "cr", "ts"]

    def test_empty(self):
        assert tokenize("") == [] and tokenize(None) == []


class TestBM25Model:

    def _model(self):
        return BM25Model().fit([
            ("a", "pump impeller replacement"),
            ("b", "pump bearing replacement"),
            ("c", "pump seal replacement"),
            ("d", "valve packing replacement"),
            ("e", "breaker test"),
        ])

    def test_identical_text_scores_one(self):
        m = self._model()
        assert m.similarity("pump impeller replacement", "", doc_id="a") == pytest.approx(1.0)

    def test_rare_term_outweighs_common_terms(self):
        """Sharing 'impeller' (rare) beats sharing 'pump replacement' (common)."""
        m = BM25Model().fit([("x", "impeller wear found"), ("y", "pump replacement"),
                             ("z", "pump replacement done"), ("w", "pump replacement test")])
        q = "pump impeller replacement"
        assert m.similarity(q, "", doc_id="x") > m.similarity(q, "", doc_id="y")

    def test_top_candidate_is_not_forced_to_one(self):
        m = self._model()
        best = max(m.similarity("breaker trip", "", doc_id=d) for d in "abcde")
        assert 0.0 < best < 1.0

    def test_novel_query_words_lower_the_score(self):
        m = self._model()
        familiar = m.similarity("pump impeller", "", doc_id="a")
        unfamiliar = m.similarity("pump impeller cavitation", "", doc_id="a")
        assert unfamiliar < familiar

    def test_digit_tokens_do_not_lower_the_score(self):
        m = self._model()
        assert m.similarity("pump impeller 2025-0042 3.4.13", "", doc_id="a") == pytest.approx(
            m.similarity("pump impeller", "", doc_id="a"))

    def test_score_is_bounded(self):
        m = self._model()
        for q in ("pump", "pump pump pump", "replacement", "unknown words only"):
            for d in "abcde":
                assert 0.0 <= m.similarity(q, "", doc_id=d) <= 1.0

    def test_unindexed_document_is_tokenized_on_the_fly(self):
        m = self._model()
        assert m.similarity("valve packing", "valve packing leak") > 0.0

    def test_add_replace_updates_statistics(self):
        m = self._model()
        n, df = m.n_docs, m._df["impeller"]
        m.add("f", "impeller inspection")
        assert m.n_docs == n + 1 and m._df["impeller"] == df + 1
        m.add("f", "breaker inspection")            # replace
        assert m.n_docs == n + 1 and m._df["impeller"] == df
        assert m.idf("impeller") > m.idf("replacement")

    def test_empty_query_or_corpus(self):
        assert BM25Model().similarity("pump", "pump") == pytest.approx(1.0)
        assert self._model().similarity("", "pump") == 0.0

    def test_parameters_validated(self):
        with pytest.raises(ValueError):
            BM25Model(k1=-1)
        with pytest.raises(ValueError):
            BM25Model(b=1.5)


class TestBM25QueryCache:

    def test_cached_query_gives_the_same_scores(self):
        m = BM25Model().fit([("a", "pump impeller replace"), ("b", "valve packing leak"),
                             ("c", "pump seal leak")])
        first = [m.similarity("pump seal leak", "", doc_id=d) for d in "abc"]
        again = [m.similarity("pump seal leak", "", doc_id=d) for d in "abc"]
        assert first == again
        fresh = BM25Model().fit([("a", "pump impeller replace"), ("b", "valve packing leak"),
                                 ("c", "pump seal leak")])
        assert [fresh.similarity("pump seal leak", "", doc_id=d) for d in "abc"] == first

    def test_cache_is_dropped_when_the_corpus_changes(self):
        m = BM25Model().fit([("a", "pump seal leak"), ("b", "valve packing leak")])
        before = m.similarity("seal leak", "", doc_id="a")
        m.add("c", "seal leak seal leak")       # "seal" becomes common: lower idf
        after = m.similarity("seal leak", "", doc_id="a")
        rebuilt = BM25Model().fit([("a", "pump seal leak"), ("b", "valve packing leak"),
                                   ("c", "seal leak seal leak")])
        assert after == pytest.approx(rebuilt.similarity("seal leak", "", doc_id="a"))
        assert after != pytest.approx(before)

    def test_query_is_tokenized_once_per_corpus_version(self, monkeypatch):
        from dackar.outage.outage_uncertainty.retrieval import bm25 as bm25_mod
        m = BM25Model().fit([(str(i), f"pump job {chr(97 + i)}") for i in range(20)])
        calls = []
        real = bm25_mod.tokenize
        monkeypatch.setattr(bm25_mod, "tokenize",
                            lambda text, stop=None: calls.append(text) or real(text, stop))
        for i in range(20):
            m.similarity("pump seal", "", doc_id=str(i))
        assert calls == ["pump seal"]


class TestBM25InTheIndex:

    def test_index_build_fits_the_prescorer_scorer(self):
        scorer = BM25LexicalScorer()
        index = HistoricalActivityIndex(LexicalContextPrescorer(text_scorer=scorer))
        index.build([_case("h1", "pump impeller replacement"), _case("h2", "breaker test")])
        assert scorer.model.n_docs == 2

    def test_upsert_adds_to_the_corpus(self):
        scorer = BM25LexicalScorer()
        index = HistoricalActivityIndex(LexicalContextPrescorer(text_scorer=scorer))
        index.build([_case("h1", "pump impeller replacement")])
        index.upsert(_case("h2", "breaker test"))
        assert scorer.model.n_docs == 2

    def test_prescorer_ranks_by_bm25(self):
        scorer = BM25LexicalScorer()
        index = HistoricalActivityIndex(LexicalContextPrescorer(text_weight=1.0, text_scorer=scorer))
        index.build([_case("h1", "breaker test"), _case("h2", "pump impeller replacement"),
                     _case("h3", "pump seal replacement")])
        assert index.search(_case("q", "impeller replacement"), top_k=1) == ["h2"]

    def test_default_prescorer_still_uses_jaccard(self):
        pre = LexicalContextPrescorer(text_weight=1.0)
        assert pre.score(_case("q", "a b"), _case("c", "a c")) == pytest.approx(1 / 3)


# ===========================================================================
# Builder over history records
# ===========================================================================

_HISTORY = [
    {"activity_id": "H1", "outage_id": "RF-1", "description_raw": "PUMP IMPELLER REPL EMERGENT",
     "actual_duration_hrs": 20.0, "component_family": "pump", "task_family": "overhaul",
     "discipline": "mech", "emergent_flag": True, "component_id": "P-1"},
    {"activity_id": "H2", "outage_id": "RF-1", "description": "PUMP IMPELLER REPL EMERGENT",
     "actual_duration_hours": 24.0, "component_family": "pump", "task_family": "overhaul",
     "discipline": "mech", "is_emergent": True},
    {"activity_id": "H3", "outage_id": "RF-1", "description": "BREAKER TEST",
     "actual_duration_hours": 4.0, "component_family": "breaker", "task_family": "test",
     "discipline": "elec"},
]


class TestBuilder:

    def test_history_case_accepts_both_spellings(self):
        a, b = history_case(_HISTORY[0]), history_case(_HISTORY[1])
        assert a.actual_duration_hours == 20.0 and a.is_emergent
        assert a.raw_description == "PUMP IMPELLER REPL EMERGENT"
        assert a.metadata["component_id"] == "P-1"
        assert b.actual_duration_hours == 24.0 and b.is_emergent
        case = history_case(_HISTORY[2])
        assert history_case(case) is case

    @pytest.mark.parametrize("lexical", ["jaccard", "bm25"])
    def test_retrieves_the_matching_jobs(self, lexical):
        r = build_analog_retriever(_HISTORY, lexical=lexical)
        out = r.retrieve(
            {"activity_id": "Q", "raw_description": "PUMP IMPELLER REPL EMERGENT"},
            {"expanded_description": "PUMP IMPELLER REPL EMERGENT",
             "component_family": "pump", "task_family": "overhaul", "discipline": "mech"},
            {"run_id": "R"})
        ids = {a["source_activity_id"] for a in out["analogs"]}
        assert ids == {"H1", "H2"}

    def test_bm25_shares_one_fitted_model(self):
        r = build_analog_retriever(_HISTORY, lexical="bm25")
        lex = r.similarity_engine.lexical_scorer
        assert lex.model.n_docs == 3
        assert r.retrieval_index._prescorer.text_scorer is lex

    def test_bm25_settings_reach_the_model(self):
        model = BM25Model(k1=2.0, b=0.3, stopwords=["pump"])
        r = build_analog_retriever(_HISTORY, lexical="bm25", bm25_model=model,
                                   prescorer_text_weight=0.8)
        lex = r.similarity_engine.lexical_scorer
        assert lex.model is model and model.n_docs == 3
        assert (model.k1, model.b) == (2.0, 0.3)
        assert r.retrieval_index._prescorer.text_weight == 0.8
        assert "pump" not in tokenize("pump impeller", model.stopwords)

    def test_bm25_model_needs_bm25(self):
        with pytest.raises(ValueError, match="bm25_model"):
            build_analog_retriever(_HISTORY, bm25_model=BM25Model())

    def test_shared_key_map_is_used_by_the_backtest(self):
        from dackar.outage.evaluation import analog_backtest as bt
        from dackar.outage.stages.stage_d_analogs import HISTORY_KEYS, history_value
        rec = {"description_raw": "x", "outage_cycle": "RF-1",
               "actual_duration_hrs": 3.0, "emergent_flag": True}
        assert history_value(rec, "description") == "x"
        assert (bt._text(rec), bt._outage(rec), bt._duration(rec), bt._is_emergent(rec)) == (
            "x", "RF-1", 3.0, True)
        assert set(HISTORY_KEYS) >= {"description", "outage_id", "actual_duration_hours"}

    def test_default_is_token_overlap(self):
        from dackar.outage.outage_uncertainty.retrieval.lexical_similarity import (
            LexicalSimilarityScorer)
        r = build_analog_retriever(_HISTORY)
        assert isinstance(r.similarity_engine.lexical_scorer, LexicalSimilarityScorer)

    def test_invalid_lexical(self):
        with pytest.raises(ValueError):
            build_analog_retriever(_HISTORY, lexical="tfidf")

    def test_config_weights_govern_the_engine(self):
        cfg = HistoricalAnalogConfig(lexical_weight=0.5, semantic_weight=0.2, context_weight=0.3)
        r = build_analog_retriever(_HISTORY, cfg)
        assert r.similarity_engine.aggregator.weights["lexical"] == 0.5


# ===========================================================================
# Backtest
# ===========================================================================

class TestBacktestMechanics:

    def test_pinball(self):
        assert pinball_loss(10.0, 8.0, 0.8) == pytest.approx(1.6)
        assert pinball_loss(10.0, 12.0, 0.8) == pytest.approx(0.4)

    def test_summary_math(self):
        rows = [
            dict(actual_hours=10.0, p50_hours=9.0, p80_hours=12.0, p90_hours=14.0,
                 n_analogs=4, n_relevant=4),
            dict(actual_hours=20.0, p50_hours=15.0, p80_hours=18.0, p90_hours=22.0,
                 n_analogs=2, n_relevant=1),
            dict(actual_hours=5.0, p50_hours=5.0, p80_hours=6.0, p90_hours=7.0,
                 n_analogs=0, n_relevant=0),
        ]
        s = summarize(rows)
        assert s["n_queries"] == 3 and s["n_analog_based"] == 2 and s["n_no_analogs"] == 1
        assert s["coverage_p80"] == 0.5 and s["coverage_p90"] == 1.0
        assert s["analog_precision"] == pytest.approx(0.75)
        assert s["median_abs_pct_error_p50"] == pytest.approx(0.175)
        assert s["pinball_p80"] == pytest.approx(round((0.2 * 2 / 10 + 0.8 * 2 / 20) / 2, 4))

    def test_empty_summary(self):
        s = summarize([])
        assert s["n_queries"] == 0 and s["coverage_p80"] is None

    def test_same_family(self):
        q = {"component_family": "pump", "task_family": "overhaul"}
        assert same_family(q, {"component_family": "pump", "task_family": "overhaul"})
        assert not same_family(q, {"component_family": "pump", "task_family": "test"})
        assert not same_family({"component_family": None}, {"component_family": None})

    def test_uses_only_earlier_outages(self):
        built = []

        def build(history):
            built.append({r["outage_id"] for r in history})
            return build_analog_retriever(history)

        recs = _HISTORY + [
            {**_HISTORY[0], "activity_id": "Q2", "outage_id": "RF-2"},
            {**_HISTORY[0], "activity_id": "Q3", "outage_id": "RF-3"},
        ]
        result = backtest_analogs(recs, build=build)
        assert built == [{"RF-1"}, {"RF-1", "RF-2"}]
        assert [r["activity_id"] for r in result["rows"]] == ["Q2", "Q3"]

    def test_zero_duration_queries_are_skipped(self):
        recs = _HISTORY + [
            {**_HISTORY[0], "activity_id": "Q0", "outage_id": "RF-2",
             "actual_duration_hours": 0.0},
            {**_HISTORY[0], "activity_id": "Q2", "outage_id": "RF-2"},
        ]
        result = backtest_analogs(recs)
        assert [r["activity_id"] for r in result["rows"]] == ["Q2"]

    def test_default_order_compares_numbers_as_numbers(self):
        """RF-9 is older than RF-10."""
        recs = [{"outage_id": o} for o in ("RF-10", "RF-9", "RF-11", "RF-8")]
        assert default_outage_order(recs) == ["RF-8", "RF-9", "RF-10", "RF-11"]

    def test_default_order_follows_record_dates(self):
        recs = [
            {"outage_id": "2R24", "actual_start": "2021-03-02 08:00"},
            {"outage_id": "1R25", "actual_start": "2022-10-01 00:00"},
            {"outage_id": "1R25", "planned_start": "2022-09-28"},
            {"outage_id": "2R25", "created_date": "2023-04-11"},
        ]
        assert default_outage_order(recs) == ["2R24", "1R25", "2R25"]

    def test_default_order_falls_back_to_ids_when_a_date_is_missing(self):
        recs = [{"outage_id": "RF-10", "actual_start": "2020-01-01"},
                {"outage_id": "RF-9"}]
        assert default_outage_order(recs) == ["RF-9", "RF-10"]

    def test_backtest_uses_the_natural_order(self):
        recs = [{**_HISTORY[0], "activity_id": f"Q{o}", "outage_id": o}
                for o in ("RF-10", "RF-9")] + [{**r, "outage_id": "RF-8"} for r in _HISTORY]
        result = backtest_analogs(recs)
        assert result["summary"]["outage_order"] == ["RF-8", "RF-9", "RF-10"]
        assert [r["outage_id"] for r in result["rows"]] == ["RF-9", "RF-10"]

    def test_rows_carry_sample_size_and_fallback(self):
        recs = _HISTORY + [{**_HISTORY[0], "activity_id": "Q2", "outage_id": "RF-2"}]
        row = backtest_analogs(recs)["rows"][0]
        assert row["sample_size"] == 2 and row["fallback_used"] is False

    def test_unknown_outage_order_is_rejected(self):
        with pytest.raises(ValueError, match="none of the outage ids"):
            backtest_analogs(_HISTORY, outage_order=["RF-17 prep", "RF-18 prep"])

    def test_clean_is_applied(self):
        seen = []

        def build(history):
            seen.extend(r["description"] for r in history)
            return build_analog_retriever(history)

        recs = _HISTORY + [{**_HISTORY[0], "activity_id": "Q2", "outage_id": "RF-2"}]
        backtest_analogs(recs, build=build, clean=str.lower)
        assert seen and all(s == s.lower() for s in seen)


class TestMillbrookBacktest:
    """Pins the Unit 2 backtest for the default settings (synthetic data)."""

    @pytest.fixture(scope="class")
    def summary(self):
        import backtest_analogs as bt
        return bt.run()["summary"]

    def test_pinned_default_summary(self, summary):
        assert summary["n_queries"] == 24
        assert summary["n_no_analogs"] == 3
        assert summary["coverage_p80"] == pytest.approx(0.81)
        assert summary["coverage_p90"] == pytest.approx(0.857)
        assert summary["analog_precision"] == pytest.approx(0.927)

    def test_replay_order_and_single_analog_count(self, summary):
        assert summary["outage_order"] == ["RF-17", "RF-18", "RF-19", "RF-20", "RF-21", "RF-22"]
        assert summary["n_single_analog"] == 8

    def test_weibull_and_hazen_runs_are_comparable(self, summary):
        """Smoke test: on this history the two methods differ by
        one job, so this pins comparability, not that Weibull is better."""
        import backtest_analogs as bt
        hazen = bt.run(quantile_method="hazen")["summary"]
        assert hazen["n_analog_based"] == summary["n_analog_based"] == 21
        assert abs(summary["coverage_p80"] - hazen["coverage_p80"]) <= 1 / 21 + 1e-3

    def test_paper_threshold_admits_wrong_family_analogs(self, summary):
        import backtest_analogs as bt
        low = bt.run(threshold=0.35)["summary"]
        assert low["analog_precision"] < summary["analog_precision"] - 0.2
        assert low["coverage_p80"] < summary["coverage_p80"]

    def test_bm25_runs_end_to_end(self):
        import backtest_analogs as bt
        s = bt.run(lexical="bm25")["summary"]
        assert s["n_queries"] == 24 and not math.isnan(s["coverage_p80"])
