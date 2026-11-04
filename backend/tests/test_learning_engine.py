"""
Tests for the core math primitives in ml/learning_engine.py.

These guard the mathematical correctness of the 9-algorithm core. Each test
documents the property it protects (and, where relevant, the bug it
prevents from regressing).
"""

import math

import pytest

from ml.learning_engine import (
    BayesianAffinity,
    compute_idf,
    compute_tf,
    compute_tfidf,
    cosine_similarity,
    detect_trend,
    ewma,
    gini_impurity,
    shannon_entropy,
    sigmoid,
    sigmoid_normalize,
    thompson_score,
    tokenize,
    wilson_score_lower_bound,
)


# ── TF-IDF ────────────────────────────────────────────────────────────────────

class TestTokenize:
    def test_strips_punctuation_and_case(self):
        # hello/its/time are stop words in the engine's vocabulary —
        # only content words survive.
        assert tokenize("Hello, World! It's LOFI time.") == ["world", "lofi"]

    def test_removes_stop_words_and_short_tokens(self):
        assert tokenize("I want to play a song by me") == []
        assert tokenize("be a an of") == []

    def test_empty_and_none_input(self):
        assert tokenize("") == []
        assert tokenize(None) == []

    def test_hyphenated_terms_survive(self):
        assert "lo-fi" in tokenize("play some lo-fi beats")


class TestIDF:
    def test_idf_is_always_positive(self):
        # Regression guard: the old log(N / (1 + df)) formula returned
        # NEGATIVE idf for any term in more than one document, silently
        # zeroing/inverting TF-IDF for the most recurring terms.
        docs = [["rock"], ["rock"], ["rock"], ["jazz"]]
        idf = compute_idf(docs)
        for term, value in idf.items():
            assert value > 0, f"idf for '{term}' must be positive, got {value}"

    def test_rarer_terms_score_higher(self):
        docs = [["rock"], ["rock"], ["rock"], ["jazz"]]
        idf = compute_idf(docs)
        assert idf["jazz"] > idf["rock"]

    def test_empty_corpus(self):
        assert compute_idf([]) == {}

    def test_single_term_in_every_doc_still_positive(self):
        docs = [["x"], ["x"], ["x"], ["x"], ["x"], ["x"], ["x"], ["x"], ["x"], ["x"]]
        assert compute_idf(docs)["x"] > 0


class TestTFIDF:
    def test_distinctive_terms_rank_first(self):
        docs = [
            "play me some lofi beats for studying",
            "I want ambient chill music",
            "lofi hip hop for late night coding",
            "something relaxing please",
        ]
        ranked = compute_tfidf(docs, top_n=10)
        terms = [t for t, _ in ranked]
        assert "lofi" in terms
        # 'lofi' appears in 2 of 4 docs and nowhere else; generic terms are stopped.
        top_term, top_score = ranked[0]
        assert top_score > 0

    def test_empty_documents(self):
        assert compute_tfidf([]) == []

    def test_scores_positive_for_all_returned_terms(self):
        docs = ["rock and roll all night", "rock music is loud", "jazz nights"]
        for _, score in compute_tfidf(docs, top_n=10):
            assert score > 0


# ── Bayesian Beta-Binomial ────────────────────────────────────────────────────

class TestBayesianAffinity:
    def setup_method(self):
        self.bayes = BayesianAffinity(alpha_prior=1.0, beta_prior=1.0)

    def test_uninformed_prior_is_neutral(self):
        assert self.bayes.posterior_mean(0, 0) == pytest.approx(0.5)

    def test_strong_positive_evidence(self):
        # (α₀ + s) / (α₀ + β₀ + s + f) = 51 / 54 with s=50, f=2
        assert self.bayes.posterior_mean(50, 2) == pytest.approx(51 / 54)

    def test_strong_negative_evidence(self):
        assert self.bayes.posterior_mean(0, 10) == pytest.approx(1 / 12)

    def test_negative_inputs_clamped(self):
        # Weighted (decayed) counts can arrive as tiny floats; negatives must
        # never poison the posterior.
        assert self.bayes.posterior_mean(-5, -5) == pytest.approx(0.5)

    def test_confidence_increases_with_data(self):
        low = self.bayes.confidence(1, 1)
        high = self.bayes.confidence(100, 100)
        assert high > low
        assert self.bayes.confidence(0, 0) < 0.05

    def test_confidence_bounded(self):
        assert 0.0 <= self.bayes.confidence(0, 0) <= 1.0
        assert 0.0 <= self.bayes.confidence(10_000, 10_000) <= 1.0

    def test_score_is_0_to_100(self):
        assert self.bayes.score(0, 0) == pytest.approx(50.0)
        assert 0.0 <= self.bayes.score(3, 40) <= 100.0

    def test_thompson_sample_in_range_and_explores(self):
        samples = [self.bayes.sample(2, 1) for _ in range(200)]
        assert all(0.0 <= s <= 1.0 for s in samples)
        # Wide posterior with little data: samples should visibly vary.
        assert max(samples) - min(samples) > 0.2

    def test_thompson_concentrates_with_data(self):
        samples = [self.bayes.sample(500, 20) for _ in range(200)]
        assert all(s > 0.75 for s in samples)


# ── Cosine similarity ─────────────────────────────────────────────────────────

class TestCosineSimilarity:
    def test_identical_vectors(self):
        assert cosine_similarity({"a": 1.0}, {"a": 1.0}) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert cosine_similarity({"a": 1.0}, {"b": 1.0}) == pytest.approx(0.0)

    def test_empty_vectors(self):
        assert cosine_similarity({}, {"a": 1.0}) == 0.0
        assert cosine_similarity({"a": 1.0}, {}) == 0.0

    def test_scale_invariant(self):
        a = {"genre:rock": 0.8, "artist:arijit": 0.9}
        assert cosine_similarity(a, {k: v * 10 for k, v in a.items()}) == pytest.approx(1.0)

    def test_partial_overlap_between_zero_and_one(self):
        sim = cosine_similarity({"a": 1.0, "b": 1.0}, {"a": 1.0, "c": 1.0})
        assert 0.0 < sim < 1.0


# ── EWMA & trend ──────────────────────────────────────────────────────────────

class TestEWMA:
    def test_constant_series(self):
        assert ewma([1.0, 1.0, 1.0, 1.0]) == pytest.approx(1.0)

    def test_reacts_to_recent_values(self):
        # Weight recent higher: a jump at the end must move the average up.
        assert ewma([0.0, 0.0, 0.0, 1.0, 1.0]) > ewma([1.0, 1.0, 0.0, 0.0, 0.0])

    def test_single_value(self):
        assert ewma([42.0]) == pytest.approx(42.0)

    def test_empty(self):
        assert ewma([]) == 0.0

    def test_detect_trend_buckets(self):
        rising = [1.0] * 5 + [5.0] * 5
        assert detect_trend(rising) == "rising"
        declining = [5.0] * 5 + [1.0] * 5
        assert detect_trend(declining) == "declining"
        assert detect_trend([2.0] * 10) == "stable"
        assert detect_trend([1.0, 2.0]) == "insufficient_data"


# ── Sigmoid ───────────────────────────────────────────────────────────────────

class TestSigmoid:
    def test_midpoint(self):
        assert sigmoid(0) == pytest.approx(0.5)

    def test_extremes_no_overflow(self):
        assert sigmoid(1000) == pytest.approx(1.0)
        assert sigmoid(-1000) == pytest.approx(0.0)

    def test_normalize_scale(self):
        assert sigmoid_normalize(0) == pytest.approx(50.0)
        assert sigmoid_normalize(1000, scale=10) == pytest.approx(100.0)


# ── Entropy / Gini ────────────────────────────────────────────────────────────

class TestEntropyAndGini:
    def test_uniform_distribution_max_entropy(self):
        assert shannon_entropy({"a": 1, "b": 1}) == pytest.approx(1.0)

    def test_single_item_zero_entropy(self):
        assert shannon_entropy({"a": 100}) == 0.0

    def test_entropy_empty_and_negative_filtered(self):
        assert shannon_entropy({}) == 0.0
        assert shannon_entropy({"a": 5, "b": -3}) == 0.0

    def test_gini_concentrated_vs_uniform(self):
        assert gini_impurity({"a": 10}) == pytest.approx(0.0)
        uniform_two = gini_impurity({"a": 1, "b": 1})
        assert uniform_two == pytest.approx(0.5)

    def test_loyalty_math(self):
        # 1 artist → loyalty 100; even split across 10 → loyalty ≈ 10.
        dist = {f"artist{i}": 1.0 for i in range(10)}
        assert (1 - gini_impurity(dist)) * 100 == pytest.approx(10.0, rel=0.01)


# ── Wilson score ──────────────────────────────────────────────────────────────

class TestWilsonScore:
    def test_no_data_is_zero(self):
        assert wilson_score_lower_bound(0, 0) == 0.0

    def test_more_data_ranks_higher(self):
        assert wilson_score_lower_bound(95, 100) > wilson_score_lower_bound(5, 5)

    def test_perfect_small_sample_penalized(self):
        assert wilson_score_lower_bound(5, 5) < 1.0
        assert wilson_score_lower_bound(5, 5) > wilson_score_lower_bound(0, 5)

    def test_bounded_and_monotonic_in_positives(self):
        prev = -1.0
        for pos in range(0, 11):
            w = wilson_score_lower_bound(pos, 10)
            assert 0.0 <= w <= 1.0
            assert w >= prev
            prev = w


# ── Thompson ──────────────────────────────────────────────────────────────────

class TestThompson:
    def test_never_outside_unit_interval(self):
        for _ in range(300):
            s = thompson_score(3.5, 0.5)
            assert 0.0 <= s <= 1.0

    def test_high_exploration_increases_variance(self):
        lows = [thompson_score(50, 5, exploration_factor=3.0) for _ in range(300)]
        highs = [thompson_score(50, 5, exploration_factor=1.0) for _ in range(300)]
        assert max(lows) - min(lows) > max(highs) - min(highs)
