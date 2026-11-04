"""
Tests for the statistical models and aggregation glue in the ML pipeline:
preference-trainer decay math, ranking-engine vectors and diversity,
companion-context derivation, and the chat-interest vector.

These functions are exercised with plain dicts (the same shapes MongoDB
documents deserialize into), so no database or network is required.
"""

import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from ml.learning_engine import shannon_entropy
from ml.ranking_engine import (
    DIMENSION_WEIGHTS,
    build_chat_interest_vector,
    inject_diversity,
)
from ml.recommendation_engine import (
    DEFAULT_COMPANION_CONTEXT,
    _derive_companion_context,
)
from ml.user_profile_builder import _decay_weight


# ── Ranking-engine invariants ─────────────────────────────────────────────────

class TestDimensionWeights:
    def test_weights_sum_to_one(self):
        assert sum(DIMENSION_WEIGHTS.values()) == pytest.approx(1.0)

    def test_all_seven_dimensions_present(self):
        assert set(DIMENSION_WEIGHTS) == {
            "mood_match", "genre_affinity", "artist_affinity",
            "listening_history", "chat_context", "user_preferences",
            "discovery_factor",
        }


# ── Diversity injection ───────────────────────────────────────────────────────

def _song(idx, artist, genre, score=50.0):
    return {
        "id": f"t{idx}",
        "title": f"Track {idx}",
        "artist": artist,
        "genre": genre,
        "score": score,
    }


class TestInjectDiversity:
    """Caps bind on the primary pass; a documented backfill fills any
    remaining slots from the leftover pool when diverse candidates run
    out (returning 2 songs because caps bound early would be worse UX)."""

    def test_artist_cap_binds_when_alternatives_exist(self):
        pool = [
            _song(1, "artistA", "g1", 90), _song(2, "artistA", "g2", 89),
            _song(3, "artistA", "g3", 88), _song(4, "artistA", "g4", 87),
            _song(5, "artistB", "g1", 86), _song(6, "artistB", "g2", 85),
        ]
        result = inject_diversity(pool, limit=4)
        artists = [s["artist"] for s in result]
        assert artists.count("artistA") <= 2
        assert len(result) == 4

    def test_genre_cap_binds_when_alternatives_exist(self):
        pool = (
            [_song(i, f"a{i}", "lofi", 90 - i) for i in range(6)] +
            [_song(100 + i, f"b{i}", "rock", 80 - i) for i in range(4)]
        )
        result = inject_diversity(pool, limit=8)
        genres = [s["genre"] for s in result]
        assert genres.count("lofi") <= 4
        assert len(result) == 8

    def test_backfills_from_leftover_pool_when_diverse_candidates_thin(self):
        pool = [_song(i, "only artist", "only genre") for i in range(10)]
        result = inject_diversity(pool, limit=10)
        assert len(result) == 10

    def test_returns_at_most_limit(self):
        pool = [_song(i, f"a{i}", f"g{i}") for i in range(20)]
        assert len(inject_diversity(pool, limit=6)) == 6

    def test_backfills_when_pools_are_thin(self):
        pool = [_song(1, "same artist", "same genre")]
        assert len(inject_diversity(pool, limit=5)) == 1

    def test_empty(self):
        assert inject_diversity([], limit=5) == []


# ── Chat-interest vector (D5) ─────────────────────────────────────────────────

class TestChatInterestVector:
    def test_builds_tag_dimensions_from_tfidf_terms(self):
        interests = {
            "tfidf_top_terms": [
                {"term": "lofi", "tfidf_score": 0.12},
                {"term": "rain", "tfidf_score": 0.05},
            ],
        }
        vec = build_chat_interest_vector(interests)
        assert vec["tag:lofi"] == pytest.approx(0.6)
        assert vec["tag:rain"] == pytest.approx(0.25)

    def test_maps_tfidf_genres(self):
        interests = {"tfidf_genres": [{"name": "bollywood", "tfidf_score": 0.3}]}
        vec = build_chat_interest_vector(interests)
        assert vec["genre:bollywood"] == pytest.approx(1.0)  # capped at 1.0

    def test_handles_legacy_tuple_shape(self):
        vec = build_chat_interest_vector({"tfidf_top_terms": [["lofi", 0.1]]})
        assert vec["tag:lofi"] == pytest.approx(0.5)

    def test_empty_or_malformed_input(self):
        assert build_chat_interest_vector({}) == {}
        assert build_chat_interest_vector(None) == {}
        assert build_chat_interest_vector({"tfidf_top_terms": [42, "junk"]}) == {}

    def test_zero_and_negative_scores_excluded(self):
        vec = build_chat_interest_vector({
            "tfidf_top_terms": [
                {"term": "zero", "tfidf_score": 0.0},
                {"term": "neg", "tfidf_score": -0.5},
            ],
        })
        assert vec == {}


# ── Companion context derivation ──────────────────────────────────────────────

class TestDeriveCompanionContext:
    def test_gemini_fields_win_over_rules(self):
        ctx = {
            "mood": "sad",
            "user_need": "being_heard",
            "conversation_goal": "emotional_support",
            "should_recommend_music": False,
        }
        result = _derive_companion_context(ctx, mood="sad")
        assert result["user_need"] == "being_heard"
        assert result["should_recommend_music"] is False
        assert result["source"] == "gemini"

    def test_rule_fallback_for_breakup_message(self):
        ctx = {"user_message": "we just broke up last week"}
        result = _derive_companion_context(ctx, mood="sad")
        assert result["conversation_goal"] == "emotional_support"
        assert result["should_recommend_music"] is False
        assert result["source"] == "rule_based"

    def test_rule_fallback_for_workout_message(self):
        ctx = {"message": "gym workout time"}
        result = _derive_companion_context(ctx, mood="energetic")
        assert result["should_recommend_music"] is True
        assert "upbeat" in result["activity_tags"]

    def test_neutral_default_when_no_signal(self):
        result = _derive_companion_context({}, mood="calm")
        assert result["emotional_state"] == "calm"
        assert result["should_recommend_music"] is True

    def test_defaults_are_sane(self):
        assert DEFAULT_COMPANION_CONTEXT["should_recommend_music"] is True


# ── Temporal decay (user_profile_builder shared primitive) ────────────────────

class TestTemporalDecay:
    def test_half_life_semantics(self):
        now = datetime.now(timezone.utc)
        fresh = _decay_weight(now, now)
        one_half_life = _decay_weight(now - timedelta(days=21), now)
        two_half_lives = _decay_weight(now - timedelta(days=42), now)
        assert fresh == pytest.approx(1.0)
        assert one_half_life == pytest.approx(0.5)
        assert two_half_lives == pytest.approx(0.25)

    def test_future_timestamp_clamped(self):
        now = datetime.now(timezone.utc)
        assert _decay_weight(now + timedelta(days=5), now) == pytest.approx(1.0)

    def test_naive_timestamp_treated_as_utc(self):
        now = datetime.now(timezone.utc)
        naive = datetime.now()  # no tzinfo
        w = _decay_weight(naive, now)
        assert 0.0 < w <= 1.0

    def test_unknown_timestamp(self):
        now = datetime.now(timezone.utc)
        assert _decay_weight(None, now) == pytest.approx(0.5)


# ── Taste-profile derived summaries ───────────────────────────────────────────

class TestEntropyOnProfileDistributions:
    """Genre diversity feeds Music DNA; protect the distribution math."""

    def test_diversity_uses_normalized_entropy(self):
        dist = {"rock": 30.0, "pop": 10.0}
        h = shannon_entropy(dist)
        assert 0.0 < h < 1.0

    def test_concentrated_taste_is_low_diversity(self):
        assert shannon_entropy({"rock": 100.0}) == 0.0
