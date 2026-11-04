"""
Tests for conversational-AI behavior: fallback intent classification,
fallback reply shape (the full backward-compatibility contract), JSON
parsing robustness, and the circuit breaker.
"""

import pytest

from app.services.ai_service import (
    DEFAULT_INTENT_RESULT,
    MOOD_VALENCE,
    _classify_intent_fallback,
    _fallback_companion_analyze,
    _fallback_mood_detect,
    _safe_json_parse,
    _build_memory_context,
    _build_style_context,
)
from ml.background import BreakerOpenError, CircuitBreaker, call_with_breaker


# ── Fallback intent classification ────────────────────────────────────────────

class TestIntentFallback:
    def test_vent_detection(self):
        result = _classify_intent_fallback("I just want to talk, not looking for advice")
        assert result["intent"] == "vent"
        assert result["should_recommend_music"] is False

    def test_grief_detection(self):
        result = _classify_intent_fallback("I lost my grandfather last month")
        assert result["conversation_goal"] == "emotional_support"
        assert result["should_recommend_music"] is False

    def test_celebration_detection(self):
        result = _classify_intent_fallback("I got the job today!")
        assert result["intent"] == "celebrate"
        assert result["should_recommend_music"] is True

    def test_music_request_detection(self):
        result = _classify_intent_fallback("recommend a song for my workout")
        assert result["intent"] == "request_music"
        assert result["should_recommend_music"] is True

    def test_casual_default(self):
        result = _classify_intent_fallback("hey how's it going")
        assert result == DEFAULT_INTENT_RESULT

    def test_first_matching_rule_wins(self):
        # Contains both grief and vent phrasing; rule order decides.
        result = _classify_intent_fallback("need to vent... I lost my dog")
        assert result["intent"] in ("vent", "seek_comfort")


# ── Fallback companion output contract ────────────────────────────────────────

class TestFallbackCompanionAnalyze:
    REQUIRED_KEYS = {
        "reply", "mood", "emotion_analysis", "intent", "conversation_goal",
        "user_need", "response_style", "should_recommend_music", "confidence",
        "music_context", "memory_candidates", "follow_up_question",
        "recommendation_reason", "language", "artist", "genre", "activity",
        "tempo", "energy", "search_query", "recommended_tags",
        "emotional_state", "activity_tags", "method",
    }

    def test_full_backward_compatible_shape(self):
        # recommendation_engine._derive_companion_context() and the chat
        # route read these flat keys directly — they must never disappear.
        result = _fallback_companion_analyze("I'm so stressed about my exam")
        assert self.REQUIRED_KEYS.issubset(result.keys())
        assert result["method"] == "fallback"

    def test_memory_candidates_never_fabricated(self):
        result = _fallback_companion_analyze("I have an exam next week")
        assert result["memory_candidates"] == []

    def test_valence_is_descriptive(self):
        result = _fallback_companion_analyze("feeling sad and lonely")
        expected_valence = MOOD_VALENCE.get(result["mood"])
        assert result["emotion_analysis"]["valence"] == expected_valence

    def test_confidence_never_overclaims(self):
        result = _fallback_companion_analyze("anything at all")
        assert 0.0 <= result["confidence"] <= 0.45

    def test_flat_music_fields_mirror_music_context(self):
        result = _fallback_companion_analyze("play some calm music")
        assert result["artist"] == result["music_context"]["artist"]
        assert result["genre"] == result["music_context"]["genre"]
        assert result["recommended_tags"] == result["music_context"]["recommended_tags"]

    def test_mood_is_a_known_state(self):
        result = _fallback_companion_analyze("let's party tonight!")
        assert result["mood"] in MOOD_VALENCE


class TestFallbackMoodDetect:
    def test_detects_happy(self):
        assert _fallback_mood_detect("I am so happy and joyful today")["mood"] == "happy"

    def test_detects_stressed(self):
        assert _fallback_mood_detect("totally stressed and anxious")["mood"] == "stressed"

    def test_defaults_to_calm(self):
        assert _fallback_mood_detect("hello there")["mood"] == "calm"

    def test_returns_required_flat_fields(self):
        result = _fallback_mood_detect("gym time, feeling pumped")
        for key in ("reply", "mood", "confidence", "recommended_tags", "method"):
            assert key in result


# ── JSON parsing robustness ───────────────────────────────────────────────────

class TestSafeJsonParse:
    def test_plain_json(self):
        assert _safe_json_parse('{"a": 1}') == {"a": 1}

    def test_markdown_fenced_json(self):
        text = '```json\n{"mood": "calm", "confidence": 0.9}\n```'
        assert _safe_json_parse(text)["mood"] == "calm"

    def test_json_embedded_in_prose(self):
        text = 'Sure! Here is the analysis: {"mood": "happy"} hope that helps'
        assert _safe_json_parse(text)["mood"] == "happy"

    def test_invalid_input_raises(self):
        with pytest.raises(Exception):
            _safe_json_parse("no json here at all")


# ── Prompt context builders ───────────────────────────────────────────────────

class TestContextBuilders:
    def test_memory_context_renders_facts(self):
        memory = {"facts": [
            {"fact_type": "event", "content": "has an exam next week"},
            {"fact_type": "goal", "content": "wants to run a marathon"},
        ]}
        text = _build_memory_context(memory)
        assert "has an exam next week" in text
        assert "(event)" in text

    def test_memory_context_empty(self):
        assert _build_memory_context(None) == ""
        assert _build_memory_context({}) == ""
        assert _build_memory_context({"facts": []}) == ""

    def test_style_context_renders_profile(self):
        profile = {
            "preferred_style": "concise_supportive",
            "common_topics": [{"name": "exams"}, {"name": "work"}],
            "emotional_patterns": ["stressed", "motivated"],
        }
        text = _build_style_context(profile)
        assert "concise_supportive" in text
        assert "exams" in text

    def test_style_context_empty(self):
        assert _build_style_context(None) == ""
        assert _build_style_context({}) == ""


# ── Circuit breaker ───────────────────────────────────────────────────────────

class TestCircuitBreaker:
    def test_opens_after_threshold(self):
        breaker = CircuitBreaker("test", failure_threshold=3, reset_timeout=60.0)

        async def fail():
            raise RuntimeError("boom")

        import asyncio
        for _ in range(3):
            with pytest.raises(RuntimeError):
                asyncio.run(call_with_breaker(breaker, fail))
        assert breaker.is_open

        # While open, calls fail fast without invoking the dependency.
        with pytest.raises(BreakerOpenError):
            asyncio.run(call_with_breaker(breaker, fail))

    def test_success_resets_consecutive_failures(self):
        breaker = CircuitBreaker("test", failure_threshold=3, reset_timeout=60.0)

        async def fail():
            raise RuntimeError("boom")

        async def ok():
            return "fine"

        import asyncio
        for _ in range(2):
            with pytest.raises(RuntimeError):
                asyncio.run(call_with_breaker(breaker, fail))
        assert asyncio.run(call_with_breaker(breaker, ok)) == "fine"
        breaker.record_failure()  # only 1 consecutive failure now
        assert not breaker.is_open

    def test_half_open_probe_after_timeout(self):
        breaker = CircuitBreaker("test", failure_threshold=1, reset_timeout=0.15)

        async def fail():
            raise RuntimeError("boom")

        import asyncio
        import time
        with pytest.raises(RuntimeError):
            asyncio.run(call_with_breaker(breaker, fail))
        assert breaker.is_open  # still inside the open window
        time.sleep(0.2)
        assert not breaker.is_open  # half-open → one probe allowed
