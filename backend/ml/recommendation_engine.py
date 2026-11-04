"""
LyriBotix – ML Recommendation Engine
=====================================

Main orchestrator for the full recommendation pipeline.

UPGRADED PIPELINE (human-context aware):

  User Situation (raw message / event)
      ↓
  Emotion            ┐
      ↓               │
  Intent              │  Companion Context
      ↓               │  (from Gemini, with rule-based fallback)
  Conversation Goal   │
      ↓               ┘
  Historical Behavior (mood correlation, taste profile)
      ↓
  Music DNA
      ↓
  Preference Profile
      ↓
  Context-Weighted Recommendation Scoring
      ↓
  Diversity Injection
      ↓
  Explained, Final Recommendations

This replaces the old flat pipeline:

  User mood → Songs

with a layered pipeline that reasons about *why* the user might want music
at all, and *why* a specific track fits their situation — not just their
mood label.

Backward compatible:
  - run_recommendation_pipeline() signature is unchanged.
  - All existing modules (Gemini analysis, Music DNA, Bayesian preference
    profile, mood correlation, music search, ranking engine, diversity
    injection) are still used, untouched.
  - Existing response keys (songs, mood, merged_tags, avoided_genres,
    context_summary, dna_summary, total_candidates, ranked_count) are all
    still present. New keys are additive only.
"""

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ml.user_profile_builder import get_music_dna
from ml.preference_trainer import get_taste_profile
from ml.mood_correlation_engine import (
    get_preferred_tags_for_mood,
    get_mood_genre_correlation,
)
from ml.ranking_engine import score_candidates, inject_diversity
from ml.chat_interest_analyzer import analyze_chat_interests
from app.services.saavn_service import (
    MOOD_TO_SAAVN_TAGS,
    DEFAULT_TAGS,
    get_recommendations_by_mood,
    search_tracks,
    search_by_artist,
    get_popular_tracks,
    get_genre_tracks,
)

logger = logging.getLogger("lyribotix.ml.engine")


# ─────────────────────────────────────────────────────────────────────────
# Tunable weights for the context-weighting layer.
# These sit on top of (not replacing) the existing 7-dimension ranking
# engine score, so the final score blends "does this track rank well in
# general" with "does this track fit *this* human situation right now".
# ─────────────────────────────────────────────────────────────────────────
CONTEXT_WEIGHTS = {
    "emotion_match": 0.25,
    "personal_preference": 0.20,
    "historical_success": 0.15,
    "current_activity": 0.15,
    "conversation_relevance": 0.15,
    "discovery_factor": 0.10,
}

# Blend ratio between the existing ranking-engine score and the new
# context-weighting score. Existing engine still dominates so behavior
# doesn't regress; context weighting nudges/re-ranks and drives the
# explanation, rather than replacing proven scoring logic.
BASE_SCORE_WEIGHT = 0.6
CONTEXT_SCORE_WEIGHT = 0.4


# ─────────────────────────────────────────────────────────────────────────
# Rule-based fallback situation map.
#
# Gemini is expected to return structured companion context
# (user_need, conversation_goal, emotional_state, should_recommend_music)
# on analysis_context. When it's missing/partial (older callers, Gemini
# call failed, direct music-route calls with no chat context), we fall
# back to this deterministic keyword/situation → context table instead of
# guessing. This is explicit, inspectable logic — not a language model
# call and not invented text; it only fills fields Gemini didn't supply.
# ─────────────────────────────────────────────────────────────────────────
SITUATION_RULES: List[Dict[str, Any]] = [
    {
        "keywords": ["interview", "exam", "test tomorrow", "presentation", "big meeting"],
        "user_need": "confidence_building",
        "conversation_goal": "preparation_support",
        "emotional_state": "anxious",
        "activity_tags": ["focus", "instrumental", "calm", "concentration"],
        "should_recommend_music": True,
    },
    {
        "keywords": ["breakup", "broke up", "heartbroken", "miss him", "miss her"],
        "user_need": "emotional_processing",
        "conversation_goal": "emotional_support",
        "emotional_state": "sad",
        "activity_tags": ["melancholic", "acoustic", "reflective"],
        "should_recommend_music": False,
    },
    {
        "keywords": ["workout", "gym", "running", "training session"],
        "user_need": "energy_boost",
        "conversation_goal": "activity_support",
        "emotional_state": "motivated",
        "activity_tags": ["upbeat", "electronic", "high-energy"],
        "should_recommend_music": True,
    },
    {
        "keywords": ["studying", "need to focus", "deadline", "working on"],
        "user_need": "concentration",
        "conversation_goal": "productivity_support",
        "emotional_state": "stressed",
        "activity_tags": ["instrumental", "ambient", "lo-fi"],
        "should_recommend_music": True,
    },
    {
        "keywords": ["can't sleep", "insomnia", "going to bed", "winding down"],
        "user_need": "relaxation",
        "conversation_goal": "wind_down_support",
        "emotional_state": "tired",
        "activity_tags": ["ambient", "soft", "sleep"],
        "should_recommend_music": True,
    },
    {
        "keywords": ["just want to talk", "need to vent", "just listen", "not looking for advice"],
        "user_need": "being_heard",
        "conversation_goal": "emotional_support",
        "emotional_state": "overwhelmed",
        "activity_tags": [],
        "should_recommend_music": False,
    },
    {
        "keywords": ["celebrating", "got the job", "good news", "we won"],
        "user_need": "shared_joy",
        "conversation_goal": "celebration_support",
        "emotional_state": "happy",
        "activity_tags": ["upbeat", "feel-good", "pop"],
        "should_recommend_music": True,
    },
    {
        "keywords": ["lost my", "passed away", "funeral", "grieving"],
        "user_need": "comfort",
        "conversation_goal": "emotional_support",
        "emotional_state": "grieving",
        "activity_tags": [],
        "should_recommend_music": False,
    },
]

# Fallback when neither Gemini context nor keyword rules match anything.
DEFAULT_COMPANION_CONTEXT = {
    "user_need": "general_enjoyment",
    "conversation_goal": "music_discovery",
    "emotional_state": "neutral",
    "activity_tags": [],
    "should_recommend_music": True,
    "source": "default",
}


def _derive_companion_context(ctx: Dict[str, Any], mood: str) -> Dict[str, Any]:
    """
    Build the companion context that drives the rest of the pipeline.

    Priority order:
      1. Structured fields already produced by Gemini on analysis_context
         (user_need, conversation_goal, emotional_state,
         should_recommend_music) — used as-is when present.
      2. Rule-based inference from the raw user message / situation text,
         for any fields Gemini didn't supply.
      3. Neutral defaults for anything still missing.
    """
    gemini_need = ctx.get("user_need")
    gemini_goal = ctx.get("conversation_goal")
    gemini_emotion = ctx.get("emotional_state") or ctx.get("mood")
    gemini_should_recommend = ctx.get("should_recommend_music")

    raw_text = " ".join(
        str(ctx.get(k, "")) for k in ("user_message", "situation", "message", "text")
    ).lower()

    matched_rule = None
    if raw_text:
        for rule in SITUATION_RULES:
            if any(kw in raw_text for kw in rule["keywords"]):
                matched_rule = rule
                break

    companion_context = dict(DEFAULT_COMPANION_CONTEXT)
    companion_context["emotional_state"] = mood or companion_context["emotional_state"]

    if matched_rule:
        companion_context.update(
            {
                "user_need": matched_rule["user_need"],
                "conversation_goal": matched_rule["conversation_goal"],
                "emotional_state": matched_rule["emotional_state"],
                "activity_tags": matched_rule["activity_tags"],
                "should_recommend_music": matched_rule["should_recommend_music"],
                "source": "rule_based",
            }
        )

    # Gemini's structured output always wins when present — it has actual
    # conversational context the keyword table can't see.
    if gemini_need:
        companion_context["user_need"] = gemini_need
        companion_context["source"] = "gemini"
    if gemini_goal:
        companion_context["conversation_goal"] = gemini_goal
        companion_context["source"] = "gemini"
    if gemini_emotion:
        companion_context["emotional_state"] = gemini_emotion
    if gemini_should_recommend is not None:
        companion_context["should_recommend_music"] = bool(gemini_should_recommend)
        companion_context["source"] = "gemini"

    if ctx.get("activity_tags"):
        companion_context["activity_tags"] = ctx["activity_tags"]

    return companion_context


# ─────────────────────────────────────────────────────────────────────────
# Context-weighting scoring layer
# ─────────────────────────────────────────────────────────────────────────

def _tags_of(song: Dict[str, Any]) -> List[str]:
    tags = song.get("tags") or song.get("mood_tags") or []
    genre = song.get("genre") or song.get("genre_name")
    if genre:
        tags = list(tags) + [genre]
    return [str(t).lower() for t in tags]


def _score_emotion_match(song: Dict[str, Any], mood: str, companion: Dict[str, Any]) -> float:
    song_tags = set(_tags_of(song))
    target = {mood.lower()} if mood else set()
    target |= {companion.get("emotional_state", "").lower()}
    if not song_tags or not target:
        return 0.5
    overlap = len(song_tags & target)
    return min(1.0, 0.5 + overlap * 0.5)


def _score_personal_preference(song: Dict[str, Any], taste: Dict[str, Any]) -> float:
    if not isinstance(taste, dict):
        return 0.5
    genre_affinity = taste.get("genre_affinity", {}) or {}
    artist_affinity = taste.get("artist_affinity", {}) or {}
    song_genre = str(song.get("genre") or song.get("genre_name") or "").lower()
    song_artist = str(song.get("artist_name") or song.get("artist") or "").lower()

    score = 0.4
    for g, weight in genre_affinity.items():
        if str(g).lower() == song_genre:
            score = max(score, min(1.0, 0.4 + float(weight or 0)))
            break
    for a, weight in artist_affinity.items():
        if str(a).lower() == song_artist:
            score = max(score, min(1.0, 0.5 + float(weight or 0)))
            break
    return score


def _score_historical_success(song: Dict[str, Any], mood_corr: Dict[str, Any]) -> float:
    if not isinstance(mood_corr, dict):
        return 0.5
    preferred = mood_corr.get("preferred_genres", []) or []
    success_rate = mood_corr.get("success_rate")
    song_genre = str(song.get("genre") or song.get("genre_name") or "").lower()

    preferred_names = [
        str(g["name"]).lower() if isinstance(g, dict) else str(g).lower()
        for g in preferred
    ]
    base = 0.5
    if song_genre and song_genre in preferred_names:
        base = 0.8
    if isinstance(success_rate, (int, float)):
        base = (base + min(1.0, max(0.0, success_rate))) / 2
    return base


def _score_activity_alignment(song: Dict[str, Any], companion: Dict[str, Any]) -> float:
    activity_tags = {t.lower() for t in companion.get("activity_tags", [])}
    if not activity_tags:
        return 0.5
    song_tags = set(_tags_of(song))
    overlap = len(song_tags & activity_tags)
    if overlap == 0:
        return 0.35
    return min(1.0, 0.5 + overlap * 0.25)


def _score_conversation_relevance(
    song: Dict[str, Any], companion: Dict[str, Any], ctx: Dict[str, Any]
) -> float:
    gemini_tags = {str(t).lower() for t in ctx.get("recommended_tags", [])}
    need_terms = set(re.split(r"[_\s]+", companion.get("user_need", "").lower()))
    goal_terms = set(re.split(r"[_\s]+", companion.get("conversation_goal", "").lower()))
    song_tags = set(_tags_of(song))

    relevance = 0.4
    if gemini_tags and song_tags & gemini_tags:
        relevance = 0.9
    elif song_tags & (need_terms | goal_terms):
        relevance = 0.65
    return relevance


def _score_discovery_factor(song: Dict[str, Any], taste: Dict[str, Any], dna: Dict[str, Any]) -> float:
    known_genres = set()
    if isinstance(taste, dict):
        known_genres |= {g.lower() for g in taste.get("genre_affinity", {}).keys()}
    if isinstance(dna, dict):
        known_genres |= {g.lower() for g in dna.get("top_genres", [])}

    song_genre = str(song.get("genre") or song.get("genre_name") or "").lower()
    if not song_genre:
        return 0.5
    # Reward moderate novelty: unfamiliar genre still tagged relevant by
    # earlier stages (it reached candidate generation via mood/tag search),
    # so it's a *safe* discovery, not a random one.
    return 0.75 if song_genre not in known_genres else 0.4


def _compute_context_score(
    song: Dict[str, Any],
    mood: str,
    companion: Dict[str, Any],
    ctx: Dict[str, Any],
    taste: Dict[str, Any],
    dna: Dict[str, Any],
    mood_corr: Dict[str, Any],
) -> Tuple[float, Dict[str, float]]:
    breakdown = {
        "emotion_match": _score_emotion_match(song, mood, companion),
        "personal_preference": _score_personal_preference(song, taste),
        "historical_success": _score_historical_success(song, mood_corr),
        "current_activity": _score_activity_alignment(song, companion),
        "conversation_relevance": _score_conversation_relevance(song, companion, ctx),
        "discovery_factor": _score_discovery_factor(song, taste, dna),
    }
    total = sum(breakdown[k] * CONTEXT_WEIGHTS[k] for k in breakdown)
    return total, breakdown


_EXPLANATION_TEMPLATES = {
    "emotion_match": "it matches how you're feeling right now ({emotion})",
    "personal_preference": "you tend to enjoy {detail} music",
    "historical_success": "tracks like this have worked well for you when you're {emotion}",
    "current_activity": "it fits what you're doing ({activity})",
    "conversation_relevance": "it connects with what you were just talking about",
    "discovery_factor": "it's a bit outside your usual picks, worth a try",
}


def _generate_explanation(
    song: Dict[str, Any],
    breakdown: Dict[str, float],
    companion: Dict[str, Any],
    mood: str,
    taste: Dict[str, Any],
) -> str:
    """Produce a human-readable 'why this song' explanation grounded in
    the actual highest-weighted factors for this specific track — not a
    static template. Falls back gracefully if data is thin."""
    ranked_factors = sorted(breakdown.items(), key=lambda kv: kv[1], reverse=True)
    top_factors = [f for f, score in ranked_factors if score >= 0.6][:2]

    if not top_factors:
        return "Recommended based on a broad match with your current mood and listening history."

    reasons = []
    for factor in top_factors:
        template = _EXPLANATION_TEMPLATES[factor]
        detail = ""
        if factor == "personal_preference" and isinstance(taste, dict):
            top_genres = taste.get("favorite_genre_names", [])
            detail = top_genres[0] if top_genres else "this kind of"
        activity = ", ".join(companion.get("activity_tags", [])[:2]) or companion.get(
            "user_need", ""
        ).replace("_", " ")
        reasons.append(
            template.format(
                emotion=companion.get("emotional_state", mood),
                detail=detail,
                activity=activity,
            )
        )

    need = companion.get("user_need", "").replace("_", " ")
    prefix = f"Recommended because {'; and '.join(reasons)}"
    if need:
        prefix += f" — aligned with your need for {need}."
    else:
        prefix += "."
    return prefix


def _apply_context_weighting(
    scored: List[Dict[str, Any]],
    mood: str,
    companion: Dict[str, Any],
    ctx: Dict[str, Any],
    taste: Dict[str, Any],
    dna: Dict[str, Any],
    mood_corr: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Blend the ranking engine's base score with the new context score,
    attach an explanation, then re-sort. Non-destructive: every original
    field on the scored song dict is preserved."""
    enriched = []
    for song in scored:
        base_score = float(song.get("score", song.get("rank_score", 0.5)) or 0.5)
        context_score, breakdown = _compute_context_score(
            song, mood, companion, ctx, taste, dna, mood_corr
        )
        final_score = (base_score * BASE_SCORE_WEIGHT) + (context_score * CONTEXT_SCORE_WEIGHT)

        song = dict(song)
        song["context_score"] = round(context_score, 3)
        song["context_breakdown"] = {k: round(v, 3) for k, v in breakdown.items()}
        song["final_score"] = round(final_score, 3)
        song["why"] = _generate_explanation(song, breakdown, companion, mood, taste)
        enriched.append(song)

    enriched.sort(key=lambda s: s["final_score"], reverse=True)
    return enriched


def _build_support_message(companion: Dict[str, Any]) -> str:
    goal = companion.get("conversation_goal", "emotional_support")
    need = companion.get("user_need", "").replace("_", " ")
    if goal == "emotional_support" and need:
        return (
            f"It sounds like what you need right now is {need}. "
            "I'm here to listen — music can wait until you want it."
        )
    return "I'm here to listen. Let me know if you'd like some music at any point."


# ─────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────

async def run_recommendation_pipeline(
    user_id: str,
    mood: str = "calm",
    limit: int = 10,
    analysis_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Full ML recommendation pipeline — UNIFIED SIGNATURE (unchanged).

    Works for both:
    - Chat route (passes full analysis_context from Gemini, including
      companion context: user_need, conversation_goal, emotional_state,
      should_recommend_music)
    - Music route (passes just mood and limit — companion context is
      inferred with neutral defaults / rule fallback)

    Steps:
    0. Derive companion context (situation → emotion → intent →
       conversation goal). If music isn't appropriate right now, short
       circuit with emotional-support output and no forced songs.
    1. Load all user context in parallel (taste, DNA, mood correlation,
       chat interests) — historical behavior layer.
    2. Determine smart search tags (learned > static).
    3. Fetch candidates from multiple music routes.
    4. Score every candidate using the existing 7-dimension engine.
    5. Apply the new context-weighting layer on top (emotion match,
       personal preference, historical success, current activity,
       conversation relevance, discovery factor) and generate a
       per-track "why" explanation.
    6. Apply diversity injection.
    7. Return ranked, explained results.
    """
    ctx = analysis_context or {}

    # Override mood from context if provided
    mood = ctx.get("mood", mood) or "calm"

    # Step 0: Companion context — situation → emotion → intent → goal
    companion_context = _derive_companion_context(ctx, mood)

    if not companion_context.get("should_recommend_music", True):
        logger.info(
            "Pipeline: user=%s — music not appropriate right now (goal=%s, need=%s)",
            user_id, companion_context.get("conversation_goal"), companion_context.get("user_need"),
        )
        return {
            "songs": [],
            "mood": mood,
            "merged_tags": [],
            "avoided_genres": [],
            "context_summary": "",
            "dna_summary": {},
            "total_candidates": 0,
            "ranked_count": 0,
            "companion_context": companion_context,
            "support_message": _build_support_message(companion_context),
            "optional_suggestions_available": True,
        }

    # Step 1: Load all user context in parallel (historical behavior)
    taste_task = get_taste_profile(user_id)
    dna_task = get_music_dna(user_id)
    corr_task = get_mood_genre_correlation(user_id, mood)
    chat_task = analyze_chat_interests(user_id)

    results = await asyncio.gather(
        taste_task, dna_task, corr_task, chat_task,
        return_exceptions=True,
    )

    taste = results[0] if not isinstance(results[0], Exception) else {}
    dna = results[1] if not isinstance(results[1], Exception) else {}
    mood_corr = results[2] if not isinstance(results[2], Exception) else {}
    chat_interests = results[3] if not isinstance(results[3], Exception) else {}

    for i, res in enumerate(results):
        if isinstance(res, Exception):
            logger.warning("Context load [%d] failed: %s", i, res)

    # Step 2: Smart tag selection (learned > static fallback)
    static_tags = MOOD_TO_SAAVN_TAGS.get(mood.lower(), DEFAULT_TAGS)
    smart_tags = await get_preferred_tags_for_mood(user_id, mood, static_tags)

    # Merge with Gemini analysis tags and companion activity tags
    gemini_tags = ctx.get("recommended_tags", [])
    activity_tags = companion_context.get("activity_tags", [])
    merged_tags = list(dict.fromkeys(activity_tags + gemini_tags + smart_tags))[:5]

    # Extract context signals
    artist = (ctx.get("artist") or "").strip()
    search_query = (ctx.get("search_query") or "").strip()
    genre = (ctx.get("genre") or "").strip()
    language = (ctx.get("language") or "").strip()

    # Add genre to tags if explicit
    if genre and genre.lower() not in [t.lower() for t in merged_tags]:
        merged_tags.insert(0, genre)

    avoided = (
        mood_corr.get("avoided_genres", [])
        if isinstance(mood_corr, dict)
        else []
    )

    # Step 3: Multi-source candidate generation
    # Independent sources run concurrently — the old sequential chain paid
    # full upstream latency once per source (up to ~4x SAAVN_TIMEOUT worst
    # case); gathered together, the wait is roughly the slowest single call.
    # Over-fetch is harmless: dedup by track id follows below.
    fetch_limit = min(limit * 4, 60)
    candidates: List[Dict] = []

    fetch_tasks: List[Tuple[str, Any]] = []
    if artist:
        fetch_tasks.append(("artist", search_by_artist(artist, limit=fetch_limit // 3)))
    if search_query:
        fetch_tasks.append(("query", search_tracks(query=search_query, limit=fetch_limit // 2)))
    fetch_tasks.append(
        ("mood", get_recommendations_by_mood(mood=mood, tags=merged_tags, limit=fetch_limit))
    )
    if isinstance(taste, dict):
        for g in list(taste.get("genre_affinity", {}).keys())[:2]:
            fetch_tasks.append((f"genre:{g}", get_genre_tracks(g, limit=8)))

    batch_results = await asyncio.gather(
        *(coro for _, coro in fetch_tasks),
        return_exceptions=True,
    )
    for (source_name, _), res in zip(fetch_tasks, batch_results):
        if isinstance(res, BaseException):
            logger.warning("Candidate source '%s' failed: %s", source_name, res)
            continue
        if res:
            candidates.extend(res)

    # Source 3: Language + genre combo search (only when batch came back empty)
    if not candidates and language and genre:
        combo = await search_tracks(
            query=f"{language} {genre}", limit=fetch_limit // 2
        )
        candidates.extend(combo)

    # Source 6: Popular tracks fallback (absolute last resort)
    if not candidates:
        candidates = await get_popular_tracks(limit=fetch_limit)

    # Deduplicate by track ID
    seen = set()
    unique_candidates = []
    for c in candidates:
        cid = c.get("id")
        if cid and cid not in seen:
            seen.add(cid)
            unique_candidates.append(c)

    logger.info(
        "Pipeline: user=%s mood=%s need=%s candidates=%d (from %d raw)",
        user_id, mood, companion_context.get("user_need"),
        len(unique_candidates), len(candidates),
    )

    # Step 4: Score every candidate using the existing 7-dimension engine
    scored = await score_candidates(
        user_id=user_id,
        candidates=unique_candidates,
        mood=mood,
        taste_profile=taste if isinstance(taste, dict) else {},
        dna=dna if isinstance(dna, dict) else {},
        mood_correlation=mood_corr if isinstance(mood_corr, dict) else {},
        chat_interests=chat_interests if isinstance(chat_interests, dict) else {},
        analysis_context=ctx,
    )

    # Step 5: Context-weighting layer + explanations (new)
    contextualized = _apply_context_weighting(
        scored,
        mood=mood,
        companion=companion_context,
        ctx=ctx,
        taste=taste if isinstance(taste, dict) else {},
        dna=dna if isinstance(dna, dict) else {},
        mood_corr=mood_corr if isinstance(mood_corr, dict) else {},
    )

    # Step 6: Diversity injection (existing)
    final_songs = inject_diversity(contextualized, limit)

    # Step 7: Build context summary for transparency
    context_summary = _build_context_summary(taste, dna, mood_corr, mood, companion_context)

    return {
        "songs": final_songs,
        "mood": mood,
        "merged_tags": merged_tags,
        "avoided_genres": avoided,
        "context_summary": context_summary,
        "dna_summary": _dna_summary(dna),
        "total_candidates": len(unique_candidates),
        "ranked_count": len(scored),
        "companion_context": companion_context,
    }


def _build_context_summary(
    taste: Dict,
    dna: Dict,
    mood_corr: Dict,
    mood: str,
    companion_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a human-readable summary of the personalization context used."""
    parts = []

    if companion_context:
        need = companion_context.get("user_need", "").replace("_", " ")
        if need and need != "general enjoyment":
            parts.append(f"detected need: {need}")

    dominant = dna.get("dominant_trait") if isinstance(dna, dict) else None
    if dominant and dominant != "Discovering":
        parts.append(f"User profile: {dominant}")

    if isinstance(taste, dict):
        top_genres = taste.get("favorite_genre_names", [])[:2]
        if top_genres:
            parts.append(f"favors {', '.join(top_genres)} music")

        top_artists = taste.get("favorite_artist_names", [])[:2]
        if top_artists:
            parts.append(f"enjoys {', '.join(top_artists)}")

    if isinstance(mood_corr, dict):
        preferred = mood_corr.get("preferred_genres", [])[:2]
        if preferred:
            genre_names = [
                g["name"] if isinstance(g, dict) else g for g in preferred
            ]
            parts.append(f"when {mood} prefers {', '.join(genre_names)}")

    return ". ".join(parts) + "." if parts else ""


def _dna_summary(dna: Dict) -> Dict[str, Any]:
    """Extract a concise DNA summary for the API response."""
    if not isinstance(dna, dict):
        return {}
    return {
        "dominant_trait": dna.get("dominant_trait", "Discovering"),
        "dominant_score": dna.get("dominant_score", 0),
        "top_genres": dna.get("top_genres", [])[:3],
        "top_artists": dna.get("top_artists", [])[:3],
        "dna_display": dna.get("dna_display", [])[:4],
    }
