"""
LyriBotix – Adaptive Preference Trainer (v3 — Bayesian + TF-IDF + Conversation Learning)

Production-grade preference learning engine that uses real ML algorithms:

╔══════════════════════════════════════════════════════════════════════╗
║  ALGORITHM: Bayesian Beta-Binomial Preference Learning               ║
║                                                                      ║
║  For each genre/artist/tag, we maintain:                             ║
║    α (successes) — weighted count of positive signals                ║
║    β (failures)  — weighted count of negative signals                ║
║                                                                      ║
║  The posterior affinity estimate is:                                 ║
║    P(like | data) = (α₀ + α) / (α₀ + β₀ + α + β)                     ║
║                                                                      ║
║  This provides:                                                      ║
║    ✓ Principled uncertainty handling (new genres start at 0.5)       ║ 
║    ✓ Automatic regularization (prior prevents overfitting)           ║
║    ✓ Confidence-aware ranking (Wilson score for items with few obs)  ║
║    ✓ Exploration via Thompson Sampling (draw from posterior)         ║
║                                                                      ║
║  Temporal decay is applied via exponential weighting:                ║
║    w(t) = base_weight × 0.5^(age_days / half_life)                   ║
║                                                                      ║
║  TF-IDF extracts meaningful preference signals from chat/search      ║
║  that would be missed by simple keyword counting.                    ║
║                                                                      ║
║  NEW — Conversation / Interaction-Style Learning (v3)                ║
║  The same Bayesian + decay machinery is reused (not duplicated) to   ║
║  learn how the user likes to be talked to, not just what music they  ║
║  like:                                                                ║
║    • response_style   (e.g. "concise_supportive", "detailed")        ║
║    • topic            (repeated conversation subjects)               ║
║    • emotion          (observed emotional patterns, descriptive —    ║
║                        never scored as good/bad, only surfaced)      ║
║  All of it is derived strictly from logged interaction events. No    ║
║  synthetic/fake profile data is ever generated.                      ║
╚══════════════════════════════════════════════════════════════════════╝

Stores in `user_taste_profile` MongoDB collection.
"""

import asyncio
import logging
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from app import database
from ml.learning_engine import (
    BAYESIAN,
    compute_tfidf,
    cosine_similarity,
    sigmoid_normalize,
    shannon_entropy,
    ewma,
    detect_trend,
    wilson_score_lower_bound,
)

logger = logging.getLogger("lyribotix.ml.trainer")

# ── Configuration ─────────────────────────────────────────────────────────────

DECAY_HALF_LIFE_DAYS = 30  # Signal strength halves every 30 days

INTERACTION_SIGNALS = {
    # event_type: (base_weight, is_positive)
    "song_liked":                 (10.0, True),
    "song_completed":             (7.0,  True),
    "song_added_to_playlist":     (12.0, True),
    "song_played":                (2.0,  True),
    "artist_selected":            (4.0,  True),
    "genre_selected":             (4.0,  True),
    "search_performed":           (3.0,  True),
    "chat_interest":              (5.0,  True),
    "mood_detected":              (1.5,  True),
    "playlist_opened":            (1.0,  True),
    "song_skipped":               (-5.0, False),
    "song_disliked":              (-12.0, False),
    "early_skip":                 (-8.0, False),
    "song_removed_from_playlist": (-4.0, False),

    # ── Conversation / Human-Interaction Signals (NEW) ───────────────────
    # These reuse the exact same Bayesian Beta-Binomial + temporal decay
    # pipeline as the music signals above — no separate algorithm needed.
    "conversation_positive":       (6.0,  True),   # user continued chat / reacted well
    "conversation_helpful":        (9.0,  True),   # user accepted advice/suggestion
    "conversation_topic_interest": (4.0,  True),   # user re-engaged with a topic
    "conversation_style_preference": (5.0, True),  # explicit positive style reaction
    "conversation_negative":       (-6.0, False),  # user disengaged / short-circuited chat
    "conversation_unhelpful":      (-9.0, False),  # advice/suggestion rejected
    "conversation_style_rejected": (-5.0, False),  # explicit negative style reaction
}

MAX_LOG_SIZE = 500

# Coalesced background recompute: while one Bayesian recompute for a user is
# already queued/running, further triggers collapse into a single pending
# rerun instead of stacking dozens of duplicate O(n) recomputes (the old
# fire-and-forget create_task path also leaked strong references and turned
# exceptions into untracked "Task exception was never retrieved" noise).
_pending_recompute: "Set[str]" = set()
_pending_lock = asyncio.Lock()


def _get_db():
    return database.db


def _schedule_recompute(user_id: str) -> None:
    """Schedule exactly one coalesced background recompute per user."""
    async def _run():
        try:
            await _recompute_bayesian_affinities(user_id)
        except Exception:
            logger.warning(
                "Bayesian recompute failed for user %s", user_id, exc_info=True
            )
        finally:
            async with _pending_lock:
                _pending_recompute.discard(user_id)

    async def _worker():
        async with _pending_lock:
            already = user_id in _pending_recompute
            if not already:
                _pending_recompute.add(user_id)
        if not already:
            asyncio.create_task(_run())

    asyncio.create_task(_worker())


# ══════════════════════════════════════════════════════════════════════════════
#  Core Training Function
# ══════════════════════════════════════════════════════════════════════════════

async def train_from_interaction(
    user_id: str,
    event_type: str,
    genre: Optional[str] = None,
    artist: Optional[str] = None,
    tags: Optional[List[str]] = None,
    mood: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    topic: Optional[str] = None,
    response_style: Optional[str] = None,
    emotion: Optional[str] = None,
) -> None:
    """
    Core training entry point. Called after every interaction.

    Pipeline:
    1. Compute context-adjusted weight
    2. Append to bounded interaction log
    3. Recompute Bayesian affinity posteriors (music AND conversation)
    4. Extract TF-IDF signals from recent chat/search

    New optional params (all default None — fully backward compatible with
    existing call sites that only pass music-related arguments):
        topic:          the conversation subject being discussed
                        (e.g. "breakup advice", "career change")
        response_style: the style of reply given to the user
                        (e.g. "concise_supportive", "detailed") — paired
                        with a "conversation_*" event_type to learn whether
                        the user responded well to that style
        emotion:        an observed emotional tone in the interaction
                        (e.g. "stressed", "excited") — tracked as a
                        descriptive pattern, never scored as good/bad
    """
    signal_info = INTERACTION_SIGNALS.get(event_type)
    if not signal_info:
        logger.debug("Unknown event type for training: %s", event_type)
        return

    base_weight, is_positive = signal_info
    effective_weight = base_weight

    # Context-aware weight adjustment
    if context:
        completion = context.get("completion_rate")
        if completion is not None and event_type in ("song_played", "song_liked"):
            # A like at 95% completion is worth more than at 10%
            effective_weight *= (0.3 + 0.7 * max(0, min(1, completion)))

        engagement = context.get("engagement_depth")
        if engagement is not None and event_type in (
            "conversation_positive", "conversation_helpful",
            "conversation_topic_interest",
        ):
            # Deeper engagement (longer reply, follow-up questions, etc.)
            # is a stronger signal than a one-word acknowledgment.
            effective_weight *= (0.5 + 0.5 * max(0, min(1, engagement)))

    db = _get_db()
    if db is None:
        return

    now = datetime.now(timezone.utc)

    log_entry = {
        "event": event_type,
        "genre": (genre or "").lower().strip() or None,
        "artist": (artist or "").lower().strip() or None,
        "tags": [t.lower().strip() for t in (tags or []) if t] or [],
        "mood": (mood or "").lower().strip() or None,
        "topic": (topic or "").lower().strip() or None,
        "response_style": (response_style or "").lower().strip() or None,
        "emotion": (emotion or "").lower().strip() or None,
        "weight": effective_weight,
        "is_positive": is_positive,
        "timestamp": now,
    }

    # Append to bounded interaction log (last N entries)
    try:
        await db.user_taste_profile.update_one(
            {"user_id": user_id},
            {
                "$push": {
                    "interaction_log": {
                        "$each": [log_entry],
                        "$slice": -MAX_LOG_SIZE,
                    }
                },
                "$set": {"updated_at": now},
                "$setOnInsert": {"user_id": user_id, "created_at": now},
            },
            upsert=True,
        )
    except Exception as exc:
        logger.error("Failed to append interaction log: %s", exc)
        return

    # Recompute Bayesian affinities (coalesced, non-blocking)
    _schedule_recompute(user_id)


# ══════════════════════════════════════════════════════════════════════════════
#  Bayesian Affinity Recomputation
# ══════════════════════════════════════════════════════════════════════════════

async def _recompute_bayesian_affinities(user_id: str) -> None:
    """
    Recompute all affinity scores using Bayesian Beta-Binomial model.

    For each genre/artist/tag, computes:
        α = Σ (positive_weight × temporal_decay)
        β = Σ (|negative_weight| × temporal_decay)
        score = E[Beta(α₀ + α, β₀ + β)] × 100
        confidence = 1 - normalized_std(Beta posterior)

    Also runs TF-IDF on recent chat messages and search queries
    to extract implicit preference signals.

    Also recomputes the conversation/human-interaction profile using the
    same Bayesian Beta-Binomial + temporal decay math:
        response_style  -> style_bayesian + conversation_profile.preferred_style
        topic           -> topic_bayesian + conversation_profile.common_topics
        emotion         -> emotional_patterns (descriptive, decay-weighted
                           frequency — not a like/dislike score)
    """
    db = _get_db()
    if db is None:
        return

    profile = await db.user_taste_profile.find_one({"user_id": user_id})
    if not profile:
        return

    log = profile.get("interaction_log", [])
    if not log:
        return

    now = datetime.now(timezone.utc)

    # Accumulators: (positive_sum, negative_sum) for each entity
    genre_signals: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    artist_signals: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    tag_signals: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    mood_genre_signals: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0.0])
    )

    # NEW — conversation/interaction accumulators (same shape as above)
    topic_signals: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    style_signals: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    # Emotional patterns are descriptive, not evaluative — we track decayed
    # frequency only, never a positive/negative "score".
    emotion_freq: Dict[str, float] = defaultdict(float)

    # Track raw temporal values for trend detection
    genre_timeline: Dict[str, List[float]] = defaultdict(list)

    for entry in log:
        # Temporal decay
        ts = entry.get("timestamp", now)
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                ts = now
        
        if getattr(ts, "tzinfo", None) is None:
            ts = ts.replace(tzinfo=timezone.utc)

        age_days = max(0, (now - ts).total_seconds() / 86400)
        decay = 0.5 ** (age_days / DECAY_HALF_LIFE_DAYS)

        raw_weight = entry.get("weight", 0)
        is_positive = entry.get("is_positive", raw_weight >= 0)
        decayed_weight = abs(raw_weight) * decay

        genre = entry.get("genre")
        artist = entry.get("artist")
        mood = entry.get("mood")
        tags = entry.get("tags", [])
        topic = entry.get("topic")
        response_style = entry.get("response_style")
        emotion = entry.get("emotion")

        # Accumulate Bayesian signals
        idx = 0 if is_positive else 1  # 0 = successes, 1 = failures

        if genre:
            genre_signals[genre][idx] += decayed_weight
            genre_timeline[genre].append(raw_weight * decay)
            if mood:
                mood_genre_signals[mood][genre][idx] += decayed_weight

        if artist:
            artist_signals[artist][idx] += decayed_weight

        for tag in tags:
            if tag:
                tag_signals[tag][idx] += decayed_weight * 0.7

        # NEW — conversation/interaction signals (same Bayesian pipeline)
        if topic:
            topic_signals[topic][idx] += decayed_weight

        if response_style:
            style_signals[response_style][idx] += decayed_weight

        if emotion:
            # Descriptive frequency only — emotions aren't "liked" or
            # "disliked", so every mention counts regardless of idx.
            emotion_freq[emotion] += decayed_weight

    # ── Compute Bayesian Posteriors ──────────────────────────────────────

    genre_bayesian = {}
    for genre, (s, f) in genre_signals.items():
        genre_bayesian[genre] = {
            "score": round(BAYESIAN.score(s, f), 2),
            "confidence": round(BAYESIAN.confidence(s, f), 3),
            "positive": round(s, 2),
            "negative": round(f, 2),
            "wilson_lower": round(
                wilson_score_lower_bound(int(s), int(s + f)) * 100, 2
            ),
            "trend": detect_trend(genre_timeline.get(genre, [])),
        }

    artist_bayesian = {}
    for artist, (s, f) in artist_signals.items():
        artist_bayesian[artist] = {
            "score": round(BAYESIAN.score(s, f), 2),
            "confidence": round(BAYESIAN.confidence(s, f), 3),
            "positive": round(s, 2),
            "negative": round(f, 2),
            "wilson_lower": round(
                wilson_score_lower_bound(int(s), int(s + f)) * 100, 2
            ),
        }

    tag_bayesian = {}
    for tag, (s, f) in tag_signals.items():
        tag_bayesian[tag] = {
            "score": round(BAYESIAN.score(s, f), 2),
            "confidence": round(BAYESIAN.confidence(s, f), 3),
        }

    mood_genre_affinity = {}
    for mood, genre_dict in mood_genre_signals.items():
        mood_genre_affinity[mood] = {}
        for genre, (s, f) in genre_dict.items():
            mood_genre_affinity[mood][genre] = round(BAYESIAN.score(s, f), 2)

    # ── NEW — Conversation / Human-Interaction Bayesian Posteriors ───────
    # Identical math to genre/artist/tag above: alpha/beta from decayed
    # weights, posterior score, confidence, and Wilson lower bound.

    topic_bayesian = {}
    for topic, (s, f) in topic_signals.items():
        topic_bayesian[topic] = {
            "score": round(BAYESIAN.score(s, f), 2),
            "confidence": round(BAYESIAN.confidence(s, f), 3),
            "positive": round(s, 2),
            "negative": round(f, 2),
            "wilson_lower": round(
                wilson_score_lower_bound(int(s), int(s + f)) * 100, 2
            ),
        }

    style_bayesian = {}
    for style, (s, f) in style_signals.items():
        style_bayesian[style] = {
            "score": round(BAYESIAN.score(s, f), 2),
            "confidence": round(BAYESIAN.confidence(s, f), 3),
            "positive": round(s, 2),
            "negative": round(f, 2),
            "wilson_lower": round(
                wilson_score_lower_bound(int(s), int(s + f)) * 100, 2
            ),
        }

    # Emotional patterns: decayed-frequency ranking, not a like/dislike
    # score. Purely descriptive of what's actually in the interaction log.
    total_emotion_weight = sum(emotion_freq.values())
    emotional_patterns = [
        {
            "emotion": emotion,
            "frequency": round(w / total_emotion_weight, 3) if total_emotion_weight else 0.0,
            "weight": round(w, 2),
        }
        for emotion, w in sorted(
            emotion_freq.items(), key=lambda x: x[1], reverse=True
        )
    ][:8]

    conversation_profile = _build_conversation_profile(
        style_bayesian, topic_bayesian, emotional_patterns
    )

    # ── TF-IDF from Chat & Search History ────────────────────────────────

    tfidf_interests = await _compute_tfidf_interests(db, user_id)

    # ── Compute Legacy-Compatible Flat Affinities ────────────────────────

    genre_affinity = {g: d["score"] - 50 for g, d in genre_bayesian.items()}
    artist_affinity = {a: d["score"] - 50 for a, d in artist_bayesian.items()}
    tag_affinity = {t: d["score"] - 50 for t, d in tag_bayesian.items()}

    # ── Genre Diversity Score ────────────────────────────────────────────

    genre_distribution = {
        g: d.get("positive", 0) for g, d in genre_bayesian.items()
        if d.get("positive", 0) > 0
    }
    genre_diversity = round(shannon_entropy(genre_distribution) * 100, 1)

    # ── Store Everything ─────────────────────────────────────────────────

    try:
        await db.user_taste_profile.update_one(
            {"user_id": user_id},
            {"$set": {
                # Bayesian posteriors (rich data)
                "genre_bayesian": genre_bayesian,
                "artist_bayesian": artist_bayesian,
                "tag_bayesian": tag_bayesian,
                "mood_genre_affinity": mood_genre_affinity,
                "tfidf_interests": tfidf_interests,
                "genre_diversity_score": genre_diversity,

                # Legacy-compatible flat affinities
                "genre_affinity": genre_affinity,
                "artist_affinity": artist_affinity,
                "tag_affinity": tag_affinity,

                # NEW — conversation / human-interaction learning
                "topic_bayesian": topic_bayesian,
                "style_bayesian": style_bayesian,
                "emotional_patterns": emotional_patterns,
                "conversation_profile": conversation_profile,

                "affinity_computed_at": now,
                # Existing field/value preserved for anything downstream
                # that keys off it (e.g. the recommendation engine).
                "algorithm": "bayesian_beta_binomial_v2",
                # New, additive version tag for the conversation pipeline.
                "conversation_algorithm": "bayesian_conversation_v1",
            }},
        )
        logger.debug(
            "Recomputed Bayesian affinities for user=%s: %d genres, %d artists, "
            "%d topics, %d styles",
            user_id, len(genre_bayesian), len(artist_bayesian),
            len(topic_bayesian), len(style_bayesian),
        )
    except Exception as exc:
        logger.error("Failed to store Bayesian affinities: %s", exc)


# Also expose for migration script
_recompute_affinities = _recompute_bayesian_affinities


def _build_conversation_profile(
    style_bayesian: Dict[str, Dict[str, Any]],
    topic_bayesian: Dict[str, Dict[str, Any]],
    emotional_patterns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build the `conversation_profile` summary purely from real, logged
    interaction data. If there isn't enough data yet, fields are left
    empty/zero rather than guessed — no fake profiles are ever created.

    Shape:
        {
            "preferred_style": str,        # "" if not yet confident
            "common_topics": List[str],    # [] if none observed
            "emotional_patterns": List[str],
            "confidence": float,           # 0.0 - 1.0
        }
    """
    # A style only counts as "preferred" once it has a clearly positive
    # posterior AND enough observations to trust it (confidence gate).
    confident_styles = [
        (name, d) for name, d in style_bayesian.items()
        if d.get("score", 0) > 50 and d.get("confidence", 0) > 0.15
    ]
    confident_styles.sort(key=lambda x: x[1].get("wilson_lower", 0), reverse=True)
    preferred_style = confident_styles[0][0] if confident_styles else ""
    style_confidence = confident_styles[0][1]["confidence"] if confident_styles else 0.0

    confident_topics = [
        (name, d) for name, d in topic_bayesian.items()
        if d.get("score", 0) > 50 and d.get("confidence", 0) > 0.1
    ]
    confident_topics.sort(key=lambda x: x[1].get("wilson_lower", 0), reverse=True)
    common_topics = [name for name, _ in confident_topics[:8]]
    topic_confidence = confident_topics[0][1]["confidence"] if confident_topics else 0.0

    # Overall confidence blends style + topic confidence. If we have
    # neither, confidence is honestly 0 rather than fabricated.
    if confident_styles or confident_topics:
        overall_confidence = round(
            (style_confidence * 0.6 + topic_confidence * 0.4), 3
        )
    else:
        overall_confidence = 0.0

    return {
        "preferred_style": preferred_style,
        "common_topics": common_topics,
        "emotional_patterns": [p["emotion"] for p in emotional_patterns],
        "confidence": overall_confidence,
    }


async def _compute_tfidf_interests(db, user_id: str) -> List[Dict[str, Any]]:
    """
    Run TF-IDF on the user's chat messages and search queries.

    Extracts the most distinctive terms — things this user talks about
    that are meaningful for preference signals.

    Example: if a user frequently says "lofi", "study", "ambient",
    TF-IDF will surface these as high-weight interest terms.
    """
    # Load chat messages
    chat_docs = await db.chat_history.find(
        {"user_id": user_id, "role": "user"}
    ).sort("created_at", -1).to_list(length=100)

    # Load search queries (bounded embedded-document format; supports the
    # legacy one-row-per-search shape transparently)
    search_profile_doc = await db.search_history.find_one({"user_id": user_id})
    if search_profile_doc and "entries" in search_profile_doc:
        search_entries = search_profile_doc.get("entries", [])[-50:]
    else:
        legacy_rows = await db.search_history.find(
            {"user_id": user_id}
        ).sort("timestamp", -1).to_list(length=50)
        search_entries = [
            {"query": row.get("query", "")} for row in legacy_rows if row.get("query")
        ]

    documents = []
    for doc in chat_docs:
        content = doc.get("content", "")
        if content:
            documents.append(content)

    for entry in search_entries:
        query = entry.get("query", "")
        if query:
            # Search queries are repeated 3x to boost their weight
            # (searching is a stronger signal than casual chat mention)
            documents.extend([query] * 3)

    if len(documents) < 3:
        return []

    tfidf_results = compute_tfidf(documents, top_n=15)

    return [
        {"term": term, "weight": round(score, 4), "rank": i + 1}
        for i, (term, score) in enumerate(tfidf_results)
        if score > 0.001
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  Read Functions
# ══════════════════════════════════════════════════════════════════════════════

async def get_taste_profile(user_id: str) -> Dict[str, Any]:
    """
    Retrieve the user's full taste profile with Bayesian affinities.
    """
    db = _get_db()
    if db is None:
        return _empty_profile(user_id)

    profile = await db.user_taste_profile.find_one({"user_id": user_id})
    if not profile:
        return _empty_profile(user_id)

    profile.pop("_id", None)
    profile.pop("interaction_log", None)  # Too large for API response

    # Compute derived summaries
    genre_bayes = profile.get("genre_bayesian", {})
    artist_bayes = profile.get("artist_bayesian", {})

    def top_by_wilson(d: dict, n: int = 8):
        """Rank by Wilson score lower bound — penalizes items with few observations."""
        items = [
            (k, v) for k, v in d.items()
            if isinstance(v, dict) and v.get("score", 0) > 50
        ]
        items.sort(key=lambda x: x[1].get("wilson_lower", 0), reverse=True)
        return items[:n]

    def disliked(d: dict, threshold: float = 35.0):
        return [
            k for k, v in d.items()
            if isinstance(v, dict) and v.get("score", 0) < threshold
            and v.get("confidence", 0) > 0.2
        ]

    profile["top_genres"] = [
        {
            "name": k,
            "score": v["score"],
            "confidence": v["confidence"],
            "trend": v.get("trend", "stable"),
        }
        for k, v in top_by_wilson(genre_bayes)
    ]

    profile["disliked_genres"] = disliked(genre_bayes)

    profile["top_artists"] = [
        {
            "name": k.replace("_", " ").title(),
            "score": v["score"],
            "confidence": v["confidence"],
        }
        for k, v in top_by_wilson(artist_bayes)
    ]

    profile["disliked_artists"] = [
        k.replace("_", " ").title() for k in disliked(artist_bayes)
    ]

    profile["favorite_genre_names"] = [
        k for k, _ in top_by_wilson(genre_bayes, 5)
    ]
    profile["favorite_artist_names"] = [
        k.replace("_", " ").title()
        for k, _ in top_by_wilson(artist_bayes, 5)
    ]

    profile["top_tags"] = [
        {"tag": k, "score": v["score"]}
        for k, v in sorted(
            profile.get("tag_bayesian", {}).items(),
            key=lambda x: x[1].get("score", 0) if isinstance(x[1], dict) else 0,
            reverse=True,
        )[:10]
        if isinstance(v, dict) and v.get("score", 0) > 50
    ]

    # ── NEW — Conversation / Human-Interaction Summaries ─────────────────
    style_bayes = profile.get("style_bayesian", {})
    topic_bayes = profile.get("topic_bayesian", {})

    profile["top_response_styles"] = [
        {"name": k, "score": v["score"], "confidence": v["confidence"]}
        for k, v in top_by_wilson(style_bayes)
    ]

    profile["top_conversation_topics"] = [
        {"name": k, "score": v["score"], "confidence": v["confidence"]}
        for k, v in top_by_wilson(topic_bayes)
    ]

    # conversation_profile is written by _recompute_bayesian_affinities;
    # if it hasn't run yet (no conversation data logged), default to the
    # honest empty shape rather than fabricating one.
    profile.setdefault("conversation_profile", {
        "preferred_style": "",
        "common_topics": [],
        "emotional_patterns": [],
        "confidence": 0,
    })
    profile.setdefault("emotional_patterns", [])

    return profile


async def get_preference_profile(user_id: str) -> Dict[str, Any]:
    """Legacy alias."""
    return await get_taste_profile(user_id)


def _empty_profile(user_id: str) -> Dict[str, Any]:
    return {
        "user_id": user_id,
        "genre_bayesian": {},
        "artist_bayesian": {},
        "tag_bayesian": {},
        "genre_affinity": {},
        "artist_affinity": {},
        "tag_affinity": {},
        "mood_genre_affinity": {},
        "tfidf_interests": [],
        "genre_diversity_score": 0,
        "top_genres": [],
        "disliked_genres": [],
        "top_artists": [],
        "disliked_artists": [],
        "top_tags": [],
        "favorite_genre_names": [],
        "favorite_artist_names": [],

        # NEW — conversation / human-interaction defaults (honest empties,
        # never fabricated placeholder data)
        "topic_bayesian": {},
        "style_bayesian": {},
        "emotional_patterns": [],
        "top_response_styles": [],
        "top_conversation_topics": [],
        "conversation_profile": {
            "preferred_style": "",
            "common_topics": [],
            "emotional_patterns": [],
            "confidence": 0,
        },

        "algorithm": "bayesian_beta_binomial_v2",
        "conversation_algorithm": "bayesian_conversation_v1",
        "message": "No preference data yet. Like, skip, and save songs to build your profile!",
    }