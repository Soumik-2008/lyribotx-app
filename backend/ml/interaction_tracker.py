"""
LyriBotix – Extended Interaction Tracker

Records detailed user interactions with completion rate, listen time,
and session data for ML learning.

After recording, automatically triggers:
  1. Preference trainer (temporal decay learning)
  2. Mood correlation update (if mood context present)
  3. Music DNA rebuild (periodic, every 10th interaction)
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app import database
from app.utils.helpers import new_id
from ml.background import spawn

logger = logging.getLogger("lyribotix.ml.tracker")


# ── Event Weights ─────────────────────────────────────────────────────────────

EXTENDED_EVENT_WEIGHTS = {
    "song_played":                +3,
    "song_completed":             +8,
    "song_liked":                 +10,
    "song_disliked":              -12,
    "song_skipped":               -5,
    "early_skip":                 -8,
    "song_added_to_playlist":     +12,
    "song_removed_from_playlist": -4,
    "search_performed":           +3,
    "mood_detected":              +1,
}

COMPLETION_THRESHOLDS = {
    "full": 0.80,  # ≥80% = completed
    "skip": 0.15,  # ≤15% = early skip
}


def _get_db():
    return database.db


async def record_extended_interaction(
    user_id: str,
    event_type: str,
    song_id: Optional[str] = None,
    song_title: Optional[str] = None,
    artist: Optional[str] = None,
    genre: Optional[str] = None,
    mood: Optional[str] = None,
    completion_rate: Optional[float] = None,
    listen_time_seconds: Optional[int] = None,
    session_id: Optional[str] = None,
    search_query: Optional[str] = None,
    tags: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Record a detailed user interaction for ML learning.

    - completion_rate: 0.0 to 1.0 (fraction of song heard)
    - listen_time_seconds: actual seconds listened
    - session_id: groups events in the same listening session

    After recording, triggers ML learning pipeline:
    - Preference trainer with temporal decay
    - Mood correlation update
    - Periodic DNA rebuild
    """
    db = _get_db()
    if db is None:
        return None

    # Determine effective event type based on completion rate
    effective_event = event_type
    if completion_rate is not None and event_type == "song_played":
        if completion_rate >= COMPLETION_THRESHOLDS["full"]:
            effective_event = "song_completed"
        elif completion_rate <= COMPLETION_THRESHOLDS["skip"]:
            effective_event = "early_skip"

    weight = EXTENDED_EVENT_WEIGHTS.get(effective_event, 0)

    # Boost weight for completion-rate evidence
    if completion_rate is not None:
        if completion_rate >= COMPLETION_THRESHOLDS["full"]:
            weight = max(weight, EXTENDED_EVENT_WEIGHTS["song_completed"])
        elif completion_rate <= COMPLETION_THRESHOLDS["skip"]:
            weight = min(weight, EXTENDED_EVENT_WEIGHTS["early_skip"])

    doc = {
        "_id": new_id(),
        "user_id": user_id,
        "event_type": event_type,
        "effective_event": effective_event,
        "song_id": song_id,
        "song_title": song_title,
        "artist": artist,
        "genre": genre,
        "mood": mood,
        "weight": weight,
        "completion_rate": completion_rate,
        "listen_time_seconds": listen_time_seconds,
        "session_id": session_id,
        "search_query": search_query,
        "tags": tags or [],
        "extra": extra or {},
        "timestamp": datetime.now(timezone.utc),
    }

    try:
        await db.user_interactions_extended.insert_one(doc)
        logger.debug(
            "Tracked [%s→%s] for user=%s song=%s weight=%d",
            event_type, effective_event, user_id, song_id, weight,
        )
    except Exception as exc:
        logger.error("Failed to record extended interaction: %s", exc)
        return None

    # ── Trigger ML Learning Pipeline (non-blocking) ──────────────────────
    _trigger_ml_learning(
        user_id=user_id,
        effective_event=effective_event,
        genre=genre,
        artist=artist,
        tags=tags,
        mood=mood,
        completion_rate=completion_rate,
    )

    return doc


def _trigger_ml_learning(
    user_id: str,
    effective_event: str,
    genre: Optional[str],
    artist: Optional[str],
    tags: Optional[List[str]],
    mood: Optional[str],
    completion_rate: Optional[float],
) -> None:
    """Fire-and-forget ML learning tasks after an interaction is recorded.
    Uses the shared task registry so tasks can't be garbage-collected
    mid-flight and failures are logged with context instead of surfacing
    as untracked "Task exception was never retrieved" warnings."""
    # 1. Preference trainer (always)
    try:
        from ml.preference_trainer import train_from_interaction
        spawn(
            train_from_interaction(
                user_id=user_id,
                event_type=effective_event,
                genre=genre,
                artist=artist,
                tags=tags,
                mood=mood,
                context={"completion_rate": completion_rate} if completion_rate else None,
            ),
            name=f"train_interaction:{user_id}:{effective_event}",
        )
    except Exception as exc:
        logger.warning("Failed to trigger preference training: %s", exc)

    # 2. Mood correlation update (if mood present)
    if mood:
        try:
            from ml.mood_correlation_engine import update_correlation
            spawn(
                update_correlation(
                    user_id=user_id,
                    mood=mood,
                    genre=genre,
                    tags=tags,
                    event_type=effective_event,
                    artist=artist,
                ),
                name=f"mood_corr:{user_id}:{mood}",
            )
        except Exception as exc:
            logger.warning("Failed to trigger mood correlation: %s", exc)


async def record_session_end(
    user_id: str,
    session_id: str,
    session_duration_seconds: int,
    songs_played: int,
    dominant_mood: Optional[str] = None,
) -> None:
    """Record session-level statistics for long-term preference learning."""
    db = _get_db()
    if db is None:
        return

    doc = {
        "_id": new_id(),
        "user_id": user_id,
        "session_id": session_id,
        "session_duration_seconds": session_duration_seconds,
        "songs_played": songs_played,
        "dominant_mood": dominant_mood,
        "timestamp": datetime.now(timezone.utc),
    }

    try:
        await db.user_sessions.insert_one(doc)
    except Exception as exc:
        logger.error("Failed to record session end: %s", exc)


async def get_listening_stats(user_id: str) -> Dict[str, Any]:
    """Get aggregated listening statistics for a user."""
    db = _get_db()
    if db is None:
        return {}

    # Bounded query instead of .to_list(None)
    interactions = await db.user_interactions_extended.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).to_list(length=1000)

    if not interactions:
        return {
            "total_plays": 0,
            "total_completions": 0,
            "total_skips": 0,
            "average_completion_rate": 0.0,
            "total_listen_time_minutes": 0,
        }

    plays = [i for i in interactions if i.get("event_type") == "song_played"]
    completions = [i for i in interactions if i.get("effective_event") == "song_completed"]
    skips = [i for i in interactions if i.get("event_type") == "song_skipped"]

    completion_rates = [
        i["completion_rate"]
        for i in plays
        if i.get("completion_rate") is not None
    ]
    avg_completion = (
        sum(completion_rates) / len(completion_rates)
        if completion_rates else 0.0
    )

    listen_times = [
        i["listen_time_seconds"]
        for i in interactions
        if i.get("listen_time_seconds") is not None
    ]
    total_seconds = sum(listen_times)

    return {
        "total_plays": len(plays),
        "total_completions": len(completions),
        "total_skips": len(skips),
        "average_completion_rate": round(avg_completion, 3),
        "total_listen_time_minutes": round(total_seconds / 60, 1),
    }
