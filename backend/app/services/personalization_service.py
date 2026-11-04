"""
LyriBotix - Personalization Service (Slim)
Handles interaction recording and profile read.
Ranking and preference training are delegated to the ML pipeline.
"""
import logging
from datetime import datetime, timezone
from typing import Optional

from app import database
from app.utils.helpers import new_id
from ml.background import spawn

logger = logging.getLogger("lyribotix.personalization")


def _get_db():
    return database.db


async def _safe_train_from_interaction(**kwargs) -> None:
    """
    Wraps train_from_interaction so a failure inside the fire-and-forget
    asyncio.create_task() is actually logged instead of becoming an
    untracked "Task exception was never retrieved" warning (the previous
    try/except only guarded task *creation*, not what happens inside it).
    """
    try:
        from ml.preference_trainer import train_from_interaction
        await train_from_interaction(**kwargs)
    except Exception:
        logger.warning(
            "Background ML training failed for user %s (event=%s)",
            kwargs.get("user_id"), kwargs.get("event_type"), exc_info=True,
        )


async def record_interaction(
    user_id: str,
    event_type: str,
    song_id: Optional[str] = None,
    song_title: Optional[str] = None,
    artist: Optional[str] = None,
    genre: Optional[str] = None,
    mood: Optional[str] = None,
):
    """
    Record a user interaction and trigger ML learning.
    This is the single entry point for all basic interaction tracking.
    """
    db = _get_db()
    if db is None:
        return None
    doc = {
        "_id": new_id(),
        "user_id": user_id,
        "event_type": event_type,
        "song_id": song_id,
        "song_title": song_title,
        "artist": artist,
        "genre": genre,
        "mood": mood,
        "timestamp": datetime.now(timezone.utc),
    }
    await db.user_interactions.insert_one(doc)

    # Trigger ML learning pipeline (non-blocking). Failures inside the task
    # are logged by _safe_train_from_interaction rather than swallowed.
    spawn(
        _safe_train_from_interaction(
            user_id=user_id,
            event_type=event_type,
            genre=genre,
            artist=artist,
            tags=[],
            mood=mood,
        ),
        name=f"train_interaction:{user_id}:{event_type}",
    )
    return doc


async def get_user_profile_summary(user_id: str):
    """Read-only profile summary for the /profile/music endpoint."""
    from ml.preference_trainer import get_taste_profile

    db = _get_db()
    if db is None:
        return {}

    # Get ML taste profile
    taste = await get_taste_profile(user_id)

    # Calculate Top Moods by aggregating mood history
    mood_docs = await db.mood_history.find({"user_id": user_id}).to_list(length=100)
    mood_scores = {}
    for md in mood_docs:
        mood = md.get("mood")
        if mood and mood != "calm":  # Ignore default fallback if possible
            mood_scores[mood] = mood_scores.get(mood, 0) + 1

    # If empty because everything was calm, just include calm
    if not mood_scores and any(md.get("mood") == "calm" for md in mood_docs):
        mood_scores["calm"] = 1

    top_moods = [m for m, s in sorted(mood_scores.items(), key=lambda x: x[1], reverse=True)]

    # Map the modern ML pipeline outputs to the legacy UI schema
    return {
        "favorite_moods": top_moods,
        "favorite_genres": taste.get("favorite_genre_names", []),
        "favorite_artists": taste.get("favorite_artist_names", []),
        "message": "LyriBotix AI is actively learning your profile.",
    }
