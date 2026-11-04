"""
LyriBotix – MongoDB Connection, Index Setup & Query Utilities

Connects to MongoDB Atlas via motor (async). Called during FastAPI startup.
All collection indexes are created here to ensure query performance.
"""

import logging
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient

from app.config import get_settings

logger = logging.getLogger("lyribotix.database")
settings = get_settings()

client: Optional[AsyncIOMotorClient] = None
db = None

# ── Bounded Query Defaults ────────────────────────────────────────────────────
MAX_QUERY_LIMIT = 1000


async def connect_db():
    global client, db
    logger.info("Connecting to MongoDB…")
    try:
        client = AsyncIOMotorClient(settings.MONGODB_URI, serverSelectionTimeoutMS=5000)
        db = client[settings.DB_NAME]

        # Verify connection
        await client.admin.command("ping")
        logger.info("MongoDB connected ✓")

        # ── Indexes ──────────────────────────────────────────────────────────────
        # Users
        await db.users.create_index("email", unique=True)

        # Chat history: filter by user, ordered by time
        await db.chat_history.create_index([("user_id", 1), ("created_at", -1)])

        # Mood history: filter by user + time range
        await db.mood_history.create_index([("user_id", 1), ("created_at", -1)])

        # Playlists: filter by user
        await db.playlists.create_index("user_id")

        # Interactions (basic): filter by user, ordered by time
        await db.user_interactions.create_index([("user_id", 1), ("timestamp", -1)])
        # Interactions (basic): filter by user + event type for aggregations
        await db.user_interactions.create_index([("user_id", 1), ("event_type", 1)])

        # Recommendation logs
        await db.recommendation_logs.create_index([("user_id", 1), ("timestamp", -1)])

        # Music profile: unique per user
        await db.user_music_profile.create_index("user_id", unique=True)

        # ── NEW Indexes (ML pipeline) ────────────────────────────────────────────
        # Extended interactions: time-ordered per user
        await db.user_interactions_extended.create_index(
            [("user_id", 1), ("timestamp", -1)]
        )
        # Extended interactions: song lookup per user
        await db.user_interactions_extended.create_index(
            [("user_id", 1), ("song_id", 1)]
        )

        # User Taste Profile: unique per user
        await db.user_taste_profile.create_index("user_id", unique=True)

        # Preference matrix: unique per user
        await db.user_preference_matrix.create_index("user_id", unique=True)

        # Mood-music correlations: unique per user+mood
        await db.mood_music_correlations.create_index(
            [("user_id", 1), ("mood", 1)], unique=True
        )

        # Music DNA: unique per user
        await db.music_dna.create_index("user_id", unique=True)

        # User sessions: time-ordered per user
        await db.user_sessions.create_index([("user_id", 1), ("timestamp", -1)])

        # Search history: time-ordered per user
        await db.search_history.create_index([("user_id", 1), ("timestamp", -1)])

        logger.info("Database indexes created ✓ (%d collections indexed)", 12)
    except Exception as exc:
        logger.error(
            "Could not connect to MongoDB Atlas (%s). Please check your MONGODB_URI in backend/.env or your network connection.",
            exc,
        )


async def close_db():
    global client
    if client:
        client.close()
        logger.info("MongoDB connection closed.")


async def get_db():
    if db is None:
        raise RuntimeError("Database not connected. Check MongoDB connection.")
    return db


# ── Bounded Query Utilities ──────────────────────────────────────────────────

async def bounded_find(
    collection,
    query: Dict[str, Any],
    sort: Optional[List[tuple]] = None,
    limit: int = MAX_QUERY_LIMIT,
    projection: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Safe alternative to `.to_list(None)` that prevents unbounded memory usage.
    All ML pipeline queries should use this instead of raw `.to_list(None)`.
    """
    cursor = collection.find(query, projection)
    if sort:
        cursor = cursor.sort(sort)
    return await cursor.to_list(length=min(limit, MAX_QUERY_LIMIT))
