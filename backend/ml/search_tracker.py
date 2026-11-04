"""
LyriBotix – Search Tracker

Records search queries and extracts learning signals.
Search intent is a strong preference signal — users search for what they want.

Stored in `search_history` MongoDB collection. Entries are pruned to the
most recent MAX_SEARCH_HISTORY per user so the collection and the ML
pipeline that reads it stay bounded.
"""

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app import database
from app.utils.helpers import new_id

logger = logging.getLogger("lyribotix.ml.search")

MAX_SEARCH_HISTORY = 300


def _get_db():
    return database.db


async def record_search(
    user_id: str,
    query: str,
    result_count: int = 0,
) -> Optional[Dict[str, Any]]:
    """Record a search query for preference learning."""
    db = _get_db()
    if db is None or not query or not query.strip():
        return None

    doc = {
        "_id": new_id(),
        "user_id": user_id,
        "query": query.strip().lower(),
        "result_count": result_count,
        "timestamp": datetime.now(timezone.utc),
    }

    try:
        # Bounded insert: keeps only the newest MAX_SEARCH_HISTORY entries
        # per user (same $slice pattern the taste-profile log uses), so
        # search_history growth is capped instead of growing forever.
        await db.search_history.update_one(
            {"user_id": user_id},
            {
                "$push": {
                    "entries": {
                        "$each": [
                            {
                                "query": query.strip().lower(),
                                "result_count": result_count,
                                "timestamp": doc["timestamp"],
                            }
                        ],
                        "$slice": -MAX_SEARCH_HISTORY,
                        "$sort": {"timestamp": 1},
                    }
                },
                "$setOnInsert": {
                    "user_id": user_id,
                    "created_at": doc["timestamp"],
                },
            },
            upsert=True,
        )
        logger.debug("Search recorded: user=%s query=%s", user_id, query[:30])
    except Exception as exc:
        logger.error("Failed to record search: %s", exc)
        return None

    return doc


async def get_search_patterns(
    user_id: str,
    limit: int = 100,
) -> Dict[str, Any]:
    """
    Analyze search history for preference signals.

    Returns:
        - top_search_terms: Most frequently searched words (min 2 occurrences)
        - recent_queries: Last 10 search queries
        - total_searches: Total number of searches
        - has_data: Whether enough data exists for learning
    """
    db = _get_db()
    if db is None:
        return {"has_data": False}

    doc = await db.search_history.find_one({"user_id": user_id})
    searches = (doc or {}).get("entries", [])

    if not searches:
        return {"has_data": False, "total_searches": 0}

    # Most recent first (entries are stored ascending by timestamp).
    searches = list(reversed(searches))[:limit]

    # Extract significant words from queries (skip short words)
    query_words = Counter()
    for s in searches:
        for word in (s.get("query") or "").lower().split():
            word = word.strip()
            if len(word) > 2:
                query_words[word] += 1

    return {
        "has_data": len(searches) >= 3,
        "total_searches": len(searches),
        "top_search_terms": [
            {"term": t, "count": c}
            for t, c in query_words.most_common(15)
            if c >= 2
        ],
        "recent_queries": [s.get("query", "") for s in searches[:10]],
    }
