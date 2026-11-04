"""
LyriBotix – Chat Interest Analyzer (v2 — TF-IDF + Semantic Extraction)

Analyzes chat history to extract REAL user interests using TF-IDF.

╔══════════════════════════════════════════════════════════════════════╗
║  ALGORITHM: Hybrid Interest Extraction                               ║
║                                                                      ║
║  Layer 1 — TF-IDF (statistical, data-driven)                         ║
║    Extracts the most distinctive terms from user messages.           ║
║    A term that appears in this user's chats but is rare overall      ║
║    has HIGH TF-IDF → strong preference signal.                       ║
║                                                                      ║
║  Layer 2 — Domain Knowledge (structured extraction)                  ║
║    Matches TF-IDF terms + raw text against known domain entities:    ║
║    genres, activities, languages, artists.                           ║
║                                                                      ║
║  Layer 3 — Temporal Weighting                                        ║
║    Recent messages are weighted 2× more than older messages.         ║
║    Uses exponential decay on message age.                            ║
║                                                                      ║
║  Output feeds into the recommendation engine as real signals.        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List

from app import database
from ml.learning_engine import compute_tfidf, tokenize, ewma

logger = logging.getLogger("lyribotix.ml.chat_analyzer")

# ── Domain Knowledge Dictionaries ─────────────────────────────────────────────

GENRE_KEYWORDS = {
    "pop", "rock", "jazz", "lofi", "lo-fi", "ambient", "electronic",
    "classical", "hip hop", "hip-hop", "r&b", "rnb", "metal", "punk",
    "country", "blues", "soul", "folk", "indie", "acoustic", "piano",
    "orchestra", "edm", "house", "techno", "reggae", "latin",
    "bollywood", "k-pop", "kpop", "trap", "dubstep", "trance",
    "chillout", "meditation", "instrumental", "chill", "lounge",
    "bossanova", "funk", "gospel", "grunge", "alternative",
}

ACTIVITY_KEYWORDS = {
    "study": "studying", "studying": "studying", "studies": "studying",
    "work": "working", "working": "working", "office": "working",
    "workout": "workout", "gym": "workout", "exercise": "workout",
    "running": "workout", "jogging": "workout", "training": "workout",
    "drive": "driving", "driving": "driving", "road trip": "driving",
    "sleep": "sleeping", "sleeping": "sleeping", "bedtime": "sleeping",
    "relax": "relaxing", "relaxing": "relaxing", "unwind": "relaxing",
    "cook": "cooking", "cooking": "cooking",
    "code": "coding", "coding": "coding", "programming": "coding",
    "read": "reading", "reading": "reading",
    "meditat": "meditating", "meditation": "meditating", "yoga": "meditating",
    "party": "partying", "partying": "partying", "dance": "partying",
    "morning": "morning_routine", "wake up": "morning_routine",
    "night": "nighttime", "late night": "nighttime",
    "focus": "focusing", "concentrate": "focusing", "deep work": "focusing",
}

LANGUAGE_KEYWORDS = {
    "hindi": "hindi", "english": "english", "spanish": "spanish",
    "french": "french", "korean": "korean", "japanese": "japanese",
    "tamil": "tamil", "telugu": "telugu", "punjabi": "punjabi",
    "arabic": "arabic", "portuguese": "portuguese", "german": "german",
    "italian": "italian", "chinese": "chinese", "bengali": "bengali",
    "marathi": "marathi", "gujarati": "gujarati", "malayalam": "malayalam",
    "kannada": "kannada", "urdu": "urdu",
}


def _get_db():
    return database.db


async def analyze_chat_interests(user_id: str) -> Dict[str, Any]:
    """
    Full hybrid interest analysis from chat history.

    Returns TF-IDF extracted interests + domain-matched entities.
    """
    db = _get_db()
    if db is None:
        return {"has_data": False}

    # Load recent user messages
    user_messages = await db.chat_history.find(
        {"user_id": user_id, "role": "user"}
    ).sort("created_at", -1).to_list(length=100)

    if len(user_messages) < 3:
        return {"has_data": False, "total_messages_analyzed": len(user_messages)}

    # ── Layer 1: TF-IDF Statistical Extraction ───────────────────────────

    # Build document corpus from messages
    now = datetime.now(timezone.utc)
    raw_texts = []
    weighted_texts = []

    for msg in user_messages:
        text = msg.get("content", "")
        if not text:
            continue

        raw_texts.append(text)

        # Temporal weighting: recent messages are repeated to boost TF-IDF
        ts = msg.get("created_at")
        if isinstance(ts, datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = max(0, (now - ts).total_seconds() / 86400)
            recency_boost = max(1, int(3 * (0.5 ** (age_days / 14))))
        else:
            recency_boost = 1

        for _ in range(recency_boost):
            weighted_texts.append(text)

    # TF-IDF on temporally-weighted corpus
    tfidf_results = compute_tfidf(weighted_texts, top_n=20)

    # Classify TF-IDF terms by domain
    tfidf_genres = []
    tfidf_activities = []
    tfidf_general = []

    for term, score in tfidf_results:
        term_lower = term.lower()
        if term_lower in GENRE_KEYWORDS:
            tfidf_genres.append({"name": term_lower, "tfidf_score": round(score, 4)})
        elif term_lower in ACTIVITY_KEYWORDS:
            activity = ACTIVITY_KEYWORDS[term_lower]
            tfidf_activities.append({"name": activity, "tfidf_score": round(score, 4)})
        else:
            tfidf_general.append({"term": term, "tfidf_score": round(score, 4)})

    # ── Layer 2: Domain Entity Extraction (structured) ───────────────────

    genre_mentions = Counter()
    activity_mentions = Counter()
    language_mentions = Counter()

    for msg in user_messages:
        text = (msg.get("content") or "").lower()

        for genre in GENRE_KEYWORDS:
            if genre in text:
                genre_mentions[genre] += 1

        for keyword, activity in ACTIVITY_KEYWORDS.items():
            if keyword in text:
                activity_mentions[activity] += 1

        for keyword, language in LANGUAGE_KEYWORDS.items():
            if keyword in text:
                language_mentions[language] += 1

    # ── Layer 3: Merge TF-IDF + Domain results ───────────────────────────

    # Genres: combine TF-IDF score with mention count
    merged_genres = {}
    for item in tfidf_genres:
        name = item["name"]
        merged_genres[name] = {
            "name": name,
            "tfidf_score": item["tfidf_score"],
            "mention_count": genre_mentions.get(name, 0),
            "combined_score": round(
                item["tfidf_score"] * 100 + genre_mentions.get(name, 0) * 5,
                2,
            ),
        }

    # Add genres found by keyword but missed by TF-IDF
    for genre, count in genre_mentions.items():
        if genre not in merged_genres and count >= 2:
            merged_genres[genre] = {
                "name": genre,
                "tfidf_score": 0,
                "mention_count": count,
                "combined_score": count * 5,
            }

    # Sort by combined score
    sorted_genres = sorted(
        merged_genres.values(),
        key=lambda x: x["combined_score"],
        reverse=True,
    )

    # Mood distribution from AI responses
    ai_messages = await db.chat_history.find(
        {"user_id": user_id, "role": "assistant"}
    ).sort("created_at", -1).to_list(length=50)

    mood_mentions = Counter()
    for msg in ai_messages:
        mood = msg.get("mood")
        if mood:
            mood_mentions[mood] += 1

    return {
        "has_data": True,
        "total_messages_analyzed": len(user_messages),
        "algorithm": "hybrid_tfidf_domain_v2",

        # TF-IDF extracted interests (data-driven, most important)
        "tfidf_top_terms": tfidf_results[:10],
        "tfidf_genres": tfidf_genres[:8],
        "tfidf_activities": tfidf_activities[:5],
        "tfidf_general_interests": tfidf_general[:10],

        # Domain-matched entities
        "recurring_genres": sorted_genres[:8],
        "recurring_activities": [
            {"name": a, "count": c}
            for a, c in activity_mentions.most_common(5)
            if c >= 2
        ],
        "recurring_languages": [
            {"name": lang, "count": c}
            for lang, c in language_mentions.most_common(5)
            if c >= 2
        ],
        "mood_distribution": [
            {"mood": m, "count": c}
            for m, c in mood_mentions.most_common(8)
        ],
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }


async def get_chat_genre_signals(user_id: str) -> List[str]:
    """
    Quick extraction of recurring genres from chat for use by the
    recommendation engine. Returns a flat list of genre names.
    """
    result = await analyze_chat_interests(user_id)
    if not result.get("has_data"):
        return []

    genres = []
    # Prefer TF-IDF genres (statistically significant)
    for item in result.get("tfidf_genres", []):
        if isinstance(item, dict) and item.get("name"):
            genres.append(item["name"])

    # Supplement with keyword-matched genres
    for item in result.get("recurring_genres", []):
        if isinstance(item, dict) and item.get("name") and item["name"] not in genres:
            genres.append(item["name"])

    return genres[:8]


async def get_chat_activity_context(user_id: str) -> str:
    """
    Returns the most common activity context from chat history.
    Useful for tailoring recommendation reasons.
    """
    result = await analyze_chat_interests(user_id)
    if not result.get("has_data"):
        return ""

    # TF-IDF activities first
    tfidf_acts = result.get("tfidf_activities", [])
    if tfidf_acts:
        return tfidf_acts[0].get("name", "")

    # Keyword-matched activities
    activities = result.get("recurring_activities", [])
    if activities:
        return activities[0].get("name", "")
    return ""
