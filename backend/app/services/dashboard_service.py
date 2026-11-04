"""
LyriBotix – Dashboard Service

Reads analytics data from MongoDB to power the /dashboard/* endpoints.
All collection reads use `mood_history` (consistent with chat.py writer).
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

from app import database


def _get_db():
    return database.db


async def get_dashboard_stats(user_id: str):
    db = _get_db()
    if db is None:
        return {}

    total_chats = await db.chat_history.count_documents({"user_id": user_id, "role": "user"})
    playlists_count = await db.playlists.count_documents({"user_id": user_id})
    liked_songs = await db.user_interactions.count_documents({"user_id": user_id, "event_type": "song_liked"})
    skipped_songs = await db.user_interactions.count_documents({"user_id": user_id, "event_type": "song_skipped"})

    recommendation_logs = await db.recommendation_logs.find({"user_id": user_id}).to_list(length=500)
    songs_recommended = sum(len(r.get("recommended_songs", [])) for r in recommendation_logs)

    interactions = await db.user_interactions.find({"user_id": user_id}).to_list(length=1000)

    mood_counter = Counter(i.get("mood") for i in interactions if i.get("mood"))
    genre_counter = Counter(i.get("genre") for i in interactions if i.get("genre"))
    artist_counter = Counter(i.get("artist") for i in interactions if i.get("artist"))

    return {
        "total_chats": total_chats,
        "songs_recommended": songs_recommended,
        "liked_songs": liked_songs,
        "skipped_songs": skipped_songs,
        "playlists_count": playlists_count,
        "most_common_mood": mood_counter.most_common(1)[0][0] if mood_counter else None,
        "favorite_genre": genre_counter.most_common(1)[0][0] if genre_counter else None,
        "favorite_artist": artist_counter.most_common(1)[0][0] if artist_counter else None,
    }


async def get_mood_history(user_id: str, days: int = 30):
    db = _get_db()
    if db is None:
        return []

    start = datetime.now(timezone.utc) - timedelta(days=days)

    # Fixed: was using db.mood_logs but chat.py writes to db.mood_history
    logs = await db.mood_history.find({
        "user_id": user_id,
        "created_at": {"$gte": start},
    }).to_list(length=500)

    counter = Counter()
    for log in logs:
        timestamp = log.get("created_at")
        if not timestamp:
            continue
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError:
                continue
        date_key = timestamp.date().isoformat()
        mood = log.get("mood", "calm")
        counter[(date_key, mood)] += 1

    return [
        {"date": date, "mood": mood, "count": count}
        for (date, mood), count in sorted(counter.items())
    ]


async def get_user_insights(user_id: str):
    db = _get_db()
    if db is None:
        return {}

    interactions = await db.user_interactions.find({"user_id": user_id}).to_list(length=1000)
    mood_history = await db.mood_history.find({"user_id": user_id}).to_list(length=500)

    mood_counter = Counter(i.get("mood") for i in interactions if i.get("mood"))
    mood_counter.update(m.get("mood") for m in mood_history if m.get("mood"))

    genre_counter = Counter(i.get("genre") for i in interactions if i.get("genre"))
    artist_counter = Counter(i.get("artist") for i in interactions if i.get("artist"))

    total_likes = sum(1 for i in interactions if i.get("event_type") == "song_liked")
    total_skips = sum(1 for i in interactions if i.get("event_type") == "song_skipped")

    most_common_mood = mood_counter.most_common(1)[0][0] if mood_counter else None
    favorite_genre = genre_counter.most_common(1)[0][0] if genre_counter else None
    favorite_artist = artist_counter.most_common(1)[0][0] if artist_counter else None

    if most_common_mood and favorite_genre:
        insight = (
            f"You mostly prefer {most_common_mood} moods with {favorite_genre} music. "
            f"LyriBotix will prioritize similar recommendations."
        )
        music_dna = f"{most_common_mood.title()} Listener"
    elif most_common_mood:
        insight = f"Your dominant mood is {most_common_mood}. Keep chatting to refine your music profile!"
        music_dna = f"{most_common_mood.title()} Explorer"
    else:
        insight = "LyriBotix is still learning your taste. Like, skip, and save songs to improve recommendations."
        music_dna = "Discovering"

    return {
        "most_common_mood": most_common_mood,
        "favorite_genre": favorite_genre,
        "favorite_artist": favorite_artist,
        "music_dna": music_dna,
        "insight": insight,
        "total_likes": total_likes,
        "total_skips": total_skips,
        "top_moods": [{"name": k, "count": v} for k, v in mood_counter.most_common(5)],
        "top_genres": [{"name": k, "count": v} for k, v in genre_counter.most_common(5)],
        "top_artists": [{"name": k, "count": v} for k, v in artist_counter.most_common(5)],
    }
