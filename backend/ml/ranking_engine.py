"""
LyriBotix – 7-Dimension Recommendation Scoring Engine (v2 — Cosine + Thompson)

╔══════════════════════════════════════════════════════════════════════╗
║  SCORING ALGORITHM: Multi-Signal Vector Matching                     ║
║                                                                      ║
║  Final Score = Σ wᵢ × Dᵢ(song, user)   where Σwᵢ = 1.0               ║
║                                                                      ║
║  D₁: Mood Match (0.25)                                               ║
║      Uses Bayesian mood-genre correlation from learned data.         ║
║      score = sigmoid(correlation_score) × 100                        ║
║                                                                      ║
║  D₂: Genre Affinity (0.20)                                           ║
║      Uses Bayesian posterior P(like|genre) from taste profile.       ║
║      score = Beta_posterior_mean(α, β) × 100                         ║
║                                                                      ║
║  D₃: Artist Affinity (0.15)                                          ║
║      Same Bayesian model as genre.                                   ║
║                                                                      ║
║  D₄: Listening History (0.10)                                        ║
║      Wilson score lower bound — penalizes songs with few obs.        ║
║                                                                      ║
║  D₅: Chat Context (0.10)                                             ║
║      Cosine similarity between user's TF-IDF interest vector         ║
║      and the song's feature vector.                                  ║
║      cos(user_vec, song_vec) × 100                                   ║
║                                                                      ║
║  D₆: User Preferences (0.10)                                         ║
║      Cosine similarity between full user profile vector              ║
║      and song metadata vector.                                       ║
║                                                                      ║
║  D₇: Discovery Factor (0.10)                                         ║
║      Thompson Sampling from Beta posterior.                          ║ 
║      New songs with few observations have HIGH VARIANCE →            ║
║      sometimes score high (exploration), sometimes low.              ║
║      Well-known songs have LOW VARIANCE → score near true mean.      ║
║                                                                      ║
║  Properties:                                                         ║
║    ✓ Weights sum to exactly 1.0 (runtime assertion)                  ║
║    ✓ Each dimension scores [0, 100]                                  ║
║    ✓ Final score is [0, 100]                                         ║
║    ✓ Diversity injection prevents monoculture                        ║
║    ✓ Disliked songs hard-filtered                                    ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import logging
from collections import Counter
from typing import Any, Dict, List, Optional

from app import database
from ml.learning_engine import (
    BAYESIAN,
    cosine_similarity,
    build_song_vector,
    build_user_vector,
    thompson_score,
    sigmoid_normalize,
    wilson_score_lower_bound,
)

logger = logging.getLogger("lyribotix.ml.ranking")

# ── Dimension Weights (sum = 1.0) ─────────────────────────────────────────────

DIMENSION_WEIGHTS = {
    "mood_match":        0.25,
    "genre_affinity":    0.20,
    "artist_affinity":   0.15,
    "listening_history": 0.10,
    "chat_context":      0.10,
    "user_preferences":  0.10,
    "discovery_factor":  0.10,
}

assert abs(sum(DIMENSION_WEIGHTS.values()) - 1.0) < 0.001, (
    f"Dimension weights must sum to 1.0, got {sum(DIMENSION_WEIGHTS.values())}"
)


def _get_db():
    return database.db


async def score_candidates(
    user_id: str,
    candidates: List[Dict[str, Any]],
    mood: str,
    taste_profile: Dict[str, Any],
    dna: Dict[str, Any],
    mood_correlation: Dict[str, Any],
    chat_interests: Dict[str, Any],
    analysis_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Score and rank all candidate songs using 7 weighted dimensions.
    Uses Bayesian posteriors, cosine similarity, and Thompson sampling.
    """
    db = _get_db()
    if not candidates:
        return []

    # Pre-load interaction history
    recent_interactions = []
    if db is not None:
        recent_interactions = await db.user_interactions.find(
            {"user_id": user_id}
        ).sort("timestamp", -1).to_list(length=500)

    # Build interaction lookup sets
    liked_ids = {
        i["song_id"] for i in recent_interactions
        if i.get("event_type") == "song_liked" and i.get("song_id")
    }
    disliked_ids = {
        i["song_id"] for i in recent_interactions
        if i.get("event_type") == "song_disliked" and i.get("song_id")
    }
    skipped_ids = {
        i["song_id"] for i in recent_interactions
        if i.get("event_type") == "song_skipped" and i.get("song_id")
    }
    played_ids = {
        i["song_id"] for i in recent_interactions
        if i.get("event_type") in ("song_played", "song_completed")
        and i.get("song_id")
    }

    # Song-level interaction counts (for Wilson score)
    song_positive = Counter()
    song_total = Counter()
    for i in recent_interactions:
        sid = i.get("song_id")
        if not sid:
            continue
        song_total[sid] += 1
        if i.get("event_type") in ("song_liked", "song_completed", "song_added_to_playlist"):
            song_positive[sid] += 1

    # Artist/genre play counts
    played_artists = Counter(
        (i.get("artist") or "").lower()
        for i in recent_interactions
        if i.get("event_type") in ("song_played", "song_liked") and i.get("artist")
    )

    # Extract Bayesian affinity data
    genre_bayes = taste_profile.get("genre_bayesian", {})
    artist_bayes = taste_profile.get("artist_bayesian", {})
    tag_bayes = taste_profile.get("tag_bayesian", {})
    mood_genre_aff = taste_profile.get("mood_genre_affinity", {}).get(
        mood.lower(), {}
    )

    # Mood correlation
    preferred_genres_for_mood = {}
    for item in mood_correlation.get("preferred_genres", []):
        if isinstance(item, dict) and item.get("score", 0) > 0:
            preferred_genres_for_mood[item["name"]] = item["score"]
    avoided_genres = set(mood_correlation.get("avoided_genres", []))

    # Chat interest signals
    recurring_genres = set()
    tfidf_genres = set()
    for item in chat_interests.get("recurring_genres", []):
        if isinstance(item, dict) and item.get("name"):
            recurring_genres.add(item["name"])
    for item in chat_interests.get("tfidf_genres", []):
        if isinstance(item, dict) and item.get("name"):
            tfidf_genres.add(item["name"])

    # Context from Gemini analysis
    ctx_artist = (analysis_context.get("artist") or "").lower()
    ctx_genre = (analysis_context.get("genre") or "").lower()

    # Discovery appetite from DNA
    discovery_appetite = dna.get("scores", {}).get("discovery_appetite", 50) / 100

    # Build user vectors for cosine similarity:
    #   chat_vec  — TF-IDF chat interests only (drives D5: Chat Context)
    #   user_vec  — full taste-profile vector (drives D6: User Preferences)
    # Both are needed because the two dimensions are documented as distinct
    # signals; before this fix both dimensions computed the SAME cosine
    # value, which silently doubled that signal's effective weight (0.20).
    user_vec = build_user_vector(taste_profile)
    chat_vec = build_chat_interest_vector(chat_interests)

    scored = []
    for song in candidates:
        song = song.copy()
        song_id = song.get("id", "")
        song_genre = (song.get("genre") or "").lower()
        song_artist = (song.get("artist") or "").lower()
        song_mood = (song.get("mood_tag") or "").lower()
        song_tags = {t.lower() for t in (song.get("tags") or [])}

        # Hard filter: skip disliked songs
        if song_id in disliked_ids:
            continue

        components: Dict[str, float] = {}

        # ── D₁: Mood Match (Bayesian mood-genre correlation) ─────────────
        mood_score = 50.0  # Neutral baseline

        if song_mood == mood.lower():
            mood_score = 95.0
        elif mood.lower() in song_tags:
            mood_score = 75.0
        elif song_genre in preferred_genres_for_mood:
            # Use sigmoid of correlation score
            raw = preferred_genres_for_mood[song_genre]
            mood_score = sigmoid_normalize(raw, scale=15.0)
        elif song_genre in mood_genre_aff:
            bayesian_score = mood_genre_aff[song_genre]
            mood_score = max(40.0, min(90.0, bayesian_score))
        else:
            mood_score = 30.0

        if song_genre in avoided_genres:
            mood_score *= 0.3
        components["mood_match"] = min(100.0, mood_score)

        # ── D₂: Genre Affinity (Bayesian posterior) ──────────────────────
        genre_data = genre_bayes.get(song_genre, {})
        if isinstance(genre_data, dict) and genre_data.get("score") is not None:
            genre_score = genre_data["score"]
        else:
            genre_score = 50.0  # Uninformed prior = 0.5 → 50

        if song_genre in tfidf_genres:
            genre_score = min(100.0, genre_score + 10)
        if song_genre in recurring_genres:
            genre_score = min(100.0, genre_score + 8)
        components["genre_affinity"] = genre_score

        # ── D₃: Artist Affinity (Bayesian posterior) ─────────────────────
        artist_key = song_artist.replace(" ", "_")
        artist_data = artist_bayes.get(artist_key, {})
        if isinstance(artist_data, dict) and artist_data.get("score") is not None:
            artist_score = artist_data["score"]
        else:
            artist_score = 50.0

        # Massive boost for explicitly requested artist
        if ctx_artist and ctx_artist in song_artist:
            artist_score = 98.0
        components["artist_affinity"] = min(100.0, artist_score)

        # ── D₄: Listening History (Wilson score) ─────────────────────────
        if song_id in liked_ids:
            history_score = 92.0
        elif song_id in skipped_ids:
            history_score = 20.0
        elif song_id in played_ids:
            # Wilson score for this specific song
            pos = song_positive.get(song_id, 0)
            tot = song_total.get(song_id, 0)
            history_score = wilson_score_lower_bound(pos, tot) * 100 if tot > 0 else 50.0
        elif song_artist in dict(played_artists.most_common(5)):
            history_score = 65.0
        else:
            history_score = 50.0
        components["listening_history"] = history_score

        # ── D₅: Chat Context (Cosine similarity, TF-IDF interest vector) ─
        song_vec = build_song_vector(song)
        if chat_vec and song_vec:
            chat_cos = cosine_similarity(chat_vec, song_vec)
            chat_score = min(100.0, 50 + chat_cos * 50)
        else:
            chat_score = 50.0

        # Boost for explicit context match from Gemini
        if ctx_genre and ctx_genre in song_genre:
            chat_score = min(100.0, chat_score + 20)
        if ctx_artist and ctx_artist in song_artist:
            chat_score = min(100.0, chat_score + 30)
        components["chat_context"] = chat_score

        # ── D₆: User Preferences (Cosine similarity, full vector) ───────
        if user_vec and song_vec:
            pref_cos = cosine_similarity(user_vec, song_vec)
            pref_score = min(100.0, 50 + pref_cos * 50)
        else:
            pref_score = 50.0

        # Boost from tag affinity
        for tag in song_tags:
            tag_data = tag_bayes.get(tag, {})
            if isinstance(tag_data, dict) and tag_data.get("score", 50) > 60:
                pref_score = min(100.0, pref_score + 5)
        components["user_preferences"] = pref_score

        # ── D₇: Discovery Factor (Thompson Sampling) ────────────────────
        if song_id not in played_ids and song_id not in liked_ids:
            # New song: use Thompson sampling from genre posterior
            genre_pos = genre_data.get("positive", 0) if isinstance(genre_data, dict) else 0
            genre_neg = genre_data.get("negative", 0) if isinstance(genre_data, dict) else 0
            ts_score = thompson_score(
                genre_pos, genre_neg,
                exploration_factor=max(0.5, 2.0 * discovery_appetite),
            )
            discovery_score = ts_score * 100
        else:
            # Already heard — low discovery value
            discovery_score = 15.0

        components["discovery_factor"] = min(100.0, discovery_score)

        # ── Final Weighted Score ─────────────────────────────────────────
        final_score = sum(
            components[dim] * weight
            for dim, weight in DIMENSION_WEIGHTS.items()
        )

        song["score"] = round(final_score, 2)
        song["score_components"] = {k: round(v, 1) for k, v in components.items()}
        song["scoring_algorithms"] = {
            "mood_match": "bayesian_correlation + sigmoid",
            "genre_affinity": "beta_binomial_posterior",
            "artist_affinity": "beta_binomial_posterior",
            "listening_history": "wilson_score_lower_bound",
            "chat_context": "cosine_similarity(chat_tfidf_vec, song_vec)",
            "user_preferences": "cosine_similarity(full_profile_vec, song_vec)",
            "discovery_factor": "thompson_sampling(beta_posterior)",
        }
        song["recommendation_reason"] = _build_reason(
            mood, song_genre, song.get("artist", ""),
            components, song_id in liked_ids, song_id in played_ids,
        )

        scored.append(song)

    scored.sort(key=lambda x: x.get("score", 0), reverse=True)
    return scored


def build_chat_interest_vector(chat_interests: Dict[str, Any]) -> Dict[str, float]:
    """
    Build the chat-context feature vector from TF-IDF extracted interests
    (the `tag:` dimension of the song vector). Used by D5 so that the chat
    context dimension measures chat-extracted interest overlap rather than
    duplicating the full-profile cosine of D6.
    """
    vec: Dict[str, float] = {}
    if not isinstance(chat_interests, dict):
        return vec

    for item in chat_interests.get("tfidf_top_terms", []) or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            term, score = item[0], item[1]
        elif isinstance(item, dict):
            term, score = item.get("term", ""), item.get("tfidf_score", 0)
        else:
            continue
        if term and score and score > 0:
            vec[f"tag:{str(term).lower()}"] = min(1.0, float(score) * 5)

    for item in chat_interests.get("tfidf_genres", []) or []:
        if isinstance(item, dict) and item.get("name") and item.get("tfidf_score"):
            vec[f"genre:{item['name']}"] = min(1.0, float(item["tfidf_score"]) * 5)

    return vec


def inject_diversity(
    scored: List[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """
    Ensure the final list isn't all from one artist/genre.
    Enforces max 2 songs per artist, max 4 per genre.
    """
    result = []
    artist_count: Dict[str, int] = Counter()
    genre_count: Dict[str, int] = Counter()

    for song in scored:
        artist = (song.get("artist") or "").lower()
        genre = (song.get("genre") or "").lower()

        if artist_count[artist] >= 2:
            continue
        if genre_count[genre] >= 4:
            continue

        result.append(song)
        artist_count[artist] += 1
        genre_count[genre] += 1

        if len(result) >= limit:
            break

    if len(result) < limit:
        for song in scored:
            if song not in result:
                result.append(song)
                if len(result) >= limit:
                    break

    return result


# ── Backward-Compatible Wrappers ─────────────────────────────────────────────

async def rank_songs_advanced(
    user_id: str,
    songs: List[Dict[str, Any]],
    mood: str,
    mood_correlation: Optional[Dict] = None,
    context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper."""
    from ml.preference_trainer import get_taste_profile
    from ml.user_profile_builder import get_music_dna
    from ml.chat_interest_analyzer import analyze_chat_interests

    taste = await get_taste_profile(user_id)
    dna = await get_music_dna(user_id)
    chat = await analyze_chat_interests(user_id)

    if mood_correlation is None:
        from ml.mood_correlation_engine import get_mood_genre_correlation
        mood_correlation = await get_mood_genre_correlation(user_id, mood)

    return await score_candidates(
        user_id=user_id,
        candidates=songs,
        mood=mood,
        taste_profile=taste,
        dna=dna,
        mood_correlation=mood_correlation or {},
        chat_interests=chat,
        analysis_context=context or {},
    )


async def rank_songs(
    user_id: str,
    songs: List[Dict[str, Any]],
    mood: str,
) -> List[Dict[str, Any]]:
    """Legacy alias."""
    return await rank_songs_advanced(user_id, songs, mood)


def _build_reason(
    mood: str,
    genre: str,
    artist: str,
    components: Dict[str, float],
    previously_liked: bool,
    previously_played: bool,
) -> str:
    reasons = []

    if previously_liked:
        reasons.append("you liked this before")

    if components.get("mood_match", 0) >= 70:
        reasons.append(f"perfect for your {mood} mood")
    elif components.get("mood_match", 0) >= 40:
        reasons.append(f"fits your {mood} mood")

    if components.get("genre_affinity", 50) > 65:
        reasons.append(f"matches your {genre} preference")

    if components.get("artist_affinity", 50) > 65:
        reasons.append(f"from {artist}, an artist you enjoy")

    if components.get("chat_context", 50) > 65:
        reasons.append("matches your recent conversations")

    if components.get("discovery_factor", 0) > 60 and not previously_played:
        reasons.append("fresh discovery for you")

    if not reasons:
        reasons.append(f"curated for your {mood} mood")

    return "Recommended because " + " and ".join(reasons[:2]) + "."
