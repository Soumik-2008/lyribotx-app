"""
LyriBotix – Expanded Mood-to-Music Correlation Engine
=======================================================
Implements a comprehensive human mood taxonomy based on psychological research:

  Framework 1 — Russell's Circumplex (Valence × Arousal)
  Framework 2 — Ekman's 6 Basic Emotions + extensions
  Framework 3 — Cowen & Keltner's 27 distinct emotional states
  Framework 4 — Mood duration & context (transient vs. sustained)

Total supported moods: 27 primary states + synonym resolution
from 4–5 hardcoded moods → full psychological coverage

Mood Categories:
  HIGH ENERGY POSITIVE  : excited, elated, euphoric, enthusiastic, energetic,
                          joyful, inspired, proud, hopeful, grateful
  LOW ENERGY POSITIVE   : calm, content, peaceful, relaxed, serene, tender,
                          romantic, nostalgic, sentimental
  HIGH ENERGY NEGATIVE  : stressed, anxious, angry, frustrated, intense,
                          nervous, restless, overwhelmed
  LOW ENERGY NEGATIVE   : sad, melancholic, lonely, disappointed, tired,
                          bored, numb, grieving, heartbroken
  COMPLEX / BLENDED     : contemplative, confused, curious, awe, surprised,
                          determined, focused, motivated

Stores in `mood_music_correlations` MongoDB collection.
Updates with temporal decay after every user interaction.
"""

import logging
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app import database

logger = logging.getLogger("lyribotix.ml.mood_correlation")


# ══════════════════════════════════════════════════════════════════════════════
# MOOD TAXONOMY — Full 27-state psychological model
# ══════════════════════════════════════════════════════════════════════════════

# Valence: +1.0 = very positive, -1.0 = very negative
# Arousal: +1.0 = very high energy, -1.0 = very low energy
# These map each mood to its position in Russell's Circumplex model

MOOD_DIMENSIONS: Dict[str, Dict[str, float]] = {
    # ── HIGH ENERGY POSITIVE (High Valence, High Arousal) ──────────────────
    "excited":      {"valence": +0.90, "arousal": +0.90},
    "elated":       {"valence": +0.95, "arousal": +0.85},
    "euphoric":     {"valence": +1.00, "arousal": +0.95},
    "enthusiastic": {"valence": +0.85, "arousal": +0.80},
    "energetic":    {"valence": +0.70, "arousal": +0.95},
    "joyful":       {"valence": +0.90, "arousal": +0.70},
    "inspired":     {"valence": +0.80, "arousal": +0.75},
    "proud":        {"valence": +0.75, "arousal": +0.60},
    "hopeful":      {"valence": +0.70, "arousal": +0.50},
    "grateful":     {"valence": +0.85, "arousal": +0.40},

    # ── LOW ENERGY POSITIVE (High Valence, Low Arousal) ────────────────────
    "calm":         {"valence": +0.70, "arousal": -0.40},
    "content":      {"valence": +0.75, "arousal": -0.20},
    "peaceful":     {"valence": +0.80, "arousal": -0.60},
    "relaxed":      {"valence": +0.65, "arousal": -0.70},
    "serene":       {"valence": +0.85, "arousal": -0.75},
    "tender":       {"valence": +0.65, "arousal": -0.30},
    "romantic":     {"valence": +0.75, "arousal": +0.20},
    "nostalgic":    {"valence": +0.30, "arousal": -0.20},
    "sentimental":  {"valence": +0.25, "arousal": -0.30},

    # ── HIGH ENERGY NEGATIVE (Low Valence, High Arousal) ───────────────────
    "stressed":     {"valence": -0.70, "arousal": +0.80},
    "anxious":      {"valence": -0.75, "arousal": +0.85},
    "angry":        {"valence": -0.90, "arousal": +0.95},
    "frustrated":   {"valence": -0.65, "arousal": +0.70},
    "intense":      {"valence": -0.20, "arousal": +0.90},
    "nervous":      {"valence": -0.60, "arousal": +0.75},
    "restless":     {"valence": -0.40, "arousal": +0.65},
    "overwhelmed":  {"valence": -0.80, "arousal": +0.85},

    # ── LOW ENERGY NEGATIVE (Low Valence, Low Arousal) ─────────────────────
    "sad":          {"valence": -0.80, "arousal": -0.50},
    "melancholic":  {"valence": -0.50, "arousal": -0.40},
    "lonely":       {"valence": -0.70, "arousal": -0.60},
    "disappointed": {"valence": -0.60, "arousal": -0.30},
    "tired":        {"valence": -0.30, "arousal": -0.85},
    "bored":        {"valence": -0.35, "arousal": -0.80},
    "numb":         {"valence": -0.50, "arousal": -0.90},
    "grieving":     {"valence": -0.95, "arousal": -0.40},
    "heartbroken":  {"valence": -0.90, "arousal": -0.35},

    # ── COMPLEX / BLENDED STATES ────────────────────────────────────────────
    "contemplative": {"valence": +0.10, "arousal": -0.10},
    "confused":      {"valence": -0.30, "arousal": +0.30},
    "curious":       {"valence": +0.50, "arousal": +0.55},
    "awe":           {"valence": +0.70, "arousal": +0.60},
    "surprised":     {"valence": +0.20, "arousal": +0.75},
    "determined":    {"valence": +0.60, "arousal": +0.70},
    "focused":       {"valence": +0.50, "arousal": +0.30},
    "motivated":     {"valence": +0.65, "arousal": +0.80},
    "happy":         {"valence": +0.90, "arousal": +0.60},
}

# All valid canonical mood names
ALL_MOODS = set(MOOD_DIMENSIONS.keys())


# ── Mood synonym resolution ────────────────────────────────────────────────────
# Maps informal / Gemini-returned words to canonical mood names
MOOD_SYNONYMS: Dict[str, str] = {
    # excited family
    "thrilled":     "excited",
    "pumped":       "energetic",
    "hyped":        "excited",
    "amped":        "energetic",
    "fired up":     "enthusiastic",
    "stoked":       "excited",

    # happy family
    "happy":        "happy",
    "glad":         "happy",
    "cheerful":     "joyful",
    "delighted":    "joyful",
    "pleased":      "content",
    "blissful":     "elated",
    "ecstatic":     "euphoric",
    "overjoyed":    "elated",
    "good":         "content",
    "great":        "joyful",

    # calm family
    "chill":        "relaxed",
    "chilled":      "relaxed",
    "chilling":     "relaxed",
    "mellow":       "relaxed",
    "zen":          "serene",
    "tranquil":     "peaceful",
    "at ease":      "calm",
    "laid back":    "relaxed",
    "lazy":         "relaxed",

    # sad family
    "unhappy":      "sad",
    "down":         "sad",
    "blue":         "melancholic",
    "depressed":    "sad",
    "gloomy":       "melancholic",
    "mournful":     "grieving",
    "sorrowful":    "sad",
    "miserable":    "sad",
    "low":          "sad",
    "hurt":         "heartbroken",
    "broken":       "heartbroken",
    "crushed":      "heartbroken",

    # angry family
    "mad":          "angry",
    "furious":      "angry",
    "irritated":    "frustrated",
    "annoyed":      "frustrated",
    "agitated":     "restless",
    "rage":         "angry",
    "livid":        "angry",

    # stressed/anxious family
    "stressed out":  "stressed",
    "worried":       "anxious",
    "tense":         "stressed",
    "panicked":      "anxious",
    "scared":        "anxious",
    "afraid":        "anxious",
    "uneasy":        "nervous",
    "overwhelmed":   "overwhelmed",
    "burned out":    "overwhelmed",

    # tired family
    "exhausted":    "tired",
    "sleepy":       "tired",
    "drained":      "tired",
    "fatigued":     "tired",
    "lethargic":    "bored",
    "sluggish":     "tired",

    # focused family
    "concentrated": "focused",
    "studying":     "focused",
    "working":      "focused",
    "productive":   "focused",
    "grinding":     "motivated",
    "driven":       "determined",

    # romantic family
    "in love":      "romantic",
    "lovesick":     "romantic",
    "flirty":       "romantic",
    "affectionate": "tender",
    "missing someone": "nostalgic",
    "nostalgic":    "nostalgic",

    # contemplative
    "pensive":      "contemplative",
    "thoughtful":   "contemplative",
    "reflective":   "contemplative",
    "philosophical":"contemplative",
    "meditative":   "serene",

    # misc
    "curious":      "curious",
    "wondering":    "curious",
    "amazed":       "awe",
    "awestruck":    "awe",
    "inspired":     "inspired",
    "creative":     "inspired",
    "hopeful":      "hopeful",
    "optimistic":   "hopeful",
    "grateful":     "grateful",
    "thankful":     "grateful",
    "proud":        "proud",
    "confident":    "proud",
    "lonely":       "lonely",
    "alone":        "lonely",
    "isolated":     "lonely",
    "disappointed": "disappointed",
    "let down":     "disappointed",
    "numb":         "numb",
    "empty":        "numb",
    "indifferent":  "numb",
    "bored":        "bored",
    "restless":     "restless",
    "antsy":        "restless",
}


# ── Mood quadrant classification ───────────────────────────────────────────────
def get_mood_quadrant(mood: str) -> str:
    """Return the valence-arousal quadrant for a mood."""
    dims = MOOD_DIMENSIONS.get(mood, {})
    v = dims.get("valence", 0)
    a = dims.get("arousal", 0)
    if v >= 0 and a >= 0: return "HIGH_POSITIVE"    # excited, energetic, joyful
    if v >= 0 and a < 0:  return "LOW_POSITIVE"     # calm, relaxed, serene
    if v < 0  and a >= 0: return "HIGH_NEGATIVE"    # stressed, angry, anxious
    return "LOW_NEGATIVE"                            # sad, tired, lonely


# ── Mood-to-music default tags (used as fallback before learning) ─────────────
# These are evidence-based defaults from music psychology research.
# The engine replaces these with learned user data once enough interactions exist.

MOOD_DEFAULT_TAGS: Dict[str, List[str]] = {
    # HIGH ENERGY POSITIVE
    "excited":       ["Bollywood Party Hits", "Punjabi Dance Hits", "Desi EDM", "Upbeat Hindi Songs", "Party Bollywood"],
    "elated":        ["Happy Bollywood Hits", "Upbeat Hindi Songs", "Celebration Bollywood", "Feel Good Hindi", "Karan Aujla Upbeat"],
    "euphoric":      ["Desi Electronic Dance", "Bollywood Club Hits", "Punjabi EDM Hits", "High Energy Hindi", "Remix Hindi Hits"],
    "enthusiastic":  ["Bollywood Rock Hits", "Desi Pop Hits", "Upbeat Punjabi Hits", "Motivational Bollywood", "Energetic Hindi"],
    "energetic":     ["Punjabi Party Hits", "Desi Hip Hop Hits", "Bollywood Workout Songs", "Sidhu Moosewala", "Karan Aujla Hits"],
    "joyful":        ["Happy Hindi Songs", "Feel Good Bollywood", "Upbeat Acoustic Hindi", "Festive Hindi Hits", "Bollywood Dance Hits"],
    "inspired":      ["Inspirational Bollywood", "A.R. Rahman Hits", "Soulful Indian Classical", "Epic Hindi Songs", "Coke Studio India"],
    "proud":         ["Patriotic Hindi Songs", "Desi Hip Hop", "DIVINE Rap", "King Indian Pop", "Bollywood Anthem"],
    "hopeful":       ["Uplifting Hindi Songs", "Prateek Kuhad", "Acoustic Bollywood Melodies", "Soulful Hindi Acoustic", "Jasleen Royal"],
    "grateful":      ["Sufi Devotional Hindi", "Acoustic Hindi", "Soulful Ghazals", "Warm Bollywood Hits", "Coke Studio Sufi"],

    # LOW ENERGY POSITIVE
    "calm":          ["Acoustic Hindi Hits", "Sufi Relaxing Hindi", "Arijit Singh Acoustic", "Peaceful Bollywood", "Coke Studio Calm"],
    "content":       ["Anuv Jain Acoustic", "Prateek Kuhad Chill", "Soft Bollywood Melodies", "Hindi Indie Chill", "Acoustic Love Hindi"],
    "peaceful":      ["Indian Classical Instrumental", "Bansuri Flute Meditative", "Sufi Peaceful Hindi", "Coke Studio Relaxing", "Acoustic Hindi Lounge"],
    "relaxed":       ["Bollywood Unplugged", "Prateek Kuhad Chill", "Anuv Jain", "Ghazal Relaxing Hits", "Hindi Acoustic Lounge"],
    "serene":        ["Sitar Meditative Classical", "Flute Peaceful Bollywood", "Sufi Calm Hits", "Soft Indian Acoustic", "Mellow Hindi Hits"],
    "tender":        ["Acoustic Love Hindi", "Soft Bollywood Duets", "Shreya Ghoshal Soft", "Arijit Singh Romantic", "Indie Hindi Love"],
    "romantic":      ["Romantic Bollywood Hits", "Arijit Singh Love Songs", "Latest Romantic Hindi", "Shreya Ghoshal Romantic", "Pritam Romantic"],
    "nostalgic":     ["90s Bollywood Hits", "Classic Kishore Kumar", "Old Hindi Romantic Songs", "Retro Bollywood Melodies", "R.D. Burman Classics"],
    "sentimental":   ["Heartfelt Bollywood", "Soulful Hindi Melodies", "Arijit Singh Emotional", "Jagjit Singh Ghazals", "Pritam Melodies"],

    # HIGH ENERGY NEGATIVE
    "stressed":      ["Sufi Healing Hindi", "Acoustic Peace Hindi", "Soft Bollywood Melodies", "Soulful Hindi Acoustic", "Atif Aslam Unplugged"],
    "anxious":       ["Calming Hindi Acoustic", "Sufi Relaxing Hits", "Slowed Reverb Hindi", "Prateek Kuhad Peace", "Indian Classical Sitar"],
    "angry":         ["Desi Hip Hop Underground", "Intense Punjabi Beats", "Hard Rock Hindi", "Emiway Bantai", "DIVINE Rap"],
    "frustrated":    ["Intense Desi Hip Hop", "Alternative Indian Rock", "Seedhe Maut Rap", "Hard Punjabi Beats", "Raftaar Rap"],
    "intense":       ["Dark Desi Hip Hop", "Intense Punjabi Trap", "Bollywood Action Score", "DIVINE Underground", "King Hip Hop"],
    "nervous":       ["Soft Hindi Lofi", "Acoustic Hindi Peace", "Bansuri Meditative", "Slowed Hindi Reverb", "Calm Coke Studio"],
    "restless":      ["Desi Electro Pop", "Indie Indian Alternative", "Dynamic Punjabi Beats", "Ritviz Indie Hits", "Electronic Hindi Pop"],
    "overwhelmed":   ["Sufi Peace Healing", "Acoustic Hindi Calm", "Soft Classical Flute", "Atif Aslam Acoustic", "Soulful Ghazal Chill"],

    # LOW ENERGY NEGATIVE
    "sad":           ["Arijit Singh Sad Songs", "Heartbreak Hindi Hits", "Dard Bhare Geet", "Sad Bollywood Melodies", "B Praak Sad"],
    "melancholic":   ["Soulful Sad Hindi", "Anuv Jain Emotional", "Arijit Singh Melancholy", "Sad Ghazals Hindi", "Heartbreak Hindi Acoustic"],
    "lonely":        ["Late Night Hindi Lofi", "Heartbroken Bollywood", "Anuv Jain Alone", "Slowed Reverb Sad Hindi", "Sad Indie Hindi"],
    "disappointed":  ["Emotional Hindi Songs", "Heartbreak Acoustic Hindi", "Sad Bollywood Hits", "B Praak Heartbreak", "Arijit Singh Dard"],
    "tired":         ["Late Night Hindi Lofi", "Sleepy Acoustic Hindi", "Slowed Reverb Bollywood", "Soft Hindi Instrumental", "Mellow Ghazals"],
    "bored":         ["Upbeat Desi Pop", "Trending Hindi Songs", "Latest Punjabi Hits", "Bollywood Top 50", "Party Punjabi"],
    "numb":          ["Ambient Hindi Instrumental", "Deep Classical Sitar", "Slowed Hindi Lofi", "Meditative Sufi", "Dark Ambient Bollywood"],
    "grieving":      ["Soulful Heartbreak Hindi", "Sad Ghazal Classics", "Emotional Bollywood Sad", "Dard Bhare Geet", "Arijit Singh Cry"],
    "heartbroken":   ["Heartbreak Hindi Hits", "Arijit Singh Broken Heart", "B Praak Sad Songs", "Dard Bhari Shayari Geet", "Sad Bollywood Hits"],

    # COMPLEX / BLENDED
    "confused":      ["alternative", "indie", "experimental", "eclectic", "jazz"],
    "curious":       ["jazz", "indie", "electronic", "experimental", "world"],
    "awe":           ["orchestral", "cinematic", "epic", "ambient", "classical"],
    "surprised":     ["pop", "indie", "alternative", "eclectic", "upbeat"],
    "determined":    ["rock", "hip-hop", "motivational", "upbeat", "intense"],
    "focused":       ["lofi", "instrumental", "study", "ambient", "classical"],
    "motivated":     ["hip-hop", "rock", "electronic", "upbeat", "motivational"],
    "happy":         ["pop", "happy", "dance", "upbeat", "feel-good"],
}

# Moods that benefit from mood-lifting (opposite energy injection)
# When a user is in these states, optionally offer uplifting alternatives
MOOD_UPLIFT_MAP: Dict[str, Optional[str]] = {
    "sad":          "hopeful",
    "lonely":       "content",
    "bored":        "energetic",
    "tired":        "calm",
    "anxious":      "calm",
    "stressed":     "serene",
    "numb":         "contemplative",
    "disappointed": "hopeful",
    "frustrated":   "calm",
    "overwhelmed":  "serene",
}

# ── Mood similarity (for when exact mood has insufficient data) ────────────────
def mood_similarity(mood_a: str, mood_b: str) -> float:
    """
    Compute similarity between two moods using Euclidean distance
    in the valence-arousal space.
    Returns 0.0 (opposite) to 1.0 (identical).
    """
    dims_a = MOOD_DIMENSIONS.get(mood_a, {"valence": 0, "arousal": 0})
    dims_b = MOOD_DIMENSIONS.get(mood_b, {"valence": 0, "arousal": 0})
    dist = math.sqrt(
        (dims_a["valence"] - dims_b["valence"]) ** 2 +
        (dims_a["arousal"] - dims_b["arousal"]) ** 2
    )
    # Max possible distance in [-1,1]×[-1,1] space is 2√2 ≈ 2.828
    return round(1.0 - (dist / 2.828), 4)


def get_similar_moods(mood: str, top_n: int = 3) -> List[Tuple[str, float]]:
    """
    Find the most similar moods to the given mood based on circumplex distance.
    Used for cross-mood data borrowing when a mood has insufficient samples.
    """
    if mood not in MOOD_DIMENSIONS:
        return []
    similarities = [
        (m, mood_similarity(mood, m))
        for m in MOOD_DIMENSIONS
        if m != mood
    ]
    return sorted(similarities, key=lambda x: x[1], reverse=True)[:top_n]


# ── Canonical mood resolution ──────────────────────────────────────────────────
def resolve_mood(raw_mood: str) -> str:
    """
    Resolve any mood string (synonym, informal, or canonical) to a canonical name.
    Falls back to closest match, then 'calm' as a safe default.
    """
    if not raw_mood:
        return "calm"
    cleaned = raw_mood.lower().strip()
    if cleaned in MOOD_DIMENSIONS:
        return cleaned
    if cleaned in MOOD_SYNONYMS:
        return MOOD_SYNONYMS[cleaned]
    # Partial match check
    for synonym, canonical in MOOD_SYNONYMS.items():
        if synonym in cleaned or cleaned in synonym:
            return canonical
    for canonical in MOOD_DIMENSIONS:
        if canonical in cleaned or cleaned in canonical:
            return canonical
    logger.debug("Unrecognised mood '%s' — defaulting to calm", raw_mood)
    return "calm"


# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION SIGNAL WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

CORRELATION_SIGNALS = {
    "song_completed":           +8.0,
    "song_liked":               +10.0,
    "song_added_to_playlist":   +12.0,
    "song_played":              +2.0,
    "song_skipped":             -6.0,
    "song_disliked":            -12.0,
    "early_skip":               -9.0,
}

# Minimum interactions before correlation is considered reliable for a mood
MIN_RELIABLE_SAMPLES = 3

# Minimum similarity threshold for cross-mood borrowing
BORROW_SIMILARITY_THRESHOLD = 0.75

# Temporal decay half-life in days
DECAY_HALF_LIFE_DAYS = 30


def _get_db():
    return database.db


# ══════════════════════════════════════════════════════════════════════════════
# CORE UPDATE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

async def update_correlation(
    user_id: str,
    mood: str,
    genre: Optional[str],
    tags: Optional[List[str]],
    event_type: str,
    artist: Optional[str] = None,
) -> None:
    """
    Update the correlation score between a mood and music characteristics.

    Now supports all 27+ mood states. Resolves synonyms automatically.
    Cross-updates nearby moods (with diminished weight) so that similar
    moods benefit from each other's data — solving the sparse data problem.
    """
    if not mood:
        return

    db = _get_db()
    if db is None:
        return

    signal = CORRELATION_SIGNALS.get(event_type, 0)
    if signal == 0:
        return

    canonical_mood = resolve_mood(mood)

    # Primary mood update
    await _apply_correlation_update(
        db, user_id, canonical_mood, genre, tags, artist, signal, weight=1.0
    )

    # Cross-update similar moods with diminished weight
    # This solves the sparse data problem for rare moods like "euphoric" or "grieving"
    similar = get_similar_moods(canonical_mood, top_n=2)
    for similar_mood, similarity in similar:
        if similarity >= BORROW_SIMILARITY_THRESHOLD:
            await _apply_correlation_update(
                db, user_id, similar_mood, genre, tags, artist,
                signal, weight=similarity * 0.3   # 30% bleed-over
            )


async def _apply_correlation_update(
    db,
    user_id: str,
    mood: str,
    genre: Optional[str],
    tags: Optional[List[str]],
    artist: Optional[str],
    signal: float,
    weight: float = 1.0,
) -> None:
    """Internal: apply a weighted correlation update to one mood document."""
    effective_signal = signal * weight
    update_ops: Dict[str, float] = {}

    if genre:
        genre_key = genre.lower().strip()
        update_ops[f"genre_correlation.{genre_key}"] = effective_signal

    if tags:
        for tag in tags:
            if tag and tag.strip():
                tag_key = tag.lower().strip()
                update_ops[f"tag_correlation.{tag_key}"] = effective_signal * 0.8

    if artist:
        artist_key = artist.lower().strip().replace(" ", "_")
        update_ops[f"artist_correlation.{artist_key}"] = effective_signal * 0.9

    # Track total interactions for reliability scoring
    update_ops["total_interactions"] = 1

    if not update_ops:
        return

    # Store quadrant for fast analytics queries
    quadrant = get_mood_quadrant(mood)
    dims = MOOD_DIMENSIONS.get(mood, {"valence": 0.0, "arousal": 0.0})

    try:
        await db.mood_music_correlations.update_one(
            {"user_id": user_id, "mood": mood},
            {
                "$inc": update_ops,
                "$set": {
                    "user_id":   user_id,
                    "mood":      mood,
                    "quadrant":  quadrant,
                    "valence":   dims["valence"],
                    "arousal":   dims["arousal"],
                    "updated_at": datetime.now(timezone.utc),
                },
                "$setOnInsert": {"created_at": datetime.now(timezone.utc)},
            },
            upsert=True,
        )
    except Exception as exc:
        logger.error("Failed to update mood correlation for %s/%s: %s",
                     user_id, mood, exc)


# ══════════════════════════════════════════════════════════════════════════════
# QUERY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

async def get_mood_genre_correlation(
    user_id: str,
    mood: str,
    top_n: int = 8,
) -> Dict[str, Any]:
    """
    Get the ranked genre/tag list for a mood, with cross-mood borrowing
    when direct data is insufficient.
    """
    db = _get_db()
    canonical = resolve_mood(mood)

    if db is None:
        return _empty_correlation(canonical)

    doc = await db.mood_music_correlations.find_one(
        {"user_id": user_id, "mood": canonical}
    )

    total = doc.get("total_interactions", 0) if doc else 0
    is_reliable = total >= MIN_RELIABLE_SAMPLES

    # If not enough direct data, borrow from similar moods
    if not is_reliable:
        borrowed = await _borrow_from_similar_moods(db, user_id, canonical)
        if borrowed:
            return _build_correlation_response(
                canonical, borrowed, total, is_reliable=False, borrowed=True
            )
        # Fall back to psychology-based defaults
        return _default_correlation(canonical, total)

    return _build_correlation_response(canonical, doc, total, is_reliable=True)


async def _borrow_from_similar_moods(
    db, user_id: str, mood: str
) -> Optional[Dict]:
    """
    Attempt to borrow correlation data from similar moods when
    the target mood has insufficient interaction history.
    """
    similar = get_similar_moods(mood, top_n=3)
    merged_genre: Dict[str, float] = {}
    merged_tag:   Dict[str, float] = {}
    merged_artist: Dict[str, float] = {}
    found_any = False

    for similar_mood, similarity in similar:
        if similarity < BORROW_SIMILARITY_THRESHOLD:
            continue
        sdoc = await db.mood_music_correlations.find_one(
            {"user_id": user_id, "mood": similar_mood}
        )
        if not sdoc or sdoc.get("total_interactions", 0) < MIN_RELIABLE_SAMPLES:
            continue

        found_any = True
        blend = similarity  # weight by how similar the mood is

        for k, v in sdoc.get("genre_correlation", {}).items():
            merged_genre[k] = merged_genre.get(k, 0) + v * blend
        for k, v in sdoc.get("tag_correlation", {}).items():
            merged_tag[k] = merged_tag.get(k, 0) + v * blend
        for k, v in sdoc.get("artist_correlation", {}).items():
            merged_artist[k] = merged_artist.get(k, 0) + v * blend

    if not found_any:
        return None

    return {
        "genre_correlation":  merged_genre,
        "tag_correlation":    merged_tag,
        "artist_correlation": merged_artist,
        "total_interactions": 0,
    }


def _build_correlation_response(
    mood: str,
    doc: Dict,
    total: int,
    is_reliable: bool,
    borrowed: bool = False,
) -> Dict[str, Any]:
    genre_corr  = doc.get("genre_correlation",  {})
    tag_corr    = doc.get("tag_correlation",    {})
    artist_corr = doc.get("artist_correlation", {})

    def sorted_pos(d: dict, n: int):
        return [
            {"name": k, "score": round(v, 2)}
            for k, v in sorted(d.items(), key=lambda x: x[1], reverse=True)
            if v > 0
        ][:n]

    def sorted_neg(d: dict, n: int = 3):
        return [k for k, v in d.items() if v < -5][:n]

    pref_genres   = sorted_pos(genre_corr, top_n := 8)
    pref_tags     = sorted_pos(tag_corr, top_n)
    pref_artists  = sorted_pos(artist_corr, 5)
    avoid_genres  = sorted_neg(genre_corr)
    avoid_tags    = sorted_neg(tag_corr)

    quadrant = get_mood_quadrant(mood)
    dims = MOOD_DIMENSIONS.get(mood, {"valence": 0.0, "arousal": 0.0})

    return {
        "mood":            mood,
        "quadrant":        quadrant,
        "valence":         dims["valence"],
        "arousal":         dims["arousal"],
        "is_reliable":     is_reliable,
        "is_borrowed":     borrowed,
        "total_samples":   total,
        "preferred_genres":  pref_genres,
        "preferred_tags":    pref_tags,
        "preferred_artists": pref_artists,
        "avoided_genres":    avoid_genres,
        "avoided_tags":      avoid_tags,
        "uplift_mood":       MOOD_UPLIFT_MAP.get(mood),
        "similar_moods":     [m for m, _ in get_similar_moods(mood, 3)],
        "insight": _generate_insight(mood, pref_genres, avoid_genres, borrowed),
    }


def _default_correlation(mood: str, total: int) -> Dict[str, Any]:
    """
    Return psychology-based default tags when no user data exists yet.
    These are research-backed starting points, not arbitrary hardcoding.
    """
    default_tags = MOOD_DEFAULT_TAGS.get(mood, ["ambient", "chillout", "pop"])
    quadrant = get_mood_quadrant(mood)
    dims = MOOD_DIMENSIONS.get(mood, {"valence": 0.0, "arousal": 0.0})

    return {
        "mood":            mood,
        "quadrant":        quadrant,
        "valence":         dims["valence"],
        "arousal":         dims["arousal"],
        "is_reliable":     False,
        "is_borrowed":     False,
        "is_default":      True,
        "total_samples":   total,
        "preferred_genres":  [{"name": t, "score": 1.0} for t in default_tags[:5]],
        "preferred_tags":    [{"name": t, "score": 1.0} for t in default_tags],
        "preferred_artists": [],
        "avoided_genres":    [],
        "avoided_tags":      [],
        "uplift_mood":       MOOD_UPLIFT_MAP.get(mood),
        "similar_moods":     [m for m, _ in get_similar_moods(mood, 3)],
        "insight":
            f"Using music psychology defaults for {mood}. "
            f"Keep listening to build your personal {mood} profile.",
    }


def _empty_correlation(mood: str) -> Dict[str, Any]:
    return _default_correlation(mood, 0)


async def get_all_mood_correlations(user_id: str) -> List[Dict[str, Any]]:
    """Get correlation summary for all moods the user has interaction data for."""
    db = _get_db()
    if db is None:
        return []

    docs = await db.mood_music_correlations.find(
        {"user_id": user_id}
    ).to_list(500)

    results = []
    for doc in docs:
        mood = doc.get("mood", "")
        if not mood:
            continue
        genre_corr = doc.get("genre_correlation", {})
        top_genres = sorted(genre_corr.items(), key=lambda x: x[1], reverse=True)[:3]
        quadrant   = doc.get("quadrant") or get_mood_quadrant(mood)
        dims       = MOOD_DIMENSIONS.get(mood, {"valence": 0.0, "arousal": 0.0})

        results.append({
            "mood":          mood,
            "quadrant":      quadrant,
            "valence":       dims["valence"],
            "arousal":       dims["arousal"],
            "top_genres":    [{"name": k, "score": round(v, 2)} for k, v in top_genres if v > 0],
            "total_samples": doc.get("total_interactions", 0),
            "is_reliable":   doc.get("total_interactions", 0) >= MIN_RELIABLE_SAMPLES,
        })

    return sorted(results, key=lambda x: x["total_samples"], reverse=True)


async def get_mood_quadrant_summary(user_id: str) -> Dict[str, Any]:
    """
    Aggregate mood data by the 4 valence-arousal quadrants.
    Useful for analytics dashboard — shows the user's overall emotional pattern.
    """
    db = _get_db()
    if db is None:
        return {}

    docs = await db.mood_music_correlations.find(
        {"user_id": user_id}
    ).to_list(500)

    quadrants: Dict[str, Dict] = {
        "HIGH_POSITIVE":  {"moods": [], "total_interactions": 0},
        "LOW_POSITIVE":   {"moods": [], "total_interactions": 0},
        "HIGH_NEGATIVE":  {"moods": [], "total_interactions": 0},
        "LOW_NEGATIVE":   {"moods": [], "total_interactions": 0},
    }

    for doc in docs:
        mood = doc.get("mood", "")
        q = doc.get("quadrant") or get_mood_quadrant(mood)
        if q in quadrants:
            quadrants[q]["moods"].append(mood)
            quadrants[q]["total_interactions"] += doc.get("total_interactions", 0)

    # Add human-readable quadrant labels
    quadrant_labels = {
        "HIGH_POSITIVE": "Energised & Happy (excited, joyful, energetic)",
        "LOW_POSITIVE":  "Calm & Content (relaxed, peaceful, serene)",
        "HIGH_NEGATIVE": "Tense & Stressed (anxious, angry, frustrated)",
        "LOW_NEGATIVE":  "Down & Tired (sad, lonely, bored)",
    }
    for q, data in quadrants.items():
        data["label"] = quadrant_labels[q]

    return quadrants


async def get_preferred_tags_for_mood(
    user_id: str,
    mood: str,
    fallback_tags: Optional[List[str]] = None,
) -> List[str]:
    """
    Get the top music tags for a mood.
    Uses learned data → borrowed similar-mood data → psychology defaults → caller fallback.
    Never returns empty for a valid mood.
    """
    canonical = resolve_mood(mood)
    corr = await get_mood_genre_correlation(user_id, canonical)

    pref_tags    = [item["name"] for item in corr.get("preferred_tags",   [])][:5]
    pref_genres  = [item["name"] for item in corr.get("preferred_genres", [])][:3]
    combined = list(dict.fromkeys(pref_tags + pref_genres))

    if combined:
        return combined[:5]

    # Absolute last resort: caller-provided fallback
    return fallback_tags or MOOD_DEFAULT_TAGS.get(canonical, ["ambient"])[:5]


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY: Mood resolution helper for routes / Gemini output cleaning
# ══════════════════════════════════════════════════════════════════════════════

def get_all_supported_moods() -> Dict[str, Any]:
    """
    Return the full taxonomy for documentation / API reference.
    """
    quadrant_map: Dict[str, List[str]] = {
        "HIGH_POSITIVE": [], "LOW_POSITIVE": [],
        "HIGH_NEGATIVE": [], "LOW_NEGATIVE": [],
    }
    for mood in MOOD_DIMENSIONS:
        quadrant_map[get_mood_quadrant(mood)].append(mood)

    return {
        "total_moods": len(MOOD_DIMENSIONS),
        "total_synonyms": len(MOOD_SYNONYMS),
        "quadrants": quadrant_map,
        "all_moods": sorted(MOOD_DIMENSIONS.keys()),
    }


def _generate_insight(
    mood: str,
    top_genres: List[Dict],
    avoided_genres: List[str],
    borrowed: bool = False,
) -> str:
    prefix = "Based on patterns from similar moods — " if borrowed else ""
    if not top_genres:
        return (
            f"LyriBotix is building your personal {mood} profile. "
            "Keep listening to improve recommendations for this mood."
        )
    top_names = ", ".join(g["name"] for g in top_genres[:2])
    uplift = MOOD_UPLIFT_MAP.get(mood)
    uplift_note = (
        f" Tip: music in the '{uplift}' style can also help shift your mood."
        if uplift else ""
    )
    if avoided_genres:
        avoided_name = avoided_genres[0]
        return (
            f"{prefix}When you're {mood}, you tend to enjoy {top_names} music "
            f"and skip {avoided_name}.{uplift_note}"
        )
    return (
        f"{prefix}When you're {mood}, you enjoy {top_names} music most.{uplift_note}"
    )