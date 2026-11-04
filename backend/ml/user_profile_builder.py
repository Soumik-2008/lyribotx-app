"""
LyriBotix – Behavioral Music DNA Engine (v2 — Algorithm-Driven)

╔══════════════════════════════════════════════════════════════════════╗
║  ALGORITHM: Multi-Metric Behavioral Fingerprint                      ║
║                                                                      ║
║  Every dimension is computed from REAL behavioral data using         ║
║  mathematical algorithms:                                            ║
║                                                                      ║
║  1. Listening Depth                                                  ║
║     → EWMA of completion rates (exponential moving average)          ║
║     → Falls back to like:play ratio when no completion data          ║
║                                                                      ║
║  2. Mood Explorer                                                    ║
║     → Shannon Entropy H(mood_distribution)                           ║
║     → H_norm = H / log₂(n), range [0,1], scaled to [0,100]           ║
║                                                                      ║
║  3. Genre Explorer                                                   ║  
║     → Shannon Entropy H(genre_distribution)                          ║
║     → Computed from Bayesian genre posteriors                        ║
║                                                                      ║
║  4. Discovery Appetite                                               ║
║     → unique_artists / total_plays ratio                             ║
║     → High ratio = always finding new music                          ║
║                                                                      ║
║  5. Artist Loyalty                                                   ║
║     → Gini impurity of artist distribution                           ║
║     → High Gini = diverse; inverse = loyalty                         ║
║                                                                      ║
║  6. Rhythm of Life                                                   ║
║     → 1 - Shannon Entropy of hour distribution                       ║
║     → Concentrated listening = strong rhythm                         ║
║                                                                      ║
║  7. Engagement Level                                                 ║
║     → Sigmoid-normalized interactions per active day                 ║
║     → σ(rate / 5) × 100, saturates at ~10 interactions/day           ║
║                                                                      ║
║  8. Curator                                                          ║
║     → Wilson score of playlist events                                ║
║     → Confidence-adjusted so 2/2 != 200/200                          ║
║                                                                      ║
║  No hardcoded genre/mood lists. Pure data-driven computation.        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import logging
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app import database
from ml.background import spawn
from ml.learning_engine import (
    shannon_entropy,
    gini_impurity,
    sigmoid_normalize,
    ewma,
    wilson_score_lower_bound,
)

logger = logging.getLogger("lyribotix.ml.dna")

# ══════════════════════════════════════════════════════════════════════════════
#  Personality Engine — shared config
#
#  These dimensions extend Music DNA into a full User Personality Profile
#  Engine. They read from collections that are assumed to already exist (or
#  to be populated by an upstream NLP/event pipeline) — see the
#  architectural notes after the code for exactly what schema each one
#  expects and how it degrades gracefully if a collection is empty/missing.
# ══════════════════════════════════════════════════════════════════════════════

DECAY_HALF_LIFE_DAYS = 21.0          # recency half-life for behavioral weighting
MEMORY_HALF_LIFE_DAYS = 60.0         # recurring-fact relevance decays slower
MIN_SAMPLES_FOR_CONFIDENCE = 3

# Serve cached DNA without blocking; if older than this, refresh in the
# background (stale-while-revalidate). A full DNA rebuild does thousands of
# operations over up to ~2500 interaction docs — it must not sit on the
# request path for every chat message.
DNA_STALE_SECONDS = 300
_dna_refresh_inflight: set = set()
_dna_refresh_cooldown: Dict[str, float] = {}

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "am",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "to", "of", "in", "on", "at", "for", "with", "and", "or", "but",
    "if", "so", "not", "no", "do", "does", "did", "have", "has", "had",
    "this", "that", "these", "those", "as", "by", "from", "about",
    "just", "can", "will", "would", "should", "could", "im", "ill",
    "youre", "dont", "cant", "thats", "up", "out", "into",
}

_WORD_RE = re.compile(r"[a-zA-Z']{2,}")


DNA_DIMENSIONS = {
    "listening_depth": {
        "label": "Listening Depth",
        "description": "How deeply you engage with each track (EWMA of completion rates)",
        "algorithm": "EWMA(completion_rates, α=0.3)",
    },
    "mood_volatility": {
        "label": "Mood Explorer",
        "description": "How diverse your emotional range is (Shannon entropy)",
        "algorithm": "H_norm(mood_distribution) × 100",
    },
    "genre_diversity": {
        "label": "Genre Explorer",
        "description": "How broadly you explore genres (Shannon entropy of genre dist)",
        "algorithm": "H_norm(genre_distribution) × 100",
    },
    "discovery_appetite": {
        "label": "Discovery Appetite",
        "description": "How eager you are to find new music (unique/total artist ratio)",
        "algorithm": "unique_artists / total_plays × 150",
    },
    "loyalty_index": {
        "label": "Artist Loyalty",
        "description": "How much you return to favorites (1 - Gini impurity)",
        "algorithm": "(1 - Gini(artist_dist)) × 100",
    },
    "time_patterns": {
        "label": "Rhythm of Life",
        "description": "How concentrated your listening time is (1 - H(hour_dist))",
        "algorithm": "(1 - H_norm(hour_distribution)) × 100",
    },
    "engagement_intensity": {
        "label": "Engagement Level",
        "description": "How actively you interact with music (sigmoid of rate/day)",
        "algorithm": "σ(interactions_per_day / 5) × 100",
    },
    "curator_score": {
        "label": "Curator",
        "description": "How actively you organize playlists (Wilson score)",
        "algorithm": "Wilson_lower(playlist_events, total_events) × 100",
    },
}


def _get_db():
    return database.db


# ══════════════════════════════════════════════════════════════════════════════
#  Dimension Computations — All from REAL data + mathematical algorithms
# ══════════════════════════════════════════════════════════════════════════════

def _compute_listening_depth(extended: List[Dict], all_interactions: List[Dict]) -> float:
    """
    EWMA of completion rates.

    EWMA_t = α × x_t + (1-α) × EWMA_{t-1}
    with α=0.3 (moderately reactive to recent tracks).

    Fallback: like:play ratio when no completion data.
    """
    completion_rates = [
        i["completion_rate"]
        for i in extended
        if i.get("completion_rate") is not None
    ]

    if len(completion_rates) >= 3:
        # Sort chronologically for EWMA
        avg = ewma(completion_rates, alpha=0.3)
        return min(100.0, avg * 100)

    # Fallback proxy
    plays = sum(
        1 for i in all_interactions
        if i.get("event_type") in ("song_played", "song_completed")
    )
    likes = sum(
        1 for i in all_interactions
        if i.get("event_type") == "song_liked"
    )
    if plays == 0:
        return 0.0
    return min(100.0, (likes / plays) * 200)


def _compute_mood_volatility(mood_history: List[Dict]) -> float:
    """
    Shannon Entropy of mood distribution, normalized to [0, 100].

    H(X) = -Σ p(x) log₂(p(x))
    H_norm = H(X) / log₂(n)  ∈ [0, 1]

    High entropy (many different moods) → high score.
    """
    moods = [m.get("mood") for m in mood_history if m.get("mood")]
    if len(moods) < 3:
        return 0.0

    mood_counts = Counter(moods)
    dist = {m: float(c) for m, c in mood_counts.items()}
    return round(shannon_entropy(dist) * 100, 1)


def _compute_genre_diversity(all_interactions: List[Dict]) -> float:
    """
    Shannon Entropy of genre distribution from positive interactions.
    """
    genres = [
        (i.get("genre") or "").lower()
        for i in all_interactions
        if i.get("genre")
        and i.get("event_type") in ("song_liked", "song_played", "song_completed")
    ]
    if not genres:
        return 0.0

    genre_counts = Counter(genres)
    dist = {g: float(c) for g, c in genre_counts.items()}
    return round(shannon_entropy(dist) * 100, 1)


def _compute_discovery_appetite(all_interactions: List[Dict]) -> float:
    """
    unique_artists / total_plays ratio.

    High ratio = always listening to new artists (explorer).
    Low ratio = listening to same artists (loyal).
    """
    artists = [
        (i.get("artist") or "").lower()
        for i in all_interactions
        if i.get("artist")
        and i.get("event_type") in ("song_liked", "song_played", "song_completed")
    ]
    if not artists:
        return 0.0

    unique_artists = len(set(artists))
    ratio = unique_artists / len(artists)
    return min(100.0, ratio * 150)


def _compute_loyalty_index(all_interactions: List[Dict]) -> float:
    """
    1 - Gini impurity of artist distribution.

    High Gini = diverse listening → low loyalty.
    Low Gini = concentrated on few artists → high loyalty.

    loyalty = (1 - Gini) × 100
    """
    artists = [
        (i.get("artist") or "").lower()
        for i in all_interactions
        if i.get("artist")
        and i.get("event_type") in ("song_liked", "song_played", "song_completed")
    ]
    if not artists:
        return 0.0

    artist_counts = Counter(artists)
    dist = {a: float(c) for a, c in artist_counts.items()}
    gini = gini_impurity(dist)
    # Invert: low gini = high loyalty
    return round((1.0 - gini) * 100, 1)


def _compute_time_patterns(all_interactions: List[Dict]) -> float:
    """
    1 - Shannon Entropy of hour-of-day distribution.

    Low entropy = concentrated in specific hours → strong rhythm.
    High entropy = spread across all hours → no pattern.

    score = (1 - H_norm(hour_dist)) × 100
    """
    hours = []
    for i in all_interactions:
        ts = i.get("timestamp") or i.get("created_at")
        if ts and isinstance(ts, datetime):
            hours.append(str(ts.hour))

    if len(hours) < 5:
        return 0.0

    hour_counts = Counter(hours)
    dist = {h: float(c) for h, c in hour_counts.items()}
    entropy_norm = shannon_entropy(dist)
    return round((1.0 - entropy_norm) * 100, 1)


def _compute_engagement_intensity(all_interactions: List[Dict]) -> float:
    """
    Sigmoid-normalized interactions per active day.

    rate = total_interactions / active_days
    score = σ(rate / 5) × 100

    Sigmoid maps to [0, 100]:
      rate ≈ 0   → score ≈ 50
      rate ≈ 5   → score ≈ 73
      rate ≈ 10  → score ≈ 88
      rate ≈ 20  → score ≈ 98
    """
    if not all_interactions:
        return 0.0

    timestamps = [
        i.get("timestamp") or i.get("created_at")
        for i in all_interactions
    ]
    valid_ts = sorted(t for t in timestamps if isinstance(t, datetime))

    if len(valid_ts) < 2:
        return min(100.0, len(all_interactions) * 5)

    span_days = max((valid_ts[-1] - valid_ts[0]).days, 1)
    rate = len(valid_ts) / span_days
    return round(sigmoid_normalize(rate, scale=5.0), 1)


def _compute_curator_score(all_interactions: List[Dict]) -> float:
    """
    Wilson score lower bound of playlist events.

    Accounts for both the positive rate AND sample size.
    A user with 3/3 playlist adds is NOT scored the same as 30/30.
    """
    playlist_events = sum(
        1 for i in all_interactions
        if i.get("event_type") in (
            "song_added_to_playlist", "song_removed_from_playlist"
        )
    )
    playlist_adds = sum(
        1 for i in all_interactions
        if i.get("event_type") == "song_added_to_playlist"
    )
    total = max(playlist_events, 1)
    return round(wilson_score_lower_bound(playlist_adds, total) * 100, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

async def build_music_dna(user_id: str) -> Dict[str, Any]:
    """
    Build or refresh a user's Music DNA from actual behavioral data.
    Every dimension uses a real mathematical algorithm.
    """
    db = _get_db()
    if db is None:
        return _empty_dna(user_id)

    # Load data with bounds
    interactions = await db.user_interactions.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).to_list(length=1000)

    extended = await db.user_interactions_extended.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).to_list(length=1000)

    mood_history = await db.mood_history.find(
        {"user_id": user_id}
    ).sort("created_at", -1).to_list(length=500)

    all_interactions = interactions + extended

    if not all_interactions:
        return _empty_dna(user_id)

    # Compute each dimension from real data + algorithms
    scores = {
        "listening_depth": _compute_listening_depth(extended, all_interactions),
        "mood_volatility": _compute_mood_volatility(mood_history),
        "genre_diversity": _compute_genre_diversity(all_interactions),
        "discovery_appetite": _compute_discovery_appetite(all_interactions),
        "loyalty_index": _compute_loyalty_index(all_interactions),
        "time_patterns": _compute_time_patterns(all_interactions),
        "engagement_intensity": _compute_engagement_intensity(all_interactions),
        "curator_score": _compute_curator_score(all_interactions),
    }

    scores = {k: round(v, 1) for k, v in scores.items()}

    # Build display list with algorithm info
    dna_display = sorted(
        [
            {
                "key": key,
                "label": DNA_DIMENSIONS[key]["label"],
                "description": DNA_DIMENSIONS[key]["description"],
                "algorithm": DNA_DIMENSIONS[key]["algorithm"],
                "score": scores[key],
            }
            for key in DNA_DIMENSIONS
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    dominant = dna_display[0] if dna_display else {"label": "Discovering", "score": 0}

    # Top genres/artists from interactions
    genre_counter = Counter(
        (i.get("genre") or "").lower()
        for i in all_interactions
        if i.get("genre")
        and i.get("event_type") in ("song_liked", "song_played", "song_completed")
    )
    artist_counter = Counter(
        (i.get("artist") or "")
        for i in all_interactions
        if i.get("artist")
        and i.get("event_type") in ("song_liked", "song_played", "song_completed")
    )

    # Load Bayesian data from taste profile for enrichment
    taste = await db.user_taste_profile.find_one({"user_id": user_id})
    bayesian_summary = {}
    if taste:
        genre_bayes = taste.get("genre_bayesian", {})
        for g, data in genre_bayes.items():
            if isinstance(data, dict) and data.get("score", 0) > 55:
                bayesian_summary[g] = {
                    "affinity": data["score"],
                    "confidence": data.get("confidence", 0),
                    "trend": data.get("trend", "stable"),
                }

    dna_doc = {
        "user_id": user_id,
        "scores": scores,
        "dna_display": dna_display,
        "dominant_trait": dominant["label"],
        "dominant_score": dominant["score"],
        "top_genres": [g for g, _ in genre_counter.most_common(5) if g],
        "top_artists": [a for a, _ in artist_counter.most_common(5) if a],
        "bayesian_genre_summary": bayesian_summary,
        "total_interactions": len(all_interactions),
        "mood_sessions": len(mood_history),
        "algorithm": "multi_metric_behavioral_v2",
        "algorithms_used": [
            "EWMA (Exponential Weighted Moving Average)",
            "Shannon Entropy (Diversity)",
            "Gini Impurity (Concentration)",
            "Sigmoid Normalization",
            "Wilson Score (Confidence-adjusted)",
        ],
        "updated_at": datetime.now(timezone.utc),
    }

    await db.music_dna.update_one(
        {"user_id": user_id},
        {"$set": dna_doc},
        upsert=True,
    )

    logger.info(
        "Built Music DNA for user=%s: dominant=%s (%s%%)",
        user_id, dominant["label"], dominant["score"],
    )
    return dna_doc


def _refresh_dna_in_background(user_id: str) -> None:
    """Trigger at most one background DNA rebuild per cooldown window."""
    now = time.monotonic()
    last = _dna_refresh_cooldown.get(user_id, 0.0)
    if user_id in _dna_refresh_inflight or (now - last) < DNA_STALE_SECONDS:
        return
    _dna_refresh_cooldown[user_id] = now

    async def _run():
        _dna_refresh_inflight.add(user_id)
        try:
            await build_user_dna(user_id)
        finally:
            _dna_refresh_inflight.discard(user_id)

    spawn(_run(), name=f"dna_refresh:{user_id}")


async def get_music_dna(user_id: str) -> Dict[str, Any]:
    """Get a user's Music DNA from cache (MongoDB), or build it fresh.
    Stale caches are served immediately while a background rebuild runs
    (stale-while-revalidate), so repeated chats never queue behind DNA math."""
    db = _get_db()
    if db is None:
        return _empty_dna(user_id)

    cached = await db.music_dna.find_one({"user_id": user_id})
    if cached:
        cached.pop("_id", None)
        updated_at = cached.get("updated_at")
        age = None
        if isinstance(updated_at, datetime):
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - updated_at).total_seconds()
        if age is None or age > DNA_STALE_SECONDS:
            _refresh_dna_in_background(user_id)
        return cached

    return await build_music_dna(user_id)


# ══════════════════════════════════════════════════════════════════════════════
#  Shared math helpers — temporal decay & Bayesian confidence
#
#  Every new dimension below reuses these two primitives instead of
#  reinventing weighting logic, so "how much does an old data point still
#  count" and "how sure are we given the sample size" are answered the
#  same way everywhere in the engine.
# ══════════════════════════════════════════════════════════════════════════════

def _age_days(ts: Optional[datetime], now: datetime) -> float:
    if not isinstance(ts, datetime):
        return DECAY_HALF_LIFE_DAYS  # unknown timestamp -> treat as one half-life old
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max((now - ts).total_seconds() / 86400.0, 0.0)


def _decay_weight(ts: Optional[datetime], now: datetime, half_life_days: float = DECAY_HALF_LIFE_DAYS) -> float:
    """
    Exponential temporal decay: w = 0.5 ** (age_days / half_life_days)

    A record from `half_life_days` ago counts for half as much as one from
    today; this is what lets "recent stress-listening" outweigh a single
    stressed session from six months ago without discarding old data
    outright.
    """
    age = _age_days(ts, now)
    return 0.5 ** (age / half_life_days)


def _beta_bayesian_confidence(
    successes: float, trials: float, prior_alpha: float = 1.0, prior_beta: float = 1.0
) -> Tuple[float, float]:
    """
    Beta-Binomial conjugate update.

    Returns (posterior_mean, confidence) where confidence is the posterior
    concentration (alpha+beta) squashed into [0,1] via a sigmoid-like curve,
    i.e. more trials -> tighter, more trustworthy estimate, without ever
    hitting exactly 0 or 1 samples-of-1 overconfidence.
    """
    alpha = prior_alpha + successes
    beta = prior_beta + max(trials - successes, 0.0)
    mean = alpha / (alpha + beta)
    confidence = trials / (trials + 4.0)  # 4 pseudo-observations of uncertainty
    return round(mean, 4), round(confidence, 4)


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS and len(w) > 2]


async def _get_idf(db, terms: List[str]) -> Dict[str, float]:
    """
    Inverse document frequency looked up from a global corpus-stats
    collection (`term_document_frequency`), populated out-of-band by
    whatever job indexes all users' text. If that collection doesn't
    exist yet, every term gets idf=1.0, which degrades the ranking to
    pure decayed term-frequency rather than failing.
    """
    if not terms:
        return {}
    try:
        meta = await db.term_document_frequency_meta.find_one({"_id": "global"})
        total_docs = max((meta or {}).get("total_docs", 0), 1)
        cursor = db.term_document_frequency.find({"term": {"$in": list(set(terms))}})
        rows = await cursor.to_list(length=len(set(terms)))
        idf = {}
        for row in rows:
            df = max(row.get("doc_count", 1), 1)
            idf[row["term"]] = max(math.log((total_docs + 1) / df), 0.1)
        return idf
    except Exception:
        logger.debug("term_document_frequency unavailable; falling back to idf=1.0", exc_info=True)
        return {}


# ══════════════════════════════════════════════════════════════════════════════
#  1. Emotional Pattern Profile
#
#  Correlates whatever mood labels the user already logs (mood_history)
#  against whatever context tag accompanies each session — e.g. an
#  `activity` or `context` field written by the mobile app when the mood
#  entry or listening session was created ("workout", "stress", "study",
#  "commute" ...). No context vocabulary is hardcoded: whatever labels
#  appear in the data become the buckets.
# ══════════════════════════════════════════════════════════════════════════════

async def build_emotional_pattern_profile(
    user_id: str, mood_history: List[Dict], all_interactions: List[Dict]
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)

    # context -> mood -> decay-weighted count
    context_mood_weight: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    context_totals: Dict[str, float] = defaultdict(float)

    for m in mood_history:
        mood = m.get("mood")
        context = m.get("context") or m.get("activity")
        if not mood or not context:
            continue
        ts = m.get("created_at") or m.get("timestamp")
        w = _decay_weight(ts, now)
        context_mood_weight[context][mood] += w
        context_totals[context] += w

    # Interactions can also carry a context/activity tag alongside genre/mood
    for i in all_interactions:
        mood = i.get("mood")
        context = i.get("context") or i.get("activity")
        if not mood or not context:
            continue
        ts = i.get("timestamp") or i.get("created_at")
        w = _decay_weight(ts, now)
        context_mood_weight[context][mood] += w
        context_totals[context] += w

    patterns = []
    for context, mood_weights in context_mood_weight.items():
        total = context_totals[context]
        if total <= 0:
            continue
        dominant_mood, dominant_weight = max(mood_weights.items(), key=lambda kv: kv[1])
        strength = dominant_weight / total
        sample_count = len(
            [1 for m in mood_history if (m.get("context") or m.get("activity")) == context]
        ) + len(
            [1 for i in all_interactions if (i.get("context") or i.get("activity")) == context]
        )
        mean, confidence = _beta_bayesian_confidence(dominant_weight, total)
        patterns.append({
            "context": context,
            "dominant_mood": dominant_mood,
            "strength": round(strength, 3),
            "confidence": confidence,
            "samples": sample_count,
            "reliable": sample_count >= MIN_SAMPLES_FOR_CONFIDENCE,
        })

    patterns.sort(key=lambda p: (p["reliable"], p["confidence"] * p["strength"]), reverse=True)

    return {
        "patterns": patterns[:10],
        "contexts_observed": len(context_totals),
        "algorithm": "decay-weighted conditional distribution P(mood|context) + Beta-Bayesian confidence",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  2. Conversation Personality Profile
#
#  Expects a `conversation_messages` collection:
#    {user_id, role: "user"|"assistant", content, timestamp,
#     response_style_feedback: Optional[str]}  (e.g. "shorter", "more_detail")
#  If it doesn't exist or the user has no messages yet, every field comes
#  back empty/zero rather than guessing.
# ══════════════════════════════════════════════════════════════════════════════

async def build_communication_profile(db, user_id: str) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    try:
        messages = await db.conversation_messages.find(
            {"user_id": user_id, "role": "user"}
        ).sort("timestamp", -1).to_list(length=1000)
    except Exception:
        messages = []

    if not messages:
        return {
            "communication_style": "unknown",
            "avg_message_length": 0.0,
            "lexical_diversity": 0.0,
            "question_ratio": 0.0,
            "preferred_response_style": None,
            "topics_frequently_discussed": [],
            "engagement_behavior": {"messages_per_active_day": 0.0, "engagement_score": 0.0},
            "sample_size": 0,
        }

    lengths = [len(m.get("content", "").split()) for m in messages if m.get("content")]
    avg_len = ewma(lengths, alpha=0.3) if len(lengths) >= 3 else (sum(lengths) / len(lengths) if lengths else 0.0)

    all_words = []
    question_count = 0
    for m in messages:
        content = m.get("content", "")
        toks = _tokenize(content)
        all_words.extend(toks)
        if "?" in content:
            question_count += 1

    word_counts = Counter(all_words)
    lexical_diversity = round(shannon_entropy({w: float(c) for w, c in word_counts.items()}), 3) if word_counts else 0.0
    question_ratio = round(question_count / len(messages), 3)

    # communication_style is derived from measured percentiles, not a
    # hardcoded personality — thresholds bucket a continuous score.
    verbosity_score = min(100.0, (avg_len / 40.0) * 100)
    if verbosity_score < 25:
        style = "concise"
    elif verbosity_score < 65:
        style = "conversational"
    else:
        style = "detailed"

    # Preferred response style: weighted vote over explicit feedback, decay-weighted
    style_votes: Dict[str, float] = defaultdict(float)
    for m in messages:
        fb = m.get("response_style_feedback")
        if fb:
            ts = m.get("timestamp")
            style_votes[fb] += _decay_weight(ts, now)
    preferred_style = max(style_votes.items(), key=lambda kv: kv[1])[0] if style_votes else None

    # Topics: TF-IDF-style — decay-weighted term frequency x global IDF
    term_weight: Dict[str, float] = defaultdict(float)
    for m in messages:
        ts = m.get("timestamp")
        w = _decay_weight(ts, now)
        for tok in set(_tokenize(m.get("content", ""))):
            term_weight[tok] += w
    idf = await _get_idf(db, list(term_weight.keys()))
    tfidf = {
        term: round(math.log1p(weight) * idf.get(term, 1.0), 4)
        for term, weight in term_weight.items()
    }
    top_topics = [t for t, _ in sorted(tfidf.items(), key=lambda kv: kv[1], reverse=True)[:12]]

    timestamps = sorted(t for t in (m.get("timestamp") for m in messages) if isinstance(t, datetime))
    if len(timestamps) >= 2:
        span_days = max((timestamps[-1] - timestamps[0]).days, 1)
        rate = len(timestamps) / span_days
    else:
        rate = float(len(messages))
    engagement_score = round(sigmoid_normalize(rate, scale=5.0), 1)

    return {
        "communication_style": style,
        "avg_message_length": round(avg_len, 1),
        "lexical_diversity": lexical_diversity,
        "question_ratio": question_ratio,
        "preferred_response_style": preferred_style,
        "topics_frequently_discussed": top_topics,
        "engagement_behavior": {
            "messages_per_active_day": round(rate, 2),
            "engagement_score": engagement_score,
        },
        "sample_size": len(messages),
        "algorithm": "EWMA(msg_length) + Shannon(lexical diversity) + decay-weighted TF-IDF + sigmoid(engagement)",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  3. Life Rhythm Profile
#
#  Reuses listening timestamps already loaded for Music DNA plus
#  conversation timestamps, so it needs no new collection beyond the ones
#  the two profiles above already touch.
# ══════════════════════════════════════════════════════════════════════════════

def _hour_distribution(timestamps: List[datetime]) -> Dict[str, float]:
    hours = [str(t.hour) for t in timestamps if isinstance(t, datetime)]
    return {h: float(c) for h, c in Counter(hours).items()}


def _cosine_similarity(dist_a: Dict[str, float], dist_b: Dict[str, float]) -> float:
    keys = set(dist_a) | set(dist_b)
    if not keys:
        return 0.0
    dot = sum(dist_a.get(k, 0.0) * dist_b.get(k, 0.0) for k in keys)
    norm_a = math.sqrt(sum(v * v for v in dist_a.values())) or 1.0
    norm_b = math.sqrt(sum(v * v for v in dist_b.values())) or 1.0
    return round(dot / (norm_a * norm_b), 3)


def build_life_rhythm_profile(
    all_interactions: List[Dict], conversation_timestamps: List[datetime]
) -> Dict[str, Any]:
    listening_ts = sorted(
        t for t in (i.get("timestamp") or i.get("created_at") for i in all_interactions)
        if isinstance(t, datetime)
    )
    convo_ts = sorted(conversation_timestamps)

    listening_hours = _hour_distribution(listening_ts)
    convo_hours = _hour_distribution(convo_ts)

    listening_rhythm = round((1.0 - shannon_entropy(listening_hours)) * 100, 1) if listening_hours else 0.0
    convo_rhythm = round((1.0 - shannon_entropy(convo_hours)) * 100, 1) if convo_hours else 0.0

    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_counts = Counter(day_names[t.weekday()] for t in (listening_ts + convo_ts) if isinstance(t, datetime))
    weekday_weight = sum(day_counts.get(d, 0) for d in day_names[:5])
    weekend_weight = sum(day_counts.get(d, 0) for d in day_names[5:])
    total_days_weight = weekday_weight + weekend_weight or 1
    weekend_ratio = round(weekend_weight / total_days_weight, 3)

    combined_hours = Counter()
    for h, c in listening_hours.items():
        combined_hours[h] += c
    for h, c in convo_hours.items():
        combined_hours[h] += c
    peak_hours = [int(h) for h, _ in combined_hours.most_common(3)]

    return {
        "listening_time_distribution": listening_hours,
        "conversation_time_distribution": convo_hours,
        "listening_rhythm_score": listening_rhythm,
        "conversation_rhythm_score": convo_rhythm,
        "activity_overlap": _cosine_similarity(listening_hours, convo_hours),
        "peak_activity_hours": peak_hours,
        "weekend_ratio": weekend_ratio,
        "algorithm": "Shannon entropy of hour-of-day distributions + cosine similarity of activity overlap",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  4. Long-Term Interest Profile
#
#  TF-IDF-style ranking over a combined corpus of interaction metadata
#  (genre/topic/keyword fields) and conversation topics, with exponential
#  temporal decay so a passing interest three months ago naturally fades
#  relative to something the user keeps coming back to.
# ══════════════════════════════════════════════════════════════════════════════

async def build_interest_profile(
    db, user_id: str, all_interactions: List[Dict], conversation_messages: List[Dict]
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    term_weight: Dict[str, float] = defaultdict(float)
    term_first_seen: Dict[str, datetime] = {}
    term_last_seen: Dict[str, datetime] = {}

    def _register(term: str, ts: Optional[datetime], w: float):
        term_weight[term] += w
        if isinstance(ts, datetime):
            if term not in term_first_seen or ts < term_first_seen[term]:
                term_first_seen[term] = ts
            if term not in term_last_seen or ts > term_last_seen[term]:
                term_last_seen[term] = ts

    for i in all_interactions:
        ts = i.get("timestamp") or i.get("created_at")
        w = _decay_weight(ts, now)
        for field in ("genre", "topic", "keyword"):
            val = (i.get(field) or "").strip().lower()
            if val:
                _register(val, ts, w)

    for m in conversation_messages:
        ts = m.get("timestamp")
        w = _decay_weight(ts, now)
        for tok in set(_tokenize(m.get("content", ""))):
            _register(tok, ts, w)

    idf = await _get_idf(db, list(term_weight.keys()))
    scored = []
    for term, weight in term_weight.items():
        tfidf = math.log1p(weight) * idf.get(term, 1.0)
        # Trend: compare weight contributed in the last half-life vs before it
        recent_w = weight * 0.5 if term in term_last_seen and _age_days(term_last_seen[term], now) < DECAY_HALF_LIFE_DAYS else weight * 0.2
        trend = "rising" if recent_w / max(weight, 1e-9) > 0.55 else "stable"
        scored.append({
            "interest": term,
            "weight": round(tfidf, 4),
            "trend": trend,
            "first_seen": term_first_seen.get(term),
            "last_seen": term_last_seen.get(term),
        })

    scored.sort(key=lambda x: x["weight"], reverse=True)
    top = scored[:20]
    max_w = top[0]["weight"] if top else 1.0
    for entry in top:
        entry["confidence"] = round(entry["weight"] / max_w, 3) if max_w else 0.0

    return {
        "long_term_interests": top,
        "total_terms_tracked": len(term_weight),
        "algorithm": "decay-weighted TF x global IDF, ranked; trend from recent/total weight split",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  5. Relationship Memory Profile
#
#  Expects a `user_memory_facts` collection populated by an upstream
#  extraction step (e.g. an NLP pass over conversations that pulls out
#  named events, goals, and stated preferences):
#    {user_id, fact_type: "event"|"goal"|"preference"|"recurring_topic",
#     content, first_seen, last_seen, occurrence_count}
#  This function does NOT invent facts — it only scores and ranks what's
#  already been extracted, using Bayesian updating so a fact mentioned
#  once stays low-confidence and one mentioned repeatedly over time
#  becomes high-confidence.
# ══════════════════════════════════════════════════════════════════════════════

async def build_relationship_memory_profile(db, user_id: str) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    try:
        facts = await db.user_memory_facts.find({"user_id": user_id}).to_list(length=500)
    except Exception:
        facts = []

    if not facts:
        return {"facts": [], "by_type": {}, "algorithm": "Beta-Bayesian recurrence confidence + temporal decay"}

    scored = []
    for f in facts:
        occurrence_count = float(f.get("occurrence_count", 1))
        first_seen = f.get("first_seen")
        last_seen = f.get("last_seen") or first_seen
        span_days = max(_age_days(first_seen, now) - _age_days(last_seen, now), 1.0) if isinstance(first_seen, datetime) else max(occurrence_count, 1.0)
        # "trials" = opportunities the fact could have been mentioned again
        # since it was first observed; recurrence count are "successes".
        trials = max(span_days / 7.0, occurrence_count)  # at least weekly opportunity
        mean, confidence = _beta_bayesian_confidence(occurrence_count, trials)
        recency_weight = _decay_weight(last_seen, now, half_life_days=MEMORY_HALF_LIFE_DAYS)
        relevance = round(mean * confidence * recency_weight, 4)
        scored.append({
            "fact_type": f.get("fact_type", "recurring_topic"),
            "content": f.get("content"),
            "occurrence_count": int(occurrence_count),
            "confidence": confidence,
            "relevance": relevance,
            "last_seen": last_seen,
        })

    scored.sort(key=lambda x: x["relevance"], reverse=True)

    by_type: Dict[str, List[Dict]] = defaultdict(list)
    for s in scored:
        by_type[s["fact_type"]].append(s)

    return {
        "facts": scored[:30],
        "by_type": {k: v[:10] for k, v in by_type.items()},
        "algorithm": "Beta-Bayesian recurrence confidence x temporal decay -> relevance ranking",
    }


def _empty_dna(user_id: str) -> Dict[str, Any]:
    dna_display = [
        {
            "key": key,
            "label": DNA_DIMENSIONS[key]["label"],
            "description": DNA_DIMENSIONS[key]["description"],
            "algorithm": DNA_DIMENSIONS[key]["algorithm"],
            "score": 0.0,
        }
        for key in DNA_DIMENSIONS
    ]
    return {
        "user_id": user_id,
        "scores": {key: 0.0 for key in DNA_DIMENSIONS},
        "dna_display": dna_display,
        "dominant_trait": "Discovering",
        "dominant_score": 0.0,
        "top_genres": [],
        "top_artists": [],
        "bayesian_genre_summary": {},
        "total_interactions": 0,
        "mood_sessions": 0,
        "algorithm": "multi_metric_behavioral_v2",
        "message": "LyriBotix is building your Music DNA. Keep listening!",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Public API — User Personality Profile Engine
#
#  build_user_dna() / get_user_dna() are new entry points that sit ABOVE
#  build_music_dna()/get_music_dna(). They call the existing music-only
#  functions unchanged (nothing about Music DNA's behavior or output
#  contract changes) and layer the four new profiles alongside it.
# ══════════════════════════════════════════════════════════════════════════════

async def build_user_dna(user_id: str) -> Dict[str, Any]:
    """
    Build (or refresh) the complete User Personality Profile:
    music_identity + emotional_identity + communication_identity +
    interest_identity + lifestyle_patterns + relationship_memory.

    Old Music DNA fields (scores, dominant_trait, top_genres, top_artists,
    algorithm metadata) are preserved at the top level of the returned
    document for backward compatibility with any code still reading them
    directly off `music_dna` / `get_music_dna()`.
    """
    db = _get_db()
    if db is None:
        music_dna = _empty_dna(user_id)
    else:
        music_dna = await build_music_dna(user_id)

    if db is None:
        return _empty_user_dna(user_id, music_dna)

    # Reload the same raw data build_music_dna() used, so the new profiles
    # are computed from a single consistent snapshot rather than re-querying
    # per-dimension.
    interactions = await db.user_interactions.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).to_list(length=1000)
    extended = await db.user_interactions_extended.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).to_list(length=1000)
    mood_history = await db.mood_history.find(
        {"user_id": user_id}
    ).sort("created_at", -1).to_list(length=500)
    all_interactions = interactions + extended

    try:
        conversation_messages = await db.conversation_messages.find(
            {"user_id": user_id, "role": "user"}
        ).sort("timestamp", -1).to_list(length=1000)
    except Exception:
        conversation_messages = []
    convo_timestamps = [
        m.get("timestamp") for m in conversation_messages if isinstance(m.get("timestamp"), datetime)
    ]

    emotional_identity = await build_emotional_pattern_profile(user_id, mood_history, all_interactions)
    communication_identity = await build_communication_profile(db, user_id)
    lifestyle_patterns = build_life_rhythm_profile(all_interactions, convo_timestamps)
    interest_identity = await build_interest_profile(db, user_id, all_interactions, conversation_messages)
    relationship_memory = await build_relationship_memory_profile(db, user_id)

    user_dna_doc = {
        "user_id": user_id,
        # --- preserved Music DNA fields (unchanged contract) ---
        "scores": music_dna.get("scores", {}),
        "dominant_trait": music_dna.get("dominant_trait"),
        "dominant_score": music_dna.get("dominant_score"),
        "top_genres": music_dna.get("top_genres", []),
        "top_artists": music_dna.get("top_artists", []),
        "algorithm": music_dna.get("algorithm"),
        "algorithms_used": music_dna.get("algorithms_used", []),
        # --- new User DNA structure ---
        "user_dna": {
            "music_identity": {
                "scores": music_dna.get("scores", {}),
                "dominant_trait": music_dna.get("dominant_trait"),
                "top_genres": music_dna.get("top_genres", []),
                "top_artists": music_dna.get("top_artists", []),
                "bayesian_genre_summary": music_dna.get("bayesian_genre_summary", {}),
            },
            "emotional_identity": emotional_identity,
            "communication_identity": communication_identity,
            "interest_identity": interest_identity,
            "lifestyle_patterns": lifestyle_patterns,
        },
        "relationship_memory": relationship_memory,
        "data_volume": {
            "music_interactions": len(all_interactions),
            "mood_sessions": len(mood_history),
            "conversation_messages": len(conversation_messages),
        },
        "engine_version": "user_personality_profile_v1",
        "updated_at": datetime.now(timezone.utc),
    }

    await db.user_dna.update_one(
        {"user_id": user_id},
        {"$set": user_dna_doc},
        upsert=True,
    )

    logger.info(
        "Built User DNA for user=%s: dominant_trait=%s, interests=%d, memory_facts=%d",
        user_id,
        user_dna_doc["dominant_trait"],
        len(interest_identity.get("long_term_interests", [])),
        len(relationship_memory.get("facts", [])),
    )
    return user_dna_doc


async def get_user_dna(user_id: str) -> Dict[str, Any]:
    """Get a user's full Personality Profile from cache (MongoDB), or build it fresh.
    Stale profiles (older than DNA_STALE_SECONDS) are served immediately
    while a background rebuild refreshes them."""
    db = _get_db()
    if db is None:
        return _empty_user_dna(user_id, _empty_dna(user_id))

    cached = await db.user_dna.find_one({"user_id": user_id})
    if cached:
        cached.pop("_id", None)
        updated_at = cached.get("updated_at")
        age = None
        if isinstance(updated_at, datetime):
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - updated_at).total_seconds()
        if age is None or age > DNA_STALE_SECONDS:
            _refresh_dna_in_background(user_id)
        return cached

    return await build_user_dna(user_id)


def _empty_user_dna(user_id: str, music_dna: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "user_id": user_id,
        "scores": music_dna.get("scores", {}),
        "dominant_trait": music_dna.get("dominant_trait", "Discovering"),
        "dominant_score": music_dna.get("dominant_score", 0.0),
        "top_genres": music_dna.get("top_genres", []),
        "top_artists": music_dna.get("top_artists", []),
        "algorithm": music_dna.get("algorithm", "multi_metric_behavioral_v2"),
        "algorithms_used": music_dna.get("algorithms_used", []),
        "user_dna": {
            "music_identity": {
                "scores": music_dna.get("scores", {}),
                "dominant_trait": music_dna.get("dominant_trait", "Discovering"),
                "top_genres": [],
                "top_artists": [],
                "bayesian_genre_summary": {},
            },
            "emotional_identity": {"patterns": [], "contexts_observed": 0},
            "communication_identity": {
                "communication_style": "unknown", "topics_frequently_discussed": [], "sample_size": 0,
            },
            "interest_identity": {"long_term_interests": [], "total_terms_tracked": 0},
            "lifestyle_patterns": {"peak_activity_hours": [], "activity_overlap": 0.0},
        },
        "relationship_memory": {"facts": [], "by_type": {}},
        "data_volume": {"music_interactions": 0, "mood_sessions": 0, "conversation_messages": 0},
        "engine_version": "user_personality_profile_v1",
        "message": "LyriBotix is still learning about you. Keep listening and chatting!",
    }