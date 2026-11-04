"""
LyriBotix – ML Routes

GET  /ml/music-dna              — User's behavioral Music DNA profile
GET  /ml/recommendations        — Full ML pipeline recommendations
POST /ml/interaction            — Record extended interaction with ML learning
GET  /ml/mood-correlations      — Learned mood-to-music correlations
GET  /ml/preference-profile     — User's full taste profile (affinities)
GET  /ml/taste-profile          — User's taste profile (alias)
GET  /ml/chat-interests         — Extracted interests from chat history
GET  /ml/search-patterns        — Patterns from search history
POST /ml/analyze-mood           — Standalone mood analysis (merged from /ai/)
"""

import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from app.dependencies import get_current_user
from app.schemas.schemas import ExtendedInteractionRequest, MoodAnalysisRequest
from app.services.ai_service import analyze_mood_only
from ml.user_profile_builder import get_music_dna as _get_dna, build_music_dna
from ml.recommendation_engine import run_recommendation_pipeline
from ml.interaction_tracker import record_extended_interaction
from ml.preference_trainer import get_taste_profile, train_from_interaction
from ml.mood_correlation_engine import (
    get_mood_genre_correlation,
    get_all_mood_correlations,
    update_correlation,
)
from ml.chat_interest_analyzer import analyze_chat_interests
from ml.search_tracker import get_search_patterns

logger = logging.getLogger("lyribotix.ml")
router = APIRouter()


@router.get("/music-dna")
async def get_music_dna(
    refresh: bool = Query(False, description="Force rebuild DNA from scratch"),
    current_user=Depends(get_current_user),
):
    """
    Get the user's Music DNA profile.
    Returns behavioral scores across 8 data-driven dimensions.
    """
    user_id = str(current_user["_id"])

    if refresh:
        dna = await build_music_dna(user_id)
    else:
        dna = await _get_dna(user_id)

    dna.pop("_id", None)
    return dna


@router.get("/recommendations")
async def ml_recommendations(
    mood: str = Query("calm"),
    limit: int = Query(10, ge=1, le=30),
    current_user=Depends(get_current_user),
):
    """
    Full ML pipeline recommendations.
    Runs: Taste Profile → Music DNA → Mood Correlation → JioSaavn → 7-Dimension Scoring.
    """
    user_id = str(current_user["_id"])

    result = await run_recommendation_pipeline(
        user_id=user_id,
        mood=mood,
        limit=limit,
    )

    return {
        "songs": result["songs"],
        "mood": result["mood"],
        "context_summary": result.get("context_summary", ""),
        "dna_summary": result.get("dna_summary", {}),
        "total_candidates": result.get("total_candidates", 0),
        "ranked_count": result.get("ranked_count", 0),
    }


@router.post("/interaction")
async def track_extended_interaction_route(
    payload: ExtendedInteractionRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(get_current_user),
):
    """
    Record an extended interaction with completion rate and listen time.
    Automatically triggers preference training and mood correlation via
    the interaction tracker's ML learning pipeline.
    """
    user_id = str(current_user["_id"])

    # Record the interaction (this auto-triggers ML learning)
    result = await record_extended_interaction(
        user_id=user_id,
        event_type=payload.event_type,
        song_id=payload.song_id,
        song_title=payload.song_title,
        artist=payload.artist,
        genre=payload.genre,
        mood=payload.mood,
        completion_rate=payload.completion_rate,
        listen_time_seconds=payload.listen_time_seconds,
        session_id=payload.session_id,
        search_query=payload.search_query,
        tags=payload.tags,
    )

    return {"status": "recorded", "event": payload.event_type}


@router.get("/mood-correlations")
async def get_mood_correlations(
    mood: Optional[str] = Query(None, description="Filter by specific mood"),
    current_user=Depends(get_current_user),
):
    """
    Get learned mood-to-music correlation data.
    If mood is specified, returns detail for that mood.
    Otherwise returns all moods summary.
    """
    user_id = str(current_user["_id"])

    if mood:
        return await get_mood_genre_correlation(user_id, mood)
    else:
        return await get_all_mood_correlations(user_id)


@router.get("/preference-profile")
async def get_preference_profile_route(current_user=Depends(get_current_user)):
    """Get the user's full preference/taste profile (genre/artist/tag affinities)."""
    user_id = str(current_user["_id"])
    return await get_taste_profile(user_id)


@router.get("/taste-profile")
async def get_taste_profile_route(current_user=Depends(get_current_user)):
    """
    Get the user's dynamic taste profile.
    Shows learned genre, artist, and tag affinities with temporal decay.
    """
    user_id = str(current_user["_id"])
    return await get_taste_profile(user_id)


@router.get("/chat-interests")
async def get_chat_interests(current_user=Depends(get_current_user)):
    """
    Get extracted interests from chat history analysis.
    Shows recurring genres, activities, languages, and mood distribution.
    """
    user_id = str(current_user["_id"])
    return await analyze_chat_interests(user_id)


@router.get("/search-patterns")
async def get_search_patterns_route(current_user=Depends(get_current_user)):
    """
    Get patterns from the user's search history.
    Shows top search terms and recent queries.
    """
    user_id = str(current_user["_id"])
    return await get_search_patterns(user_id)


@router.post("/analyze-mood")
async def analyze_mood(
    payload: MoodAnalysisRequest,
    _=Depends(get_current_user),
):
    """
    Standalone mood analysis from text.
    Uses Gemini AI with keyword-based fallback.
    (Merged from /ai/analyze-mood)
    """
    try:
        result = await analyze_mood_only(payload.text)
        return result
    except Exception as exc:
        logger.error("Mood analysis failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc))
