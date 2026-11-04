"""
LyriBotix – Music Routes

GET /music/recommendations?mood=calm  — Personalized recommendations via ML pipeline
GET /music/search?query=lofi          — Search tracks, record search for learning
GET /music/track/{id}                 — Get single track
GET /music/mood-mix                   — Curated mood-based playlists
GET /music/popular                    — Trending tracks
"""

import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status

from app.dependencies import get_current_user
from app.schemas.schemas import SongOut
from app.services.music_service import (
    get_recommendations_by_mood,
    get_track_by_id,
    get_popular_tracks,
    search_tracks,
    get_mood_mix_playlists,
)
from ml.recommendation_engine import run_recommendation_pipeline
from ml.ranking_engine import rank_songs_advanced
from ml.search_tracker import record_search

logger = logging.getLogger("lyribotix.music")
router = APIRouter()

VALID_MOODS = {
    "happy", "sad", "calm", "energetic", "romantic",
    "angry", "stressed", "focused", "relaxed", "motivated",
}


@router.get("/recommendations", response_model=list[SongOut])
async def recommendations(
    mood: str = Query("calm"),
    limit: int = Query(10, ge=1, le=30),
    current_user=Depends(get_current_user),
):
    """Get personalized music recommendations via the ML pipeline."""
    if mood not in VALID_MOODS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid mood. Choose from: {', '.join(VALID_MOODS)}",
        )
    user_id = str(current_user["_id"])

    # Use ML pipeline with unified signature
    try:
        result = await run_recommendation_pipeline(
            user_id=user_id,
            mood=mood,
            limit=limit,
        )
        return result["songs"]
    except Exception as exc:
        logger.warning("ML pipeline failed in recommendations route: %s", exc)

    # Fallback: basic fetch + ranking
    raw_songs = await get_recommendations_by_mood(mood=mood, limit=limit + 5)
    ranked = await rank_songs_advanced(user_id, raw_songs, mood)
    return ranked[:limit]


@router.get("/search", response_model=list[SongOut])
async def search(
    query: str = Query(..., min_length=1, max_length=100),
    limit: int = Query(10, ge=1, le=30),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user=Depends(get_current_user),
):
    """Search for tracks. Records search for preference learning."""
    user_id = str(current_user["_id"])
    results = await search_tracks(query, limit=limit)

    # Record search for preference learning (non-blocking)
    background_tasks.add_task(record_search, user_id, query, len(results))

    return results


@router.get("/track/{track_id}", response_model=SongOut)
async def get_track(track_id: str, _=Depends(get_current_user)):
    """Get a single track by ID."""
    track = await get_track_by_id(track_id)
    if not track:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Track not found.",
        )
    return track


@router.get("/popular", response_model=list[SongOut])
async def popular_tracks(
    limit: int = Query(10, ge=1, le=30),
    _=Depends(get_current_user),
):
    """Get trending tracks."""
    return await get_popular_tracks(limit=limit)


@router.get("/mood-mix")
async def mood_mix(current_user=Depends(get_current_user)):
    """Get curated mood-based playlist previews."""
    user_id = str(current_user["_id"])
    return await get_mood_mix_playlists(user_id=user_id)
