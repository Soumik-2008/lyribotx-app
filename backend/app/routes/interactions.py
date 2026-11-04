"""
LyriBotix - Interactions & Feedback Routes
POST /interactions/track
POST /feedback/song
"""

import logging

from fastapi import APIRouter, Depends, status

from app.dependencies import get_current_user
from app.schemas.schemas import InteractionRequest, SongFeedbackRequest
from app.services.personalization_service import record_interaction

logger = logging.getLogger("lyribotix.interactions")
router = APIRouter()

# Feedback → event_type mapping
FEEDBACK_EVENT_MAP = {
    "like":    "song_liked",
    "dislike": "song_disliked",
    "skip":    "song_skipped",
}


@router.post("/track", status_code=status.HTTP_201_CREATED)
async def track_interaction(
    payload: InteractionRequest,
    current_user=Depends(get_current_user),
):
    user_id = str(current_user["_id"])
    await record_interaction(
        user_id=user_id,
        event_type=payload.event_type,
        song_id=payload.song_id,
        song_title=payload.song_title,
        artist=payload.artist,
        genre=payload.genre,
        mood=payload.mood,
    )
    return {"status": "recorded"}


@router.post("/feedback/song", status_code=status.HTTP_201_CREATED)
async def song_feedback(
    payload: SongFeedbackRequest,
    current_user=Depends(get_current_user),
):
    user_id    = str(current_user["_id"])
    event_type = FEEDBACK_EVENT_MAP[payload.feedback]
    await record_interaction(
        user_id=user_id,
        event_type=event_type,
        song_id=payload.song_id,
        song_title=payload.song_title,
        artist=payload.artist,
        genre=payload.genre,
        mood=payload.mood,
    )
    logger.info(f"Song feedback: user={user_id} song={payload.song_id} type={payload.feedback}")
    return {"status": "feedback recorded", "event": event_type}
