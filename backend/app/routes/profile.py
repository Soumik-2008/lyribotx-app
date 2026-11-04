"""
LyriBotix - Profile Route
GET /profile/music
"""

from fastapi import APIRouter, Depends
from app.dependencies import get_current_user
from app.services.personalization_service import get_user_profile_summary

router = APIRouter()


@router.get("/music")
async def get_music_profile(current_user=Depends(get_current_user)):
    user_id = str(current_user["_id"])
    return await get_user_profile_summary(user_id)
