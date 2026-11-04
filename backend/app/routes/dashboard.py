"""
LyriBotix - Dashboard Routes
GET /dashboard/stats
GET /dashboard/mood-history
GET /dashboard/user-insights
"""

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_current_user
from app.schemas.schemas import DashboardStats, MoodHistoryPoint, UserInsights
from app.services.dashboard_service import (
    get_dashboard_stats,
    get_mood_history,
    get_user_insights,
)

router = APIRouter()


@router.get("/stats", response_model=DashboardStats)
async def stats(current_user=Depends(get_current_user)):
    return await get_dashboard_stats(str(current_user["_id"]))


@router.get("/mood-history", response_model=list[MoodHistoryPoint])
async def mood_history(
    days: int = Query(30, ge=1, le=90),
    current_user=Depends(get_current_user),
):
    return await get_mood_history(str(current_user["_id"]), days=days)


@router.get("/user-insights", response_model=UserInsights)
async def user_insights(current_user=Depends(get_current_user)):
    return await get_user_insights(str(current_user["_id"]))
