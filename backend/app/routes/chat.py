"""
LyriBotix - Chat Routes

POST /chat/message  - Send a chat message, get AI-analyzed mood + personalized songs
GET  /chat/history  - Get chat history for authenticated user

Learning triggers on every chat message:
  1. Preference trainer (extracted genres/artists from Gemini analysis)
  2. Mood correlation update
  3. Search recording (if Gemini extracted a search query)
  4. Chat interest analysis (every 10th message)
  5. DNA rebuild (periodic)
"""

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.schemas.schemas import ChatRequest
from app.services.ai_service import analyze_chat_message
from app.middleware.rate_limiter import rate_limit_by_user
from ml.recommendation_engine import run_recommendation_pipeline
from ml.user_profile_builder import get_music_dna, build_music_dna, get_user_dna
from ml.preference_trainer import get_taste_profile, train_from_interaction
from ml.mood_correlation_engine import update_correlation
from ml.search_tracker import record_search
from ml.chat_interest_analyzer import analyze_chat_interests

logger = logging.getLogger("lyribotix.chat")
router = APIRouter(tags=["Chat"])
settings = get_settings()


async def _trigger_chat_learning(
    user_id: str,
    analysis: dict,
    message_count: int,
) -> None:
    """Background task: trigger ML learning from chat context."""
    try:
        mood = analysis.get("mood", "")
        genre = analysis.get("genre", "")
        artist = analysis.get("artist", "")
        tags = analysis.get("recommended_tags", [])

        response_style = analysis.get("response_style") or None
        conversation_goal = analysis.get("conversation_goal") or None
        emotion_analysis = analysis.get("emotion_analysis") or {}
        emotion = emotion_analysis.get("primary_emotion") or None

        # Train preference from extracted genres/artists
        if genre or artist:
            await train_from_interaction(
                user_id=user_id,
                event_type="chat_interest",
                genre=genre or None,
                artist=artist or None,
                tags=tags,
                mood=mood or None,
                topic=conversation_goal,
                response_style=response_style,
                emotion=emotion,
            )

        # Log conversation-level signal for style/topic learning
        if response_style or conversation_goal or emotion:
            await train_from_interaction(
                user_id=user_id,
                event_type="conversation_positive",
                mood=mood or None,
                topic=conversation_goal,
                response_style=response_style,
                emotion=emotion,
            )

        # Update mood correlation if we have mood + genre
        if mood and genre:
            await update_correlation(
                user_id=user_id,
                mood=mood,
                genre=genre,
                tags=tags,
                event_type="mood_detected",
                artist=artist or None,
            )

        # Record search query if Gemini extracted one
        search_query = analysis.get("search_query", "")
        if search_query:
            await record_search(user_id, search_query)

        # Analyze chat interests every 10th message
        if message_count % 10 == 0 and message_count > 0:
            await analyze_chat_interests(user_id)

        # Rebuild DNA periodically (every 5th message)
        if message_count % 5 == 0:
            await build_music_dna(user_id)

    except Exception:
        logger.warning("Chat learning trigger failed for user %s", user_id, exc_info=True)


@router.post("/message")
async def send_message(
    payload: ChatRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(get_current_user),
    db=Depends(get_db),
):
    user_id = str(current_user["_id"])

    # Chat is the most expensive route (Gemini call + full ML pipeline per
    # request) - rate limit per authenticated user using RATE_LIMIT_CHAT.
    rate_limit_by_user("chat_message", settings.RATE_LIMIT_CHAT, 60)(user_id)

    try:
        # Load recent chat history for context
        previous_chats = (
            await db.chat_history.find({"user_id": user_id})
            .sort("created_at", -1)
            .limit(8)
            .to_list(length=8)
        )

        user_preferences = await db.user_preferences.find_one({"user_id": user_id}) or {}

        # Load Music DNA, preference profile, and user personality context
        music_dna = None
        preference_profile = None
        relationship_memory = None
        communication_profile = None
        try:
            music_dna = await get_music_dna(user_id)
            preference_profile = await get_taste_profile(user_id)
            user_dna = await get_user_dna(user_id)
            relationship_memory = user_dna.get("relationship_memory")
            communication_profile = (
                user_dna.get("user_dna", {}).get("communication_identity")
            )
        except Exception:
            logger.warning("Could not load ML context for chat (user=%s)", user_id, exc_info=True)

        # Analyze message with full personalization context
        try:
            analysis = await analyze_chat_message(
                message=payload.message,
                chat_history=list(reversed(previous_chats)),
                user_preferences=user_preferences,
                music_dna=music_dna,
                preference_profile=preference_profile,
                relationship_memory=relationship_memory,
                communication_profile=communication_profile,
            )
        except Exception as e:
            logger.error("AI Service Error (user=%s): %s", user_id, e)
            raise HTTPException(status_code=502, detail="The AI service is temporarily unavailable.")

        # Use ML recommendation pipeline for personalized song recommendations
        songs = []
        try:
            pipeline_result = await run_recommendation_pipeline(
                user_id=user_id,
                analysis_context=analysis,
                limit=8,
            )
            songs = pipeline_result.get("songs", [])
        except Exception as exc:
            logger.warning("ML pipeline failed (user=%s): %s", user_id, exc)
            raise HTTPException(status_code=502, detail="Music retrieval is temporarily unavailable.")

        user_time = datetime.now(timezone.utc)
        ai_time = user_time + timedelta(milliseconds=1)

        # Store user message
        await db.chat_history.insert_one({
            "user_id": user_id,
            "role": "user",
            "content": payload.message,
            "created_at": user_time,
        })

        # Store AI response
        await db.chat_history.insert_one({
            "user_id": user_id,
            "role": "assistant",
            "content": analysis.get("reply", ""),
            "mood": analysis.get("mood", "calm"),
            "songs": songs,
            "created_at": ai_time,
        })

        # Store mood entry
        await db.mood_history.insert_one({
            "user_id": user_id,
            "mood": analysis.get("mood", "calm"),
            "confidence": analysis.get("confidence", 0.75),
            "method": analysis.get("method", "gemini"),
            "tags": analysis.get("recommended_tags", []),
            "created_at": user_time,
        })

        # Persist memory_candidates to user_memory_facts. Gemini may extract
        # facts worth remembering (goals, events, preferences) so
        # build_relationship_memory_profile() can score/surface them later.
        for cand in analysis.get("memory_candidates", []):
            info = cand.get("information", "").strip()
            if not info:
                continue
            await db.user_memory_facts.update_one(
                {"user_id": user_id, "content": info},
                {
                    "$set": {
                        "last_seen": user_time,
                        "fact_type": cand.get("category", "general"),
                        "importance": cand.get("importance", "medium"),
                    },
                    "$inc": {"occurrence_count": 1},
                    "$setOnInsert": {
                        "user_id": user_id,
                        "content": info,
                        "first_seen": user_time,
                    },
                },
                upsert=True,
            )

        # Count messages for periodic learning triggers
        message_count = await db.chat_history.count_documents(
            {"user_id": user_id, "role": "user"}
        )

        # Trigger ML learning in background (non-blocking)
        background_tasks.add_task(
            _trigger_chat_learning,
            user_id,
            analysis,
            message_count,
        )

        return {
            "reply": analysis.get("reply", "Here are some songs for your mood."),
            "mood": analysis.get("mood", "calm"),
            "confidence": analysis.get("confidence", 0.75),
            "reason": analysis.get("recommendation_reason", ""),
            "recommended_tags": analysis.get("recommended_tags", []),
            "recommendation_reason": analysis.get("recommendation_reason", ""),
            "songs": songs,
            "timestamp": user_time.isoformat(),
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Chat route error (user=%s)", user_id)
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your message. Please try again.",
        )


@router.get("/history")
async def get_chat_history(
    limit: int = 20,
    current_user=Depends(get_current_user),
    db=Depends(get_db),
):
    """Returns the last N chat messages for the authenticated user."""
    user_id = str(current_user["_id"])
    bounded_limit = min(limit, 100)

    docs = (
        await db.chat_history.find({"user_id": user_id})
        .sort("created_at", -1)
        .limit(bounded_limit)
        .to_list(length=bounded_limit)
    )

    history = []
    for doc in reversed(docs):
        created_at = doc.get("created_at")
        if hasattr(created_at, "isoformat"):
            created_at_str = created_at.isoformat()
        elif isinstance(created_at, str):
            created_at_str = created_at
        else:
            created_at_str = None

        history.append({
            "role": doc.get("role", "user"),
            "content": doc.get("content", ""),
            "mood": doc.get("mood"),
            "songs": doc.get("songs", []),
            "created_at": created_at_str,
        })

    logger.info("Returning %d chat history messages for user %s", len(history), user_id)
    return history
