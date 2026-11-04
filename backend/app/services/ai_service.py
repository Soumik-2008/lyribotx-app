"""
LyriBotix – AI Service (Gemini Integration)

Handles all Gemini AI interactions:
  - Companion-level chat message analysis: emotional reasoning, intent
    classification, conversation-goal detection, memory extraction,
    music-context extraction, and natural reply generation
  - Mood-only analysis (thin wrapper over the above)
  - Rule-based fallback (intent + reply + recommend decision, not just
    mood) for when Gemini is unavailable

Uses the Gemini REST API with proper timeout from settings.

BACKWARD COMPATIBILITY:
  analyze_chat_message() still returns every field the original version
  returned (reply, mood, intent, language, artist, genre, activity,
  tempo, energy, search_query, confidence, recommended_tags,
  recommendation_reason, method) at the TOP LEVEL, unchanged in meaning,
  because recommendation_engine.run_recommendation_pipeline() and its
  companion-context derivation read those keys directly off the dict it
  is handed as `analysis_context`. The new companion-reasoning fields
  (emotion_analysis, conversation_goal, user_need, response_style,
  should_recommend_music, music_context, memory_candidates,
  follow_up_question) are ADDITIVE — nothing existing had to move or be
  renamed to make room for them.
"""

import asyncio
import json
import re
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings
from ml.background import CircuitBreaker, BreakerOpenError, call_with_breaker

settings = get_settings()
logger = logging.getLogger("lyribotix.ai")

# ── Shared HTTP client & resilience ───────────────────────────────────────
# One process-wide AsyncClient: reuses the connection pool instead of
# opening fresh TCP+TLS handshakes per request (which the old
# "async with httpx.AsyncClient(...)" pattern did on every chat message,
# adding ~100-300ms latency and churn under load).
_HTTP_CLIENT: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.GEMINI_TIMEOUT),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
                keepalive_expiry=60.0,
            ),
        )
    return _HTTP_CLIENT


async def close_http_client() -> None:
    """Graceful shutdown of the shared HTTP client (called on app stop)."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
        await _HTTP_CLIENT.aclose()
    _HTTP_CLIENT = None


# Circuit breaker: after 5 consecutive Gemini failures the circuit opens
# for 30s and requests fail fast to the rule-based companion instead of
# every user paying the full timeout for a dependency that is down.
_GEMINI_BREAKER = CircuitBreaker(
    "gemini", failure_threshold=5, reset_timeout=30.0
)

# Lightweight in-process dependency health counters (surfaced via
# /health/deep). Dict is GIL-atomic per key on CPython — no locking needed
# for monotonically-increasing counters.
AI_HEALTH = {
    "gemini_successes": 0,
    "gemini_errors": 0,
    "fallbacks_used": 0,
    "last_error": "",
    "last_success_epoch": None,
    "last_failure_epoch": None,
}


def _record_gemini_success() -> None:
    AI_HEALTH["gemini_successes"] += 1
    AI_HEALTH["last_success_epoch"] = time.time()


def _record_gemini_error(exc: Exception) -> None:
    AI_HEALTH["gemini_errors"] += 1
    AI_HEALTH["last_failure_epoch"] = time.time()
    AI_HEALTH["last_error"] = f"{type(exc).__name__}: {exc}"[:300]


def _record_fallback_used(reason: str) -> None:
    """Record that the rule-based fallback served a request, so silent
    degradation becomes observable telemetry (log + counters)."""
    AI_HEALTH["fallbacks_used"] += 1
    logger.warning("AI companion degraded to fallback mode: %s", reason)


# ── Keyword Fallback Mood Detector ────────────────────────────────────────────

MOOD_KEYWORDS = {
    "happy": ["happy", "joy", "cheerful", "excited", "great", "amazing", "wonderful", "celebrate", "party", "fun"],
    "sad": ["sad", "depressed", "lonely", "heartbreak", "crying", "tears", "miss", "grief", "melancholy", "down"],
    "calm": ["calm", "peaceful", "serene", "quiet", "gentle", "soothing", "tranquil", "relax", "chill"],
    "energetic": ["energetic", "pump", "workout", "gym", "power", "intense", "adrenaline", "hype", "fire"],
    "focused": ["focus", "study", "concentrate", "work", "productive", "code", "coding", "deep work", "exam"],
    "stressed": ["stressed", "anxious", "overwhelmed", "tense", "pressure", "nervous", "burnt out"],
    "romantic": ["romantic", "love", "valentine", "crush", "date", "couple", "heart", "affection"],
    "motivated": ["motivated", "inspire", "hustle", "grind", "ambition", "goal", "success", "morning"],
    "angry": ["angry", "rage", "furious", "mad", "frustrated", "annoyed", "pissed"],
    "relaxed": ["relaxed", "lounge", "lazy", "chill", "evening", "wind down", "unwind", "cozy"],
}

MOOD_TAG_FALLBACK = {
    "happy": ["Bollywood Dance Hits", "Happy Hindi Songs", "Upbeat Punjabi Hits", "Feel Good Bollywood", "Party Hindi"],
    "sad": ["Arijit Singh Sad Songs", "Heartbreak Hindi Hits", "Dard Bhare Geet", "Sad Bollywood Melodies", "B Praak Sad"],
    "calm": ["Acoustic Hindi Hits", "Sufi Relaxing Hindi", "Arijit Singh Acoustic", "Peaceful Bollywood", "Coke Studio Calm"],
    "energetic": ["Punjabi Party Hits", "Desi Hip Hop Hits", "Bollywood Workout Songs", "Sidhu Moosewala", "Karan Aujla Hits"],
    "focused": ["Hindi Lofi Focus", "Bollywood Instrumental Flute", "Indian Classical Sitar Focus", "Study Beats Hindi", "Slowed Reverb Hindi"],
    "stressed": ["Sufi Healing Hindi", "Acoustic Peace Hindi", "Soft Bollywood Melodies", "Soulful Hindi Acoustic", "Atif Aslam Unplugged"],
    "romantic": ["Romantic Bollywood Hits", "Arijit Singh Love Songs", "Latest Romantic Hindi", "Shreya Ghoshal Romantic", "Pritam Romantic"],
    "motivated": ["Motivational Hindi Songs", "Desi Rock Hits", "Josh Bollywood Hits", "Gym Punjabi Hits", "Target Bollywood"],
    "angry": ["Desi Hip Hop Underground", "Intense Punjabi Beats", "Hard Rock Hindi", "Emiway Bantai", "DIVINE Rap"],
    "relaxed": ["Bollywood Unplugged", "Prateek Kuhad Chill", "Anuv Jain", "Ghazal Relaxing Hits", "Hindi Acoustic Lounge"],
}

# Descriptive only — never used as a "good/bad" judgment of the user,
# just to help the fallback pick an appropriate reply tone.
MOOD_VALENCE = {
    "happy": "positive", "energetic": "positive", "motivated": "positive",
    "romantic": "positive", "relaxed": "positive", "calm": "positive",
    "focused": "neutral",
    "sad": "negative", "stressed": "negative", "angry": "negative",
}


# ── Intent / Conversation-Goal Fallback Rules ─────────────────────────────────
#
# Used ONLY when Gemini is unavailable. This is deliberately separate from
# (and simpler than) recommendation_engine.SITUATION_RULES — that table
# drives music-tag selection for a request that already has a companion
# context; this one exists purely so analyze_chat_message() can still
# produce a reasonable intent/goal/should_recommend_music decision with
# zero LLM access. First matching rule wins.
INTENT_FALLBACK_RULES: List[Dict[str, Any]] = [
    {
        "keywords": ["just want to talk", "need to vent", "just listen", "not looking for advice"],
        "intent": "vent", "conversation_goal": "emotional_support", "user_need": "being_heard",
        "response_style": "concise_supportive", "should_recommend_music": False,
        "follow_up_question": "Do you want to keep talking about it, or would some quiet music help right now?",
    },
    {
        "keywords": ["lost my", "passed away", "funeral", "grieving", "miss him so much", "miss her so much"],
        "intent": "seek_comfort", "conversation_goal": "emotional_support", "user_need": "comfort",
        "response_style": "gentle_supportive", "should_recommend_music": False,
        "follow_up_question": "I'm here with you. Would it help to talk more about it, or sit with something calm?",
    },
    {
        "keywords": ["breakup", "broke up", "heartbroken"],
        "intent": "seek_comfort", "conversation_goal": "emotional_support", "user_need": "emotional_processing",
        "response_style": "gentle_supportive", "should_recommend_music": False,
        "follow_up_question": "How are you holding up today?",
    },
    {
        "keywords": ["what should i do", "advice", "should i", "help me decide"],
        "intent": "seek_advice", "conversation_goal": "advice", "user_need": "guidance",
        "response_style": "thoughtful_direct", "should_recommend_music": False,
        "follow_up_question": "Can you tell me a bit more about the situation?",
    },
    {
        "keywords": ["got the job", "we won", "passed the exam", "good news", "celebrating", "engaged", "promoted"],
        "intent": "celebrate", "conversation_goal": "celebration", "user_need": "shared_joy",
        "response_style": "warm_enthusiastic", "should_recommend_music": True,
        "follow_up_question": "That's wonderful — want a track to celebrate with?",
    },
    {
        "keywords": ["interview", "exam tomorrow", "big presentation", "nervous about"],
        "intent": "seek_motivation", "conversation_goal": "motivation", "user_need": "confidence_building",
        "response_style": "encouraging", "should_recommend_music": True,
        "follow_up_question": "Want something calm and focused, or energizing to get you pumped?",
    },
    {
        "keywords": ["studying", "need to focus", "deadline", "working on", "gym", "workout", "running"],
        "intent": "request_music", "conversation_goal": "activity_support", "user_need": "productivity",
        "response_style": "concise_supportive", "should_recommend_music": True,
        "follow_up_question": None,
    },
    {
        "keywords": ["play", "recommend", "find me", "song", "music", "artist", "track"],
        "intent": "request_music", "conversation_goal": "music_discovery", "user_need": "general_enjoyment",
        "response_style": "concise_supportive", "should_recommend_music": True,
        "follow_up_question": None,
    },
]

DEFAULT_INTENT_RESULT: Dict[str, Any] = {
    "intent": "casual_chat", "conversation_goal": "casual_conversation", "user_need": "connection",
    "response_style": "conversational", "should_recommend_music": True,
    "follow_up_question": "What's on your mind?",
}

_GOAL_REPLY_OPENERS = {
    "emotional_support": "I hear you.",
    "advice": "Let's think this through together.",
    "celebration": "That's genuinely great to hear!",
    "motivation": "You've got this.",
    "activity_support": "Got it — let's set the right mood for that.",
    "music_discovery": "Let's find something for you.",
    "casual_conversation": "Good to hear from you.",
}


def _classify_intent_fallback(message: str) -> Dict[str, Any]:
    """
    Deterministic keyword-table intent/conversation-goal classification,
    used only when Gemini is unavailable. Mirrors the shape Gemini is
    asked to return so downstream code never has to branch on `method`.
    """
    text = message.lower()
    for rule in INTENT_FALLBACK_RULES:
        if any(kw in text for kw in rule["keywords"]):
            return {k: v for k, v in rule.items() if k != "keywords"}
    return dict(DEFAULT_INTENT_RESULT)


def _fallback_mood_detect(message: str) -> Dict[str, Any]:
    """
    Keyword-based mood detection for when Gemini is unavailable.
    Provides ~80% accuracy for common mood expressions.
    Returns lower confidence to signal fallback was used.

    UNCHANGED from the original implementation — still used standalone
    by anything that only wants a mood/tags result, and reused internally
    by _fallback_companion_analyze() below rather than duplicated.
    """
    text = message.lower()
    best_mood = "calm"
    best_score = 0

    for mood, keywords in MOOD_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > best_score:
            best_score = score
            best_mood = mood

    confidence = min(0.45, best_score * 0.15)  # Never above 0.45 for fallback
    tags = MOOD_TAG_FALLBACK.get(best_mood, ["ambient", "chillout"])

    return {
        "reply": f"I sense a {best_mood} mood. Let me find some music for you.",
        "mood": best_mood,
        "intent": "",
        "language": "",
        "artist": "",
        "genre": "",
        "activity": "",
        "tempo": "",
        "energy": "",
        "search_query": "",
        "confidence": confidence,
        "recommended_tags": tags[:5],
        "recommendation_reason": f"Based on keyword analysis of your {best_mood} mood.",
        "method": "fallback",
    }


def _fallback_companion_analyze(message: str) -> Dict[str, Any]:
    """
    Companion-level fallback used when Gemini is unavailable or errors.

    Unlike the original fallback (mood + tags only), this also estimates
    intent/conversation-goal via INTENT_FALLBACK_RULES and generates a
    conversational (not purely music-focused) reply — so the pipeline
    degrades gracefully instead of collapsing into "here's your mood,
    here's a song" when the LLM is down.

    It deliberately does NOT attempt memory extraction: without an LLM
    there's no reliable way to identify what's worth remembering from
    free text, and inventing memory_candidates here would violate "no
    fake AI responses" — memory_candidates stays empty in fallback mode.
    """
    base = _fallback_mood_detect(message)
    mood = base["mood"]
    intent_result = _classify_intent_fallback(message)

    valence = MOOD_VALENCE.get(mood, "neutral")
    opener = _GOAL_REPLY_OPENERS.get(intent_result["conversation_goal"], "I'm listening.")

    if intent_result["should_recommend_music"]:
        reply = f"{opener} I picked up a {mood} feeling from what you said — want me to line up some music for it?"
    else:
        reply = f"{opener} It sounds like a {mood} moment — I'm here, no rush on the music."

    return {
        "reply": reply,
        "mood": mood,
        "emotion_analysis": {
            "primary_emotion": mood,
            "secondary_emotion": None,
            "intensity": round(min(1.0, base["confidence"] / 0.45), 2) if base["confidence"] else 0.3,
            "valence": valence,
            "trend": "unknown",
        },
        "intent": intent_result["intent"],
        "conversation_goal": intent_result["conversation_goal"],
        "user_need": intent_result["user_need"],
        "response_style": intent_result["response_style"],
        "should_recommend_music": intent_result["should_recommend_music"],
        "confidence": base["confidence"],
        "music_context": {
            "artist": "",
            "genre": "",
            "language": "",
            "activity": "",
            "tempo": "",
            "energy": "",
            "search_query": "",
            "recommended_tags": base["recommended_tags"],
        },
        "memory_candidates": [],
        "follow_up_question": intent_result["follow_up_question"],
        "recommendation_reason": base["recommendation_reason"],
        # ── flat backward-compat fields (mirrors pre-upgrade contract) ──
        "language": "", "artist": "", "genre": "", "activity": "",
        "tempo": "", "energy": "", "search_query": "",
        "recommended_tags": base["recommended_tags"],
        "emotional_state": mood,
        "activity_tags": [],
        "method": "fallback",
    }


# ── JSON Parsing ──────────────────────────────────────────────────────────────

def _safe_json_parse(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"```json|```", "", text).strip()

    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))

    raise ValueError("Gemini did not return valid JSON")


# ── Main Analysis Function ────────────────────────────────────────────────────

async def analyze_chat_message(
    message: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    user_preferences: Optional[Dict[str, Any]] = None,
    music_dna: Optional[Dict[str, Any]] = None,
    preference_profile: Optional[Dict[str, Any]] = None,
    relationship_memory: Optional[Dict[str, Any]] = None,
    communication_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Analyze a chat message as a caring companion would: read the emotional
    state and intent behind it, decide what kind of response the user
    actually needs (advice / support / motivation / celebration / casual
    chat / music), extract anything worth remembering, and only then
    decide whether music is an appropriate next step — rather than
    jumping straight to mood -> tags.

    New optional params (default None — fully backward compatible with
    every existing call site):
        relationship_memory:   output of
                                user_profile_builder.build_relationship_memory_profile()
                                (or the cached `relationship_memory` field
                                on the user_dna document) — recurring
                                facts/goals/events, so Gemini can reference
                                the user's ongoing story instead of
                                treating every message as the first.
        communication_profile: output of preference_trainer's
                                conversation_profile (preferred_style,
                                common_topics, emotional_patterns) — used
                                to adapt tone/response length to how this
                                specific user likes to be talked to.

    If Gemini fails (timeout, rate limit, API error, or is not
    configured), falls back to rule-based intent classification + a
    conversational reply + a recommend/don't-recommend decision — not
    just a mood label — so the pipeline degrades gracefully instead of
    losing its companion behavior entirely.
    """
    if not settings.GEMINI_API_KEY:
        _record_fallback_used("GEMINI_API_KEY not configured")
        return _fallback_companion_analyze(message)

    # Build personalization context for Gemini
    dna_context = _build_dna_context(music_dna)
    pref_context = _build_pref_context(preference_profile)
    memory_context = _build_memory_context(relationship_memory)
    style_context = _build_style_context(communication_profile)

    from ml.mood_correlation_engine import ALL_MOODS
    valid_moods_str = ", ".join(sorted(ALL_MOODS))

    system_prompt = f"""
You are LyriBotix AI — a caring music companion, not a search engine.

You remember the user's journey, understand their emotions, respond
naturally like a thoughtful friend would, and use music as a supportive
tool rather than immediately recommending songs. Some messages need a
song. Many need to be heard, encouraged, celebrated with, or just talked
to. Read the message the way a person who knows this user would.

Reason through the message in this order:
1. EMOTION — what is the user actually feeling right now, and how strongly?
2. INTENT — why did they send this message? (e.g. vent, seek_advice,
   seek_comfort, seek_motivation, celebrate, request_music, casual_chat)
3. CONVERSATION GOAL — what would genuinely help here: emotional_support,
   advice, celebration, motivation, activity_support, music_discovery, or
   casual_conversation?
4. USER NEED — the underlying need behind the goal (e.g. being_heard,
   guidance, confidence_building, shared_joy, productivity, connection).
5. IS MUSIC APPROPRIATE RIGHT NOW — only true when a song would genuinely
   help this specific moment, not by default. Grief, venting, and
   "I just want to talk" moments usually mean should_recommend_music=false.
6. MEMORY — is there anything in this message worth remembering for next
   time (a recurring goal, an upcoming event, a stated preference, a
   topic they clearly care about)? Only include things actually stated or
   clearly implied — never invent details.

Extract music-related details only if relevant or requested:
- emotional_tone (mood): MUST be exactly one of these states: {valid_moods_str}
- artist, genre, language, activity, tempo, energy
- search_query: a search string only if a specific artist/language/style is requested, else blank

Adapt HOW you write the reply:
- response_style should reflect what fits this message (e.g.
  concise_supportive, gentle_supportive, thoughtful_direct, warm_enthusiastic,
  encouraging, conversational) and, when a communication style profile is
  provided below, lean toward what has worked for this user before.
- Write a natural 1-3 sentence reply in that style. Reference their taste
  or history only when it's actually relevant, not as a forced callback.
- Optionally include ONE natural follow_up_question that keeps the
  conversation going — omit it (null) if the reply already stands on its own.

Return ONLY valid JSON in this exact structure:
{{
  "reply": "...",
  "mood": "calm",
  "emotion_analysis": {{
    "primary_emotion": "calm",
    "secondary_emotion": null,
    "intensity": 0.6,
    "valence": "positive",
    "trend": "stable"
  }},
  "intent": "seek_comfort",
  "conversation_goal": "emotional_support",
  "user_need": "being_heard",
  "response_style": "gentle_supportive",
  "should_recommend_music": false,
  "confidence": 0.85,
  "music_context": {{
    "artist": "",
    "genre": "",
    "language": "",
    "activity": "",
    "tempo": "",
    "energy": "",
    "search_query": "",
    "recommended_tags": ["ambient", "acoustic"]
  }},
  "memory_candidates": [
    {{"information": "has a big exam next week", "importance": "medium", "category": "event"}}
  ],
  "follow_up_question": "...",
  "recommendation_reason": "..."
}}
Use an empty list for memory_candidates when nothing is worth remembering.
"""

    history_text = ""
    if chat_history:
        recent = chat_history[-6:]
        history_text = "\n".join(
            [f"{item.get('role', 'user')}: {item.get('content', '')}" for item in recent]
        )

    preferences_text = json.dumps(user_preferences or {}, ensure_ascii=False)

    user_content = f"""
User message:
{message}

Recent chat history:
{history_text}

User Music DNA:
{dna_context or "No DNA data yet (new user)"}

User Preference Profile:
{pref_context or "No preference data yet (new user)"}

What I remember about this user (recurring facts/goals/events):
{memory_context or "Nothing on record yet — this may be early in the relationship."}

How this user likes to be talked to:
{style_context or "No conversation style data yet — default to warm and natural."}

Legacy preferences:
{preferences_text}
"""

    payload = {
        "system_instruction": {
            "parts": [{"text": system_prompt}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_content}],
            }
        ],
        "generationConfig": {
            "temperature": 0.55,
            "maxOutputTokens": 2048,
            "response_mime_type": "application/json",
        },
    }

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.GEMINI_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
    )

    # Retry with exponential backoff (transient errors only), guarded by
    # the circuit breaker so a downed dependency fails fast rather than
    # making every user wait out the timeout.
    last_exc: Optional[Exception] = None
    parsed = None
    for attempt in range(3):
        try:
            logger.info("Sending request to Gemini (%s) for: %s…", settings.GEMINI_MODEL, message[:50])
            client = _get_http_client()
            res = await call_with_breaker(_GEMINI_BREAKER, client.post, url, json=payload)
            res.raise_for_status()
            data = res.json()

            text = data["candidates"][0]["content"]["parts"][0]["text"]
            logger.info("Gemini response received successfully.")
            parsed = _safe_json_parse(text)
            _record_gemini_success()
            break
        except BreakerOpenError as exc:
            _record_gemini_error(exc)
            last_exc = exc
            break  # Circuit open — fail fast to fallback
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            # Transient network problem: retry with exponential backoff.
            _record_gemini_error(exc)
            last_exc = exc
            if attempt < 2:
                await asyncio.sleep(0.4 * (2 ** attempt))
        except (httpx.HTTPStatusError, ValueError, KeyError, IndexError) as exc:
            # Non-transient (bad status, malformed JSON, unexpected shape):
            # retrying is unlikely to help — fall back immediately.
            _record_gemini_error(exc)
            last_exc = exc
            break

    if parsed is None:
        _record_fallback_used(str(last_exc) if last_exc else "unknown error")
        return _fallback_companion_analyze(message)

    mood = str(parsed.get("mood", "calm")).lower()

    emotion_analysis_raw = parsed.get("emotion_analysis") or {}
    emotion_analysis = {
        "primary_emotion": str(emotion_analysis_raw.get("primary_emotion", mood)).lower(),
        "secondary_emotion": emotion_analysis_raw.get("secondary_emotion"),
        "intensity": float(emotion_analysis_raw.get("intensity", 0.5) or 0.5),
        "valence": emotion_analysis_raw.get("valence") or MOOD_VALENCE.get(mood, "neutral"),
        "trend": emotion_analysis_raw.get("trend", "unknown"),
    }

    music_context_raw = parsed.get("music_context") or {}
    # Backward compat: older-style flat fields on `parsed` are honored
    # too, in case a prompt-tuning pass reverts to the old flat shape.
    tags = (
        music_context_raw.get("recommended_tags")
        or parsed.get("recommended_tags")
        or ["ambient"]
    )
    music_context = {
        "artist": music_context_raw.get("artist", parsed.get("artist", "")) or "",
        "genre": music_context_raw.get("genre", parsed.get("genre", "")) or "",
        "language": music_context_raw.get("language", parsed.get("language", "")) or "",
        "activity": music_context_raw.get("activity", parsed.get("activity", "")) or "",
        "tempo": music_context_raw.get("tempo", parsed.get("tempo", "")) or "",
        "energy": music_context_raw.get("energy", parsed.get("energy", "")) or "",
        "search_query": music_context_raw.get("search_query", parsed.get("search_query", "")) or "",
        "recommended_tags": tags[:5],
    }

    memory_candidates = []
    for cand in parsed.get("memory_candidates") or []:
        if not isinstance(cand, dict) or not cand.get("information"):
            continue
        memory_candidates.append({
            "information": str(cand["information"]).strip(),
            "importance": (cand.get("importance") or "medium").lower(),
            "category": (cand.get("category") or "general").lower(),
        })

    should_recommend = parsed.get("should_recommend_music")
    should_recommend = bool(should_recommend) if should_recommend is not None else True

    conversation_goal = parsed.get("conversation_goal", "casual_conversation")
    user_need = parsed.get("user_need", "connection")
    response_style = parsed.get("response_style", "conversational")

    recommendation_reason = parsed.get("recommendation_reason") or (
        f"Recommended because this matches your {mood} mood."
        if should_recommend else
        "Holding off on music recommendations right now — this felt like a moment to just talk."
    )

    return {
        "reply": parsed.get("reply", "I understand. I'm here with you."),
        "mood": mood,
        "emotion_analysis": emotion_analysis,
        "intent": parsed.get("intent", ""),
        "conversation_goal": conversation_goal,
        "user_need": user_need,
        "response_style": response_style,
        "should_recommend_music": should_recommend,
        "confidence": float(parsed.get("confidence", 0.75)),
        "music_context": music_context,
        "memory_candidates": memory_candidates,
        "follow_up_question": parsed.get("follow_up_question") or None,
        "recommendation_reason": recommendation_reason,
        # ── flat backward-compat fields — read directly by
        # recommendation_engine._derive_companion_context() and by
        # anything else still using the pre-upgrade contract ──
        "language": music_context["language"],
        "artist": music_context["artist"],
        "genre": music_context["genre"],
        "activity": music_context["activity"],
        "tempo": music_context["tempo"],
        "energy": music_context["energy"],
        "search_query": music_context["search_query"],
        "recommended_tags": music_context["recommended_tags"],
        "emotional_state": emotion_analysis["primary_emotion"],
        "activity_tags": music_context["recommended_tags"] if should_recommend else [],
        "method": "gemini",
    }


async def analyze_mood_only(message: str) -> Dict[str, Any]:
    """
    Standalone mood analysis. Returns mood-focused data.
    Used by /ml/analyze-mood endpoint.
    """
    result = await analyze_chat_message(
        message=message,
        chat_history=[],
        user_preferences={},
    )

    return {
        "mood": result.get("mood", "calm"),
        "confidence": result.get("confidence", 0.75),
        "intent": result.get("intent", ""),
        "reason": result.get("recommendation_reason", ""),
        "recommended_tags": result.get("recommended_tags", []),
        "recommendation_reason": result.get("recommendation_reason", ""),
        "reply": result.get("reply", ""),
        "method": result.get("method", "gemini"),
    }


# ── Context Builders ──────────────────────────────────────────────────────────

def _build_dna_context(music_dna: Optional[Dict]) -> str:
    """Build Gemini context string from Music DNA."""
    if not music_dna or not isinstance(music_dna, dict):
        return ""

    parts = []
    dominant = music_dna.get("dominant_trait", "")
    if dominant and dominant != "Discovering":
        parts.append(f"User Music DNA: {dominant}")

    top_genres = music_dna.get("top_genres", [])[:3]
    if top_genres:
        parts.append(f"Favorite genres: {', '.join(top_genres)}")

    top_artists = music_dna.get("top_artists", [])[:3]
    if top_artists:
        parts.append(f"Favorite artists: {', '.join(top_artists)}")

    dna_display = music_dna.get("dna_display", [])[:4]
    if dna_display:
        scores = [
            f"{d['label']}: {d['score']}%"
            for d in dna_display
            if d.get("score", 0) > 20
        ]
        if scores:
            parts.append(f"DNA scores: {', '.join(scores[:3])}")

    return "\n".join(parts)


def _build_pref_context(preference_profile: Optional[Dict]) -> str:
    """Build Gemini context string from preference profile."""
    if not preference_profile or not isinstance(preference_profile, dict):
        return ""

    parts = []
    fav_genres = preference_profile.get("favorite_genre_names", [])[:3]
    if fav_genres:
        parts.append(f"Preferred genres: {', '.join(fav_genres)}")

    fav_artists = preference_profile.get("favorite_artist_names", [])[:3]
    if fav_artists:
        parts.append(f"Preferred artists: {', '.join(fav_artists)}")

    fav_languages = preference_profile.get("favorite_languages", [])[:2]
    if fav_languages:
        parts.append(f"Preferred languages: {', '.join(fav_languages)}")

    disliked = preference_profile.get("disliked_genres", [])[:2]
    if disliked:
        parts.append(f"Tends to skip: {', '.join(disliked)}")

    return "\n".join(parts)


def _build_memory_context(relationship_memory: Optional[Dict[str, Any]]) -> str:
    """
    Build Gemini context string from a relationship-memory profile (see
    user_profile_builder.build_relationship_memory_profile()). This is
    what lets the companion reference "your exam next week" or "the trip
    you mentioned" instead of treating every message as a first message.
    Only surfaces facts that were actually extracted/stored — never
    fabricates continuity.
    """
    if not relationship_memory or not isinstance(relationship_memory, dict):
        return ""

    facts = relationship_memory.get("facts", [])[:8]
    if not facts:
        return ""

    lines = []
    for f in facts:
        if not isinstance(f, dict) or not f.get("content"):
            continue
        fact_type = f.get("fact_type", "note")
        lines.append(f"- ({fact_type}) {f['content']}")

    return "\n".join(lines)


def _build_style_context(communication_profile: Optional[Dict[str, Any]]) -> str:
    """
    Build Gemini context string describing how this user likes to be
    talked to, from preference_trainer's conversation_profile (or the
    equivalent communication_identity block from user_profile_builder).
    Drives personality adaptation without hardcoding any persona — the
    model adapts to whatever style has actually worked for this user.
    """
    if not communication_profile or not isinstance(communication_profile, dict):
        return ""

    parts = []
    preferred_style = communication_profile.get("preferred_style") or communication_profile.get("communication_style")
    if preferred_style:
        parts.append(f"Tends to respond well to a {preferred_style} tone")

    common_topics = communication_profile.get("common_topics") or communication_profile.get("topics_frequently_discussed")
    if common_topics:
        topic_names = [
            t.get("name") if isinstance(t, dict) else str(t)
            for t in common_topics[:4]
        ]
        parts.append(f"Frequently talks about: {', '.join(t for t in topic_names if t)}")

    emotional_patterns = communication_profile.get("emotional_patterns")
    if emotional_patterns:
        parts.append(f"Recurring emotional patterns observed: {', '.join(str(e) for e in emotional_patterns[:4])}")

    return "\n".join(parts)