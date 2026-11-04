from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# ─── Auth ────────────────────────────────────────────────────────────────────

class SignupRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    id: str
    name: str
    email: EmailStr
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


# ─── Chat ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


# ─── Music / Songs ───────────────────────────────────────────────────────────

class SongOut(BaseModel):
    """
    Unified song model supporting high-resolution audio streams and artwork.
    Surfaces canonical names and aliases for frontend compatibility.
    """
    id: str
    title: str
    artist: str
    album: Optional[str] = ""
    duration: Optional[str] = None
    duration_seconds: Optional[int] = None
    genre: Optional[str] = None
    mood_tag: Optional[str] = None
    tags: List[str] = []
    source: Optional[str] = "saavn"
    score: Optional[float] = 0.0
    recommendation_reason: Optional[str] = None
    score_components: Optional[Dict[str, float]] = None

    # Primary stream & artwork fields
    audio_url: Optional[str] = ""
    image: Optional[str] = ""

    # Legacy/alias names for frontend compatibility
    audiodownload: Optional[str] = ""
    image_url: Optional[str] = None
    preview_url: Optional[str] = None
    external_url: Optional[str] = None


class ChatMessageResponse(BaseModel):
    reply: str
    mood: str
    confidence: float
    reason: str
    recommended_tags: List[str] = []
    recommendation_reason: str = ""
    songs: List[SongOut] = []
    timestamp: datetime


class ChatHistoryItem(BaseModel):
    id: str
    role: str
    message: str
    mood: Optional[str] = None
    timestamp: datetime


# ─── AI / Mood ───────────────────────────────────────────────────────────────

class MoodAnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class MoodAnalysisResponse(BaseModel):
    mood: str
    confidence: float
    reason: str
    recommended_tags: List[str] = []
    method: str = "gemini"


# ─── Interactions ────────────────────────────────────────────────────────────

class InteractionRequest(BaseModel):
    event_type: str
    song_id: Optional[str] = None
    song_title: Optional[str] = None
    artist: Optional[str] = None
    genre: Optional[str] = None
    mood: Optional[str] = None


class SongFeedbackRequest(BaseModel):
    feedback: Literal["like", "dislike", "skip"]
    song_id: str
    song_title: Optional[str] = None
    artist: Optional[str] = None
    genre: Optional[str] = None
    mood: Optional[str] = None


class ExtendedInteractionRequest(BaseModel):
    event_type: str
    song_id: Optional[str] = None
    song_title: Optional[str] = None
    artist: Optional[str] = None
    genre: Optional[str] = None
    mood: Optional[str] = None
    tags: Optional[List[str]] = None
    completion_rate: Optional[float] = None   # 0.0 to 1.0
    listen_time_seconds: Optional[int] = None
    session_id: Optional[str] = None
    search_query: Optional[str] = None


# ─── Playlists ───────────────────────────────────────────────────────────────

class CreatePlaylistRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


class AddSongToPlaylistRequest(BaseModel):
    song_id: str
    title: str
    artist: str
    genre: Optional[str] = None
    mood_tag: Optional[str] = None
    image_url: Optional[str] = None
    preview_url: Optional[str] = None
    duration: Optional[str] = None


class PlaylistOut(BaseModel):
    id: str
    name: str
    songs: List[dict[str, Any]] = []
    song_count: int = 0
    created_at: datetime


# ─── Dashboard ───────────────────────────────────────────────────────────────

class DashboardStats(BaseModel):
    total_chats: int = 0
    songs_recommended: int = 0
    liked_songs: int = 0
    skipped_songs: int = 0
    playlists_count: int = 0
    most_common_mood: Optional[str] = None
    favorite_genre: Optional[str] = None
    favorite_artist: Optional[str] = None


class MoodHistoryPoint(BaseModel):
    date: str
    mood: str
    count: int


class UserInsights(BaseModel):
    most_common_mood: Optional[str] = None
    favorite_genre: Optional[str] = None
    favorite_artist: Optional[str] = None
    music_dna: str = "Discovering"
    insight: str = "LyriBotix is still learning your music taste."
    total_likes: int = 0
    total_skips: int = 0
    top_moods: List[dict[str, Any]] = []
    top_genres: List[dict[str, Any]] = []
    top_artists: List[dict[str, Any]] = []


# ─── ML / Music DNA ──────────────────────────────────────────────────────────

class DNADimension(BaseModel):
    key: str
    label: str
    description: Optional[str] = None
    score: float


class MusicDNAOut(BaseModel):
    user_id: str
    dominant_trait: str = "Discovering"
    dominant_score: float = 0.0
    dna_display: List[DNADimension] = []
    top_genres: List[str] = []
    top_artists: List[str] = []
    total_interactions: int = 0
    mood_sessions: int = 0
    message: Optional[str] = None


class MoodCorrelationOut(BaseModel):
    mood: str
    is_reliable: bool = False
    total_samples: int = 0
    preferred_genres: List[dict] = []
    preferred_tags: List[dict] = []
    avoided_genres: List[str] = []
    insight: str = ""


# ─── Taste Profile ───────────────────────────────────────────────────────────

class TasteProfileOut(BaseModel):
    """User's dynamically learned taste profile."""
    user_id: str
    genre_affinity: Dict[str, float] = {}
    artist_affinity: Dict[str, float] = {}
    tag_affinity: Dict[str, float] = {}
    top_genres: List[dict] = []
    top_artists: List[dict] = []
    disliked_genres: List[str] = []
    favorite_genre_names: List[str] = []
    favorite_artist_names: List[str] = []


class ChatInterestsOut(BaseModel):
    """Extracted interests from chat history analysis."""
    has_data: bool = False
    total_messages_analyzed: int = 0
    recurring_genres: List[dict] = []
    recurring_activities: List[dict] = []
    recurring_languages: List[dict] = []
    mood_distribution: List[dict] = []


class SearchPatternsOut(BaseModel):
    """Patterns from user search history."""
    has_data: bool = False
    total_searches: int = 0
    top_search_terms: List[dict] = []
    recent_queries: List[str] = []