"""
LyriBotix – Music Service (JioSaavn)
=====================================
Unified pass-through to saavn_service.py for API stability.
Routes import from this module to query Indian and global music tracks.
"""

from typing import Any, Dict, List, Optional

from app.services.saavn_service import (
    get_recommendations_by_mood as _saavn_mood,
    get_popular_tracks as _saavn_popular,
    search_tracks as _saavn_search,
    get_track_by_id as _saavn_track,
    search_by_artist as _saavn_artist_tracks,
    get_genre_tracks as _saavn_genre,
    get_mood_mix_playlists as _saavn_mood_mix,
)


# ── Public API ─────────────────────────────────────────────────────────────────

async def get_recommendations_by_mood(
    mood: str,
    tags: Optional[List[str]] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """Fetch music recommendations for the given mood."""
    return await _saavn_mood(mood=mood, tags=tags, limit=limit)


async def search_tracks(query: str, limit: int = 12) -> List[Dict[str, Any]]:
    """Search for tracks matching a text query."""
    return await _saavn_search(query=query, limit=limit)


async def get_track_by_id(track_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single track by its ID."""
    return await _saavn_track(track_id)


async def get_popular_tracks(limit: int = 12) -> List[Dict[str, Any]]:
    """Return top trending tracks."""
    return await _saavn_popular(limit=limit)


async def search_by_artist(artist_name: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search tracks by artist name."""
    return await _saavn_artist_tracks(artist=artist_name, limit=limit)


async def get_genre_tracks(genre: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Get tracks for a specific genre."""
    return await _saavn_genre(genre=genre, limit=limit)


async def get_mood_mix_playlists(user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Get curated mood-based playlist previews."""
    return await _saavn_mood_mix()