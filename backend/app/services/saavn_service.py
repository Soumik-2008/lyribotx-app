"""
LyriBotix – JioSaavn Music Service
===================================
Centralized JioSaavn API client for Indian and global music streaming.

Features:
- Full Bollywood, Punjabi, Regional Indian, and International music catalog
- 320kbps / 160kbps direct high-res audio streaming
- 500x500 high-resolution cover artwork
- Decrypts encrypted media URLs using DES cipher
- Mood-to-genre acoustic mapping
- Normalized SongOut-compatible output
"""

import asyncio
import base64
import logging
import random
import re
from typing import Any, Dict, List, Optional

import httpx
try:
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
except ImportError:
    from cryptography.hazmat.primitives.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives.ciphers import Cipher, modes
from cryptography.hazmat.primitives import padding

from app.config import get_settings

logger = logging.getLogger("lyribotix.saavn")
settings = get_settings()

SAAVN_API_BASE = "https://www.jiosaavn.com/api.php"
DES_KEY = b"38346591"

# ── Mood → Saavn Search Keywords & Tags ───────────────────────────────────────

MOOD_TO_SAAVN_TAGS: Dict[str, List[str]] = {
    "happy":     ["Bollywood Dance Hits", "Happy Hindi Songs", "Upbeat Punjabi Hits", "Feel Good Bollywood", "Party Hindi"],
    "sad":       ["Arijit Singh Sad Songs", "Heartbreak Hindi Hits", "Dard Bhare Geet", "Sad Bollywood Melodies", "B Praak Sad"],
    "calm":      ["Acoustic Hindi Hits", "Sufi Relaxing Hindi", "Arijit Singh Acoustic", "Peaceful Bollywood", "Coke Studio Calm"],
    "energetic": ["Punjabi Party Hits", "Desi Hip Hop Hits", "Bollywood Workout Songs", "Sidhu Moosewala", "Karan Aujla Hits"],
    "focused":   ["Hindi Lofi Focus", "Bollywood Instrumental Flute", "Indian Classical Sitar Focus", "Study Beats Hindi", "Slowed Reverb Hindi"],
    "stressed":  ["Sufi Healing Hindi", "Acoustic Peace Hindi", "Soft Bollywood Melodies", "Soulful Hindi Acoustic", "Atif Aslam Unplugged"],
    "romantic":  ["Romantic Bollywood Hits", "Arijit Singh Love Songs", "Latest Romantic Hindi", "Shreya Ghoshal Romantic", "Pritam Romantic"],
    "motivated": ["Motivational Hindi Songs", "Desi Rock Hits", "Josh Bollywood Hits", "Gym Punjabi Hits", "Target Bollywood"],
    "angry":     ["Desi Hip Hop Underground", "Intense Punjabi Beats", "Hard Rock Hindi", "Emiway Bantai", "DIVINE Rap"],
    "relaxed":   ["Bollywood Unplugged", "Prateek Kuhad Chill", "Anuv Jain", "Ghazal Relaxing Hits", "Hindi Acoustic Lounge"],
    "popular":   ["Trending Hindi Hits", "Top 50 Bollywood", "Latest Punjabi Hits", "Top Indian Hits"],
}

DEFAULT_TAGS = MOOD_TO_SAAVN_TAGS["calm"]

MOOD_TO_GENRE: Dict[str, str] = {
    "happy":     "Bollywood Dance",
    "sad":       "Emotional / Sad",
    "calm":      "Sufi / Acoustic",
    "energetic": "Punjabi / Dance",
    "focused":   "Instrumental / Lofi",
    "stressed":  "Chillout / Ambient",
    "romantic":  "Romantic Hindi",
    "motivated": "Motivational / Pop",
    "angry":     "Hip Hop / Rock",
    "relaxed":   "Indie / Ghazal",
    "popular":   "Top Charts",
}


# ── Direct Stream URL Decryption ──────────────────────────────────────────────

def _decrypt_media_url(enc_url: str) -> str:
    """
    Decrypts JioSaavn encrypted_media_url to a direct playable MP4/MP3 audio link.
    Upgrades stream quality to 320kbps/160kbps.
    """
    if not enc_url:
        return ""
    try:
        cipher = Cipher(TripleDES(DES_KEY * 3), modes.ECB())
        decryptor = cipher.decryptor()
        ct = base64.b64decode(enc_url.strip())
        pt = decryptor.update(ct) + decryptor.finalize()
        unpadder = padding.PKCS7(64).unpadder()
        decrypted = (unpadder.update(pt) + unpadder.finalize()).decode("utf-8")
        
        # Upgrade quality from 96k to 320k or 160k
        high_res = re.sub(r"_[0-9]+\.(mp4|mp3)", "_320.mp4", decrypted)
        return high_res
    except Exception as e:
        logger.debug("DES decryption error: %s", e)
        return ""


# ── HTTP Helper ───────────────────────────────────────────────────────────────

async def _saavn_get(
    params: Dict[str, Any],
    retries: int = 2,
) -> Optional[Dict]:
    """
    Makes a request to JioSaavn API with user-agent headers and retries.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9,hi;q=0.8",
    }

    base_params: Dict[str, Any] = {
        "_format": "json",
        "_marker": "0",
        "ctx": "web6dot0",
    }
    base_params.update(params)

    for attempt in range(retries + 1):
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                res = await client.get(SAAVN_API_BASE, params=base_params, headers=headers)
                if res.status_code == 200:
                    text = res.text.strip()
                    # Clean any leading/trailing json wrappers if present
                    if text.startswith("{") and text.endswith("}"):
                        return res.json()
                    elif text.startswith("[") and text.endswith("]"):
                        return {"results": res.json()}
                await asyncio.sleep(0.3 * (attempt + 1))
        except Exception as exc:
            logger.debug("Saavn request error: %s (attempt %d)", exc, attempt + 1)
            if attempt >= retries:
                return None
            await asyncio.sleep(0.5 * (attempt + 1))

    return None


# ── Track Normalization ────────────────────────────────────────────────────────

def _normalize_track(
    item: Dict,
    mood: str = "",
    recommendation_reason: str = "",
) -> Dict[str, Any]:
    """
    Converts a JioSaavn track object into LyriBotix's standard SongOut dict.
    """
    track_id = str(item.get("id", ""))
    
    # Title & clean html entities
    raw_title = item.get("song") or item.get("title") or item.get("name") or "Unknown Track"
    title = raw_title.replace("&quot;", '"').replace("&amp;", "&").replace("&#039;", "'")
    
    # Artist & Album
    artist = (
        item.get("primary_artists")
        or item.get("singers")
        or item.get("music")
        or item.get("artist")
        or "JioSaavn Artist"
    ).replace("&quot;", '"').replace("&amp;", "&").replace("&#039;", "'")
    
    album = (item.get("album") or "").replace("&quot;", '"').replace("&amp;", "&").replace("&#039;", "'")

    # Duration
    duration_val = item.get("duration", 0)
    try:
        duration_sec = int(duration_val)
    except (ValueError, TypeError):
        duration_sec = 180
    duration_str = f"{duration_sec // 60}:{str(duration_sec % 60).zfill(2)}"

    # Direct audio stream URL
    enc_media = item.get("encrypted_media_url") or item.get("more_info", {}).get("encrypted_media_url", "")
    audio_url = _decrypt_media_url(enc_media) if enc_media else (item.get("media_preview_url") or "")

    # Artwork URL — upgrade to 500x500
    raw_image = item.get("image", "") or item.get("more_info", {}).get("image", "")
    image_url = raw_image.replace("50x50", "500x500").replace("150x150", "500x500")

    # External URL
    external_url = item.get("perma_url") or f"https://www.jiosaavn.com/song/{track_id}"

    # Genre & Tags
    language = item.get("language", "Hindi").capitalize()
    genre = MOOD_TO_GENRE.get(mood, f"{language} Music")

    if not recommendation_reason:
        if mood:
            recommendation_reason = f"Recommended for your {mood} mood — matched with {artist}."
        else:
            recommendation_reason = f"Top track from {language} catalog."

    return {
        "id": track_id,
        "title": title,
        "artist": artist,
        "album": album,
        "duration": duration_str,
        "duration_seconds": duration_sec,
        "genre": genre,
        "mood_tag": mood,
        "tags": [language, genre, mood] if mood else [language, genre],
        "source": "saavn",
        "audio_url": audio_url,
        "preview_url": audio_url,
        "audiodownload": audio_url,
        "image": image_url,
        "image_url": image_url,
        "external_url": external_url,
        "popularity": int(item.get("play_count", 500) or 500),
        "score": 0.0,
        "recommendation_reason": recommendation_reason,
    }


# ── Public Service API ─────────────────────────────────────────────────────────

async def search_tracks(query: str, limit: int = 12) -> List[Dict[str, Any]]:
    """Search JioSaavn for tracks matching a text query."""
    if not query or not query.strip():
        return []

    data = await _saavn_get({
        "__call": "search.getResults",
        "q": query.strip(),
        "n": min(limit, 30),
        "p": 1,
    })

    if not data:
        return []

    results = data.get("results", [])
    reason = f'Search result for "{query}".'
    return [_normalize_track(t, recommendation_reason=reason) for t in results if t]


async def get_recommendations_by_mood(
    mood: str,
    tags: Optional[List[str]] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """
    Get JioSaavn tracks matching a mood using keyword search and mood queries.
    """
    mood_key = (mood or "calm").lower()
    queries = MOOD_TO_SAAVN_TAGS.get(mood_key, DEFAULT_TAGS)
    selected_query = random.choice(queries) if queries else f"{mood_key} Hindi songs"

    if tags and len(tags) > 0:
        tag_choice = random.choice(tags[:3])
        custom_query = tag_choice if " " in tag_choice else f"{tag_choice} Hindi"
        tracks = await search_tracks(custom_query, limit=limit)
        if len(tracks) >= limit // 2:
            return tracks

    return await search_tracks(selected_query, limit=limit)


async def get_track_by_id(track_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single song by its JioSaavn ID."""
    if not track_id:
        return None

    data = await _saavn_get({
        "__call": "song.getDetails",
        "pids": str(track_id),
    })

    if not data:
        return None

    # JioSaavn returns {track_id: {...}} or {songs: [{...}]}
    song_data = data.get(str(track_id)) or (data.get("songs", [{}])[0] if data.get("songs") else None)
    if not song_data:
        return None

    return _normalize_track(song_data)


async def get_popular_tracks(limit: int = 12) -> List[Dict[str, Any]]:
    """Return top trending tracks."""
    queries = ["Trending Hindi", "Top 50 Hindi", "Bollywood Top Hits", "Latest Punjabi"]
    q = random.choice(queries)
    return await search_tracks(q, limit=limit)


async def search_by_artist(artist: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search tracks by artist name."""
    if not artist:
        return []
    return await search_tracks(f"{artist} hits", limit=limit)


async def get_genre_tracks(genre: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search tracks by genre."""
    if not genre:
        return []
    return await search_tracks(f"{genre} songs", limit=limit)


async def get_mood_mix_playlists() -> List[Dict[str, Any]]:
    """Get curated mood-based mix playlists."""
    moods = ["romantic", "energetic", "calm", "focused", "happy", "sad"]
    tasks = [get_recommendations_by_mood(m, limit=3) for m in moods]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_tracks = []
    for res in results:
        if isinstance(res, list):
            all_tracks.extend(res)

    return all_tracks
