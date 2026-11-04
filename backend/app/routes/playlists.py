"""
LyriBotix - Playlist Routes
POST   /playlists
GET    /playlists
POST   /playlists/{playlist_id}/songs
DELETE /playlists/{playlist_id}/songs/{song_id}
"""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from app.database import get_db
from app.dependencies import get_current_user
from app.schemas.schemas import AddSongToPlaylistRequest, CreatePlaylistRequest, PlaylistOut
from app.services.personalization_service import record_interaction
from app.utils.helpers import new_id, serialize_doc, serialize_list

logger = logging.getLogger("lyribotix.playlists")
router = APIRouter()


@router.post("", response_model=PlaylistOut, status_code=status.HTTP_201_CREATED)
async def create_playlist(
    payload: CreatePlaylistRequest,
    db=Depends(get_db),
    current_user=Depends(get_current_user),
):
    user_id = str(current_user["_id"])
    doc = {
        "_id":        new_id(),
        "user_id":    user_id,
        "name":       payload.name,
        "songs":      [],
        "created_at": datetime.now(timezone.utc),
    }
    await db.playlists.insert_one(doc)
    return PlaylistOut(id=doc["_id"], name=doc["name"], songs=[], song_count=0, created_at=doc["created_at"])


@router.get("", response_model=list[PlaylistOut])
async def list_playlists(db=Depends(get_db), current_user=Depends(get_current_user)):
    user_id = str(current_user["_id"])
    cursor  = db.playlists.find({"user_id": user_id}, sort=[("created_at", -1)])
    docs    = await cursor.to_list(None)
    return [
        PlaylistOut(
            id=str(d["_id"]),
            name=d["name"],
            songs=d.get("songs", []),
            song_count=len(d.get("songs", [])),
            created_at=d["created_at"],
        )
        for d in docs
    ]


@router.delete("/{playlist_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_playlist(
    playlist_id: str,
    db=Depends(get_db),
    current_user=Depends(get_current_user),
):
    user_id = str(current_user["_id"])
    result = await db.playlists.delete_one({"_id": playlist_id, "user_id": user_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Playlist not found.")
    return None


@router.post("/{playlist_id}/songs", status_code=status.HTTP_201_CREATED)
async def add_song(
    playlist_id: str,
    payload: AddSongToPlaylistRequest,
    db=Depends(get_db),
    current_user=Depends(get_current_user),
):
    user_id  = str(current_user["_id"])
    playlist = await db.playlists.find_one({"_id": playlist_id, "user_id": user_id})
    if not playlist:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Playlist not found.")

    song_entry = {
        "song_id":    payload.song_id,
        "title":      payload.title,
        "artist":     payload.artist,
        "genre":      payload.genre,
        "mood_tag":   payload.mood_tag,
        "image_url":  payload.image_url,
        "preview_url": payload.preview_url,
        "duration":   payload.duration,
        "added_at":   datetime.now(timezone.utc).isoformat(),
    }

    await db.playlists.update_one(
        {"_id": playlist_id},
        {"$addToSet": {"songs": song_entry}},
    )
    await record_interaction(
        user_id=user_id,
        event_type="song_added_to_playlist",
        song_id=payload.song_id,
        song_title=payload.title,
        artist=payload.artist,
        genre=payload.genre,
    )
    return {"status": "song added"}


@router.delete("/{playlist_id}/songs/{song_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_song(
    playlist_id: str,
    song_id: str,
    db=Depends(get_db),
    current_user=Depends(get_current_user),
):
    user_id  = str(current_user["_id"])
    playlist = await db.playlists.find_one({"_id": playlist_id, "user_id": user_id})
    if not playlist:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Playlist not found.")

    await db.playlists.update_one(
        {"_id": playlist_id},
        {"$pull": {"songs": {"song_id": song_id}}},
    )
    await record_interaction(
        user_id=user_id,
        event_type="song_removed_from_playlist",
        song_id=song_id,
    )
