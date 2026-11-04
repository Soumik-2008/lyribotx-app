// LyriBotix API client — one place for every backend call.
const BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
const TOKEN_KEY = "lyribotix_token";

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (t) => localStorage.setItem(TOKEN_KEY, t);
export const clearToken = () => localStorage.removeItem(TOKEN_KEY);

async function request(path, { method = "GET", body, auth = true } = {}) {
  const token = getToken();
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      method,
      headers: {
        "Content-Type": "application/json",
        ...(auth && token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("Can't reach the server. Is the backend running?");
  }

  if (res.status === 401 && auth) {
    clearToken();
    window.dispatchEvent(new Event("auth:logout"));
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    let msg = data.detail || `Request failed (${res.status})`;
    if (Array.isArray(msg)) msg = msg.map((e) => e.msg).join(", "); // FastAPI 422 format
    if (res.status === 429) msg = "You're going a little fast — try again in a moment.";
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

const songBody = (s) => ({
  song_id: s.id,
  song_title: s.title,
  artist: s.artist,
  genre: s.genre || null,
  mood: s.mood_tag || null,
});

export const api = {
  // auth
  signup: (name, email, password) => request("/auth/signup", { method: "POST", body: { name, email, password }, auth: false }),
  login: (email, password) => request("/auth/login", { method: "POST", body: { email, password }, auth: false }),
  me: () => request("/auth/me"),

  // music
  popular: (limit = 12) => request(`/music/popular?limit=${limit}`),
  recommendations: (mood, limit = 12) => request(`/music/recommendations?mood=${mood}&limit=${limit}`),
  search: (q, limit = 12) => request(`/music/search?query=${encodeURIComponent(q)}&limit=${limit}`),

  // chat
  sendMessage: (message) => request("/chat/message", { method: "POST", body: { message } }),
  history: (limit = 20) => request(`/chat/history?limit=${limit}`),

  // learning signals
  feedback: (feedback, song) => request("/interactions/feedback/song", { method: "POST", body: { feedback, ...songBody(song) } }),
  playEvent: (song, { completion_rate, listen_time_seconds } = {}) =>
    request("/ml/interaction", {
      method: "POST",
      body: { event_type: "song_played", ...songBody(song), completion_rate, listen_time_seconds },
    }),

  // playlists (the "Liked Songs" playlist backs Your Library)
  playlists: () => request("/playlists"),
  createPlaylist: (name) => request("/playlists", { method: "POST", body: { name } }),
  addToPlaylist: (id, s) =>
    request(`/playlists/${id}/songs`, {
      method: "POST",
      body: {
        song_id: s.id, title: s.title, artist: s.artist, genre: s.genre || null,
        mood_tag: s.mood_tag || null, image_url: s.image || null,
        preview_url: s.audio || null, duration: s.duration || null,
      },
    }),
  removeFromPlaylist: (id, songId) => request(`/playlists/${id}/songs/${encodeURIComponent(songId)}`, { method: "DELETE" }),

  // analytics
  dashboardStats: () => request("/dashboard/stats"),
  moodHistory: (days = 30) => request(`/dashboard/mood-history?days=${days}`),
};
