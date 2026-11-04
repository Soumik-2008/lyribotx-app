import { useState, useEffect, useMemo, useRef } from "react";
import { api } from "./api";
import "./dashboard.css";
import "./dashboard-extra.css";

// Moods the backend accepts for /music/recommendations
const MOODS = ["all", "calm", "happy", "energetic", "focused", "relaxed", "romantic", "motivated", "sad", "stressed", "angry"];
const LIKES_PLAYLIST = "Liked Songs"; // backs "Your Library"
const VIEWS = [
  { id: "discover", label: "Discover", icon: "home" },
  { id: "mood", label: "Mood Mix Studio", icon: "disc" },
  { id: "ai", label: "AI Assistant", icon: "chat" },
  { id: "library", label: "Your Library", icon: "library" },
  { id: "analytics", label: "Analytics", icon: "bar" },
];
const ICONS = {
  home: <><path d="M3 10.5 12 3l9 7.5" /><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5" /></>,
  disc: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="2.5" /></>,
  chat: <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z" />,
  library: <><rect x="3.5" y="4" width="4" height="16" rx="1" /><rect x="10" y="6" width="4" height="14" rx="1" /><rect x="16.5" y="9" width="4" height="11" rx="1" /></>,
  bar: <><line x1="4" y1="20" x2="4" y2="12" /><line x1="10" y1="20" x2="10" y2="6" /><line x1="16" y1="20" x2="16" y2="15" /><line x1="20" y1="20" x2="20" y2="9" /></>,
  search: <><circle cx="10.5" cy="10.5" r="6.5" /><line x1="20" y1="20" x2="15.3" y2="15.3" /></>,
  prev: <><polygon points="19 20 9 12 19 4" /><line x1="5" y1="4" x2="5" y2="20" /></>,
  next: <><polygon points="5 4 15 12 5 20" /><line x1="19" y1="4" x2="19" y2="20" /></>,
  play: <polygon points="6 3 20 12 6 21" />,
  heart: <path d="M12 21s-7-4.35-9.5-8.8C1 8.5 2.8 5 6.2 5c1.9 0 3.4 1 4.8 2.7C12.4 6 13.9 5 15.8 5 19.2 5 21 8.5 19.5 12.2 17 16.65 12 21 12 21z" />,
  volume: <><polygon points="4 9 8 9 12 5 12 19 8 15 4 15" /><path d="M16 9a4 4 0 0 1 0 6" /></>,
  send: <><line x1="22" y1="2" x2="11" y2="13" /><polygon points="22 2 15 22 11 13 2 9 22 2" /></>,
};
const Icon = ({ name, size }) => (
  <svg className="i" viewBox="0 0 24 24" style={size ? { width: size, height: size } : undefined}>{ICONS[name]}</svg>
);

// ── helpers ──────────────────────────────────────────────────────────────────
// Backend songs have real artwork; the gradients remain as the fallback and drive the animated background.
const PALETTES = [
  ["#3B2A1F", "#151515"], ["#8C6A5C", "#3B2A2A"], ["#B5502F", "#3B1D0E"], ["#5C4A63", "#1F1522"],
  ["#2A2118", "#0E0B08"], ["#164E4A", "#0E7490"], ["#312E81", "#4C1D95"],
];
const hash = (s) => [...String(s)].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
const gradFor = (s) => PALETTES[hash(s.id) % PALETTES.length];
const cardBg = (g) => `linear-gradient(155deg, ${g[0]}, ${g[1]})`;
const artStyle = (s) => ({ backgroundImage: s.image ? `url("${s.image}"), ${cardBg(gradFor(s))}` : cardBg(gradFor(s)) });
const fmtTime = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const mix = (c1, c2) => {
  const p = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [a, b] = [p(c1), p(c2)];
  return `rgb(${a.map((v, i) => Math.round((v + b[i]) / 2)).join(",")})`;
};
const posClass = (o) => ({ 0: "p0", "-1": "pm1", 1: "p1", "-2": "pm2", 2: "p2" }[o] || "phide");

// Backend song (SongOut, chat songs, or playlist entry) → one shape the UI uses.
const norm = (s) => ({
  id: String(s.id ?? s.song_id),
  title: s.title || "Unknown title",
  artist: s.artist || "Unknown artist",
  image: s.image || s.image_url || "",
  audio: s.audio_url || s.preview_url || s.audiodownload || "",
  genre: s.genre || null,
  mood_tag: s.mood_tag ? String(s.mood_tag).toLowerCase() : null,
  duration: s.duration || null,
});
const normList = (arr) => (arr || []).filter((s) => s && (s.id ?? s.song_id)).map(norm);

export default function Dashboard({ user, onLogout }) {
  const [view, setView] = useState("discover");
  const [tracks, setTracks] = useState([]);            // what Discover / Mood Mix show
  const [center, setCenter] = useState(0);             // focused carousel card
  const [now, setNow] = useState(null);                // song in the player
  const [playing, setPlaying] = useState(false);
  const [loadingTracks, setLoadingTracks] = useState(true);
  const [liked, setLiked] = useState({});              // { songId: true }
  const [library, setLibrary] = useState([]);          // liked songs (Liked Songs playlist)
  const [moodFilter, setMoodFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [seconds, setSeconds] = useState(0);
  const [played, setPlayed] = useState(0);
  const [playsByMood, setPlaysByMood] = useState({});
  const [messages, setMessages] = useState([{ from: "bot", text: "Hey — want a recommendation? Tell me a mood or just say hi." }]);
  const [chatInput, setChatInput] = useState("");
  const [sending, setSending] = useState(false);
  const [stats, setStats] = useState(null);
  const [moodHistory, setMoodHistory] = useState([]);
  const [notice, setNotice] = useState("");

  const threadRef = useRef(null);
  const audioRef = useRef(null);
  const currentRef = useRef(null);   // song currently being listened to (for reporting)
  const likesId = useRef(null);      // id of the "Liked Songs" playlist
  const reqId = useRef(0);

  // two-layer crossfading background
  const [layers, setLayers] = useState([PALETTES[2], PALETTES[2]]);
  const [activeLayer, setActiveLayer] = useState(0);

  const particles = useMemo(() => Array.from({ length: 22 }, () => ({
    size: Math.random() * 3 + 1.5, left: Math.random() * 100, bottom: Math.random() * 30,
    dur: Math.random() * 10 + 10, delay: -Math.random() * 20,
  })), []);
  const notes = useMemo(() => Array.from({ length: 6 }, () => ({
    size: Math.random() * 16 + 14, left: Math.random() * 90 + 3,
    dur: Math.random() * 14 + 16, delay: -Math.random() * 24,
  })), []);

  const toast = (msg) => { setNotice(msg); setTimeout(() => setNotice(""), 3500); };
  const initials = (user?.name || "?").split(" ").map((w) => w[0]).slice(0, 2).join("").toUpperCase();
  const likedCount = library.length;

  // ── load songs: popular → mood recommendations → search ────────────────────
  useEffect(() => {
    const id = ++reqId.current;
    const q = search.trim();
    const t = setTimeout(async () => {
      setLoadingTracks(true);
      try {
        const raw = q ? await api.search(q) : moodFilter === "all" ? await api.popular() : await api.recommendations(moodFilter);
        if (id !== reqId.current) return;
        setTracks(normList(raw));
        setCenter(0);
      } catch (e) {
        if (id === reqId.current) toast(e.message);
      } finally {
        if (id === reqId.current) setLoadingTracks(false);
      }
    }, q ? 400 : 0);
    return () => clearTimeout(t);
  }, [search, moodFilter]);

  // ── load library (Liked Songs playlist) + chat history once ───────────────
  useEffect(() => {
    api.playlists().then((pls) => {
      const pl = pls.find((p) => p.name === LIKES_PLAYLIST);
      if (!pl) return;
      likesId.current = pl.id;
      const songs = normList(pl.songs);
      setLibrary(songs);
      setLiked(Object.fromEntries(songs.map((s) => [s.id, true])));
    }).catch(() => {});

    api.history(20).then((h) => {
      if (!h.length) return;
      setMessages(h.map((m) => ({
        from: m.role === "user" ? "me" : "bot",
        text: m.content,
        songs: normList(m.songs).slice(0, 3),
      })));
    }).catch(() => {});
  }, []);

  // ── analytics: fetch when the tab opens ────────────────────────────────────
  useEffect(() => {
    if (view !== "analytics") return;
    Promise.all([api.dashboardStats(), api.moodHistory(30)])
      .then(([s, h]) => { setStats(s); setMoodHistory(h); })
      .catch(() => {});
  }, [view]);

  // ── audio ──────────────────────────────────────────────────────────────────
  useEffect(() => {
    const a = audioRef.current;
    if (!a || !now) return;
    a.src = now.audio || "";
    if (playing && now.audio) a.play().catch(() => setPlaying(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [now?.id]);

  useEffect(() => {
    const a = audioRef.current;
    if (!a || !now?.audio) return;
    if (playing) a.play().catch(() => setPlaying(false));
    else a.pause();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, [playing]);

  useEffect(() => {
    if (threadRef.current) threadRef.current.scrollTop = threadRef.current.scrollHeight;
  }, [messages]);

  // Tell the backend how the last song went (completion rate drives learning).
  const finishCurrent = () => {
    const song = currentRef.current;
    currentRef.current = null;
    const a = audioRef.current;
    if (!song || !a) return;
    const listened = Math.round(a.currentTime || 0);
    if (listened < 2) return;
    const dur = isFinite(a.duration) ? a.duration : 0;
    api.playEvent(song, {
      completion_rate: dur ? Math.min(1, +(a.currentTime / dur).toFixed(2)) : undefined,
      listen_time_seconds: listened,
    }).catch(() => {});
  };

  const playTrack = (i, list = tracks) => {
    const s = list[i];
    if (!s) return;
    if (!s.audio) toast("No audio available for this track.");
    finishCurrent();
    currentRef.current = s;
    setNow(s);
    setCenter(i);
    setPlaying(true);
    setPlayed((n) => n + 1);
    const m = s.mood_tag || (moodFilter !== "all" ? moodFilter : null);
    if (m) setPlaysByMood((p) => ({ ...p, [m]: (p[m] || 0) + 1 }));
    const next = 1 - activeLayer;
    setLayers((l) => l.map((g, idx) => (idx === next ? gradFor(s) : g)));
    setActiveLayer(next);
  };

  // Play any song (library, chat). If it isn't in the carousel yet, put it first.
  const playSong = (song) => {
    const idx = tracks.findIndex((t) => t.id === song.id);
    if (idx >= 0) return playTrack(idx, tracks);
    const list = [song, ...tracks];
    setTracks(list);
    playTrack(0, list);
  };

  const step = (dir) => {
    if (!tracks.length) return;
    const cur = tracks.findIndex((t) => t.id === now?.id);
    const base = cur >= 0 ? cur : center;
    playTrack((base + dir + tracks.length) % tracks.length);
  };

  // ── likes → Liked Songs playlist (+ feedback signal for the recommender) ──
  const ensureLikesPlaylist = async () => {
    if (likesId.current) return likesId.current;
    const pl = await api.createPlaylist(LIKES_PLAYLIST);
    likesId.current = pl.id;
    return pl.id;
  };

  const toggleLike = async (song) => {
    if (!song) return;
    const wasLiked = !!liked[song.id];
    setLiked((l) => ({ ...l, [song.id]: !wasLiked }));
    setLibrary((lib) => (wasLiked ? lib.filter((x) => x.id !== song.id) : [song, ...lib]));
    try {
      const pid = await ensureLikesPlaylist();
      if (wasLiked) {
        await api.removeFromPlaylist(pid, song.id);
      } else {
        api.feedback("like", song).catch(() => {});
        await api.addToPlaylist(pid, song);
      }
    } catch (e) {
      setLiked((l) => ({ ...l, [song.id]: wasLiked })); // roll back
      setLibrary((lib) => (wasLiked ? [song, ...lib] : lib.filter((x) => x.id !== song.id)));
      toast("Couldn't update your library. " + e.message);
    }
  };

  // ── chat ───────────────────────────────────────────────────────────────────
  const sendChat = async () => {
    const val = chatInput.trim();
    if (!val || sending) return;
    setMessages((m) => [...m, { from: "me", text: val }]);
    setChatInput("");
    setSending(true);
    try {
      const res = await api.sendMessage(val);
      setMessages((m) => [...m, { from: "bot", text: res.reply, songs: normList(res.songs).slice(0, 3) }]);
    } catch (e) {
      setMessages((m) => [...m, { from: "bot", text: e.message || "Something went wrong — try again." }]);
    } finally {
      setSending(false);
    }
  };

  // ── derived ────────────────────────────────────────────────────────────────
  const topLocal = Object.entries(playsByMood).sort((a, b) => b[1] - a[1])[0];
  const topMood = topLocal ? cap(topLocal[0]) : cap(stats?.most_common_mood) || "—";
  const maxPlays = Math.max(1, ...MOODS.slice(1).map((m) => playsByMood[m] || 0));
  const historyByMood = useMemo(() => {
    const out = {};
    moodHistory.forEach((p) => { out[p.mood] = (out[p.mood] || 0) + p.count; });
    return out;
  }, [moodHistory]);
  const maxHistory = Math.max(1, ...MOODS.slice(1).map((m) => historyByMood[m] || 0));

  const renderChips = () => (
    <div className="mood-row">
      {MOODS.map((m) => (
        <span key={m} className={`chip ${m === moodFilter ? "on" : ""}`} onClick={() => { setSearch(""); setMoodFilter(m); }}>{cap(m)}</span>
      ))}
    </div>
  );

  const renderRow = (song) => (
    <div key={song.id} className={`row ${song.id === now?.id ? "current" : ""}`}>
      <div className="rart" style={artStyle(song)} />
      <div className="rmeta">
        <p className="rt">{song.title}</p>
        <p className="ra">{song.mood_tag && <span className="rtag">{cap(song.mood_tag)}</span>}{song.artist}</p>
      </div>
      <button className={liked[song.id] ? "liked" : ""} onClick={() => toggleLike(song)}><Icon name="heart" size={14} /></button>
      <button onClick={() => playSong(song)}><Icon name="play" size={13} /></button>
    </div>
  );

  return (
    <div className="app">
      <audio ref={audioRef} preload="none" onEnded={() => { finishCurrent(); step(1); }} onError={() => now?.audio && toast("Couldn't play that track.")} />
      {notice && <div className="toast">{notice}</div>}

      <aside className="sidebar">
        <div className="brand"><div className="brand-mark" /><div className="brand-name">LyriBotix</div></div>
        <div className="nav-label">Navigate</div>
        {VIEWS.map((v) => (
          <button key={v.id} className={`nav-item ${view === v.id ? "active" : ""}`} onClick={() => setView(v.id)}>
            <Icon name={v.icon} /> {v.label}
          </button>
        ))}
        <div className="dash">
          <h4>Today</h4>
          <div className="dash-stat"><span className="lab">Songs played</span><span className="val">{played}</span></div>
          <div className="dash-stat"><span className="lab">Listening time</span><span className="val">{fmtTime(seconds)}</span></div>
          <div className="dash-stat"><span className="lab">Liked songs</span><span className="val">{likedCount}</span></div>
        </div>
        <div className="sidebar-foot">
          <div className="avatar-row"><div className="av">{initials}</div><div><p className="n">{user?.name}</p><p className="e">{user?.email}</p></div></div>
          <button className="logout" onClick={onLogout}>Log out</button>
        </div>
      </aside>

      <div className="stage">
        <div className="bg-wrap">
          {layers.map((g, li) => (
            <div key={li} className="bg-layer" style={{ opacity: activeLayer === li ? 1 : 0 }}>
              <div className="blob b1" style={{ background: g[0], top: "-6%", left: "6%" }} />
              <div className="blob b2" style={{ background: g[1], top: "30%", right: "-4%" }} />
              <div className="blob b3" style={{ background: mix(g[0], g[1]), bottom: "-8%", left: "22%" }} />
            </div>
          ))}
          <div className="rings"><div className="ring" /><div className="ring r2" /><div className="ring r3" /></div>
          <div className="particles">
            {particles.map((p, i) => (
              <div key={i} className="particle" style={{ width: p.size, height: p.size, left: `${p.left}%`, bottom: `${p.bottom}%`, animationDuration: `${p.dur}s`, animationDelay: `${p.delay}s` }} />
            ))}
          </div>
          <div>
            {notes.map((n, i) => (
              <div key={i} className="notewrap" style={{ width: n.size, height: n.size, left: `${n.left}%`, bottom: -40, animationDuration: `${n.dur}s`, animationDelay: `${n.delay}s` }}>
                <svg viewBox="0 0 24 24"><circle cx="6" cy="18" r="3" /><circle cx="18" cy="16" r="3" /><path d="M9 18V5l12-2v13" stroke="#fff" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>
              </div>
            ))}
          </div>
          <div className="vignette" /><div className="grain" />
        </div>

        <div className="topline">
          <div className="word">{VIEWS.find((v) => v.id === view).label}</div>
          <div className="search-box">
            <Icon name="search" size={13} />
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search songs, artists…" />
          </div>
        </div>

        <section className={`view ${view === "discover" ? "active" : ""}`}>
          <div className="flow-wrap">
            <div className="flow">
              {tracks.map((s, p) => (
                <div key={s.id} className={`card ${posClass(p - center)}`} onClick={() => playTrack(p)}>
                  <div className="base" style={artStyle(s)} />
                  <div className="fade" />
                  <div className="meta"><p className="t">{s.title}</p><p className="a">{s.artist}</p></div>
                </div>
              ))}
            </div>
            {!tracks.length && <div className="empty-note" style={{ textAlign: "center" }}>{loadingTracks ? "Loading songs…" : "No songs found."}</div>}
          </div>
          {renderChips()}
        </section>

        <section className={`view ${view === "mood" ? "active" : ""}`}>
          <h2 className="vt">Mood Mix Studio</h2>
          <p className="vs">Pick a mood to filter your library, or hit play on anything below.</p>
          <div style={{ marginBottom: 16 }}>{renderChips()}</div>
          <div className="rowlist">
            {tracks.length ? tracks.map(renderRow) : <div className="empty-note">{loadingTracks ? "Loading songs…" : "No tracks match that filter."}</div>}
          </div>
        </section>

        <section className={`view ${view === "ai" ? "active" : ""}`}>
          <h2 className="vt">AI Assistant</h2>
          <p className="vs">Ask LyriBot for a recommendation.</p>
          <div className="chatwrap">
            <div className="thread" ref={threadRef}>
              {messages.map((m, i) => (
                <div key={i} className={`msg ${m.from === "me" ? "me" : ""}`}>
                  <div className="bub">
                    {m.text}
                    {m.songs?.map((s) => (
                      <div className="songchip" key={s.id}>
                        <div className="art" style={artStyle(s)} />
                        <div><p className="t">{s.title}</p><p className="a">{s.artist}</p></div>
                        <button onClick={() => { playSong(s); setView("discover"); }}>Play</button>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
              {sending && <div className="msg typing"><div className="bub">LyriBot is thinking…</div></div>}
            </div>
            <div className="chatinput">
              <input value={chatInput} onChange={(e) => setChatInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && sendChat()} placeholder="Message LyriBot…" />
              <button onClick={sendChat} disabled={sending}><Icon name="send" /></button>
            </div>
          </div>
        </section>

        <section className={`view ${view === "library" ? "active" : ""}`}>
          <h2 className="vt">Your Library</h2>
          <p className="vs">Songs you've liked.</p>
          <div className="rowlist">
            {library.length ? library.map(renderRow) : <div className="empty-note">Nothing liked yet — hit the heart on the player to save a track here.</div>}
          </div>
        </section>

        <section className={`view ${view === "analytics" ? "active" : ""}`}>
          <h2 className="vt">Analytics</h2>
          <p className="vs">Live stats from this session.</p>
          <div className="stats">
            <div className="stat"><div className="lab">Songs played</div><div className="val">{played}</div></div>
            <div className="stat"><div className="lab">Listening time</div><div className="val">{fmtTime(seconds)}</div></div>
            <div className="stat"><div className="lab">Liked songs</div><div className="val">{likedCount}</div></div>
            <div className="stat"><div className="lab">Top mood</div><div className="val">{topMood}</div></div>
          </div>
          <div className="panel">
            <h4>Plays by mood</h4>
            <div className="bars">
              {MOODS.slice(1).map((m) => (
                <i key={m} title={`${cap(m)}: ${playsByMood[m] || 0}`} style={{ height: `${Math.max(6, ((playsByMood[m] || 0) / maxPlays) * 100)}%` }} />
              ))}
            </div>
          </div>
          <div className="panel">
            <h4>Moods detected in chat (last 30 days)</h4>
            <div className="bars">
              {MOODS.slice(1).map((m) => (
                <i key={m} title={`${cap(m)}: ${historyByMood[m] || 0}`} style={{ height: `${Math.max(6, ((historyByMood[m] || 0) / maxHistory) * 100)}%` }} />
              ))}
            </div>
          </div>
        </section>

        <div className="player">
          <div className="transport">
            <button onClick={() => step(-1)}><Icon name="prev" /></button>
            <div className="play" onClick={() => (now ? setPlaying((p) => !p) : tracks.length && playTrack(center))}>
              <svg viewBox="0 0 24 24">{playing ? <><rect x="6" y="4" width="4" height="16" /><rect x="14" y="4" width="4" height="16" /></> : <polygon points="6 3 20 12 6 21" />}</svg>
            </div>
            <button onClick={() => step(1)}><Icon name="next" /></button>
          </div>
          <div className="p-divider" />
          <div className="p-track">
            <div className="p-art" style={now ? artStyle(now) : { background: "rgba(255,255,255,.08)" }} />
            <div className="p-meta"><p className="t">{now ? now.title : "Nothing playing"}</p><p className="a">{now ? now.artist : "Pick a song"}</p></div>
          </div>
          <div className="p-icons">
            <button className={now && liked[now.id] ? "liked" : ""} onClick={() => toggleLike(now)}><Icon name="heart" /></button>
            <Icon name="volume" />
          </div>
        </div>
      </div>
    </div>
  );
}
