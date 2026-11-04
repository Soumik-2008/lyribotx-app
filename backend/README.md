# LyriBotix — Backend

**FastAPI · Motor (MongoDB Atlas) · Gemini AI · JioSaavn API**

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your real keys

# 4. Run development server
uvicorn app.main:app --reload --port 8000
```

API docs (dev only): http://localhost:8000/docs

### Run the test suite

```bash
pip install -r dev-requirements.txt
pytest -v        # 94 unit tests — no DB or API keys required
```

### Health probes

- `GET /health` — fast liveness check (always available)
- `GET /health/deep` — readiness: DB ping latency, Gemini circuit-breaker state,
  AI fallback telemetry, process vitals; returns 503 when the DB is unreachable

---

## Project Structure

```
backend/
├── app/
│   ├── main.py              # FastAPI app + router registration
│   ├── config.py            # All settings from .env (pydantic-settings)
│   ├── database.py          # Motor async MongoDB + index creation
│   ├── dependencies.py      # JWT auth dependency (get_current_user)
│   ├── middleware/
│   │   └── rate_limiter.py  # Sliding-window rate limiter
│   ├── routes/
│   │   ├── auth.py          # POST /auth/signup|login  GET /auth/me
│   │   ├── chat.py          # POST /chat/message  GET|DELETE /chat/history
│   │   ├── ai.py            # POST /ai/analyze-mood
│   │   ├── music.py         # GET /music/recommendations|search  /track/{id}
│   │   ├── interactions.py  # POST /interactions/track  /feedback/song
│   │   ├── profile.py       # GET /profile/music
│   │   ├── playlists.py     # CRUD /playlists
│   │   └── dashboard.py     # GET /dashboard/stats|mood-history|user-insights
│   ├── schemas/
│   │   └── schemas.py       # All Pydantic v2 request/response models
│   ├── services/
│   │   ├── auth_service.py          # JWT + bcrypt
│   │   ├── ai_service.py            # Gemini API integration
│   │   ├── music_service.py         # JioSaavn API integration
│   │   ├── personalization_service.py # Scoring engine + interaction tracking
│   │   └── dashboard_service.py     # Analytics aggregations
│   └── utils/
│       └── helpers.py       # ObjectId / doc serialisation helpers
├── requirements.txt
├── .env.example
└── README.md
```

---

## API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /auth/signup | ❌ | Register new user |
| POST | /auth/login | ❌ | Login, get JWT |
| GET | /auth/me | ✅ | Current user info |
| POST | /chat/message | ✅ | Send message, get AI reply + songs |
| GET | /chat/history | ✅ | Paginated chat history |
| DELETE | /chat/history | ✅ | Clear chat history |
| POST | /ai/analyze-mood | ✅ | Standalone mood analysis |
| GET | /music/recommendations | ✅ | Personalised songs by mood |
| GET | /music/search | ✅ | Search tracks |
| GET | /music/track/{id} | ✅ | Single track details |
| POST | /interactions/track | ✅ | Log user interaction |
| POST | /feedback/song | ✅ | Like / dislike / skip |
| GET | /profile/music | ✅ | Music preference profile |
| POST | /playlists | ✅ | Create playlist |
| GET | /playlists | ✅ | List playlists |
| POST | /playlists/{id}/songs | ✅ | Add song to playlist |
| DELETE | /playlists/{id}/songs/{sid} | ✅ | Remove song |
| GET | /dashboard/stats | ✅ | Summary stats |
| GET | /dashboard/mood-history | ✅ | Daily mood trend |
| GET | /dashboard/user-insights | ✅ | AI insight panel data |
| GET | /health | ❌ | Health check |

---

## Security Checklist

- ✅ All secrets in `.env`, never hardcoded
- ✅ Gemini API keys & auth backend-only
- ✅ bcrypt password hashing (passlib)
- ✅ JWT with expiry (7 days default)
- ✅ CORS restricted to `FRONTEND_URL`
- ✅ Per-route rate limiting (sliding window)
- ✅ Pydantic v2 input validation on all endpoints
- ✅ Users can only access their own data
- ✅ MongoDB unique index on email
- ✅ No stack traces exposed in production
- ✅ Graceful AI/music API fallbacks

---

## Deployment (Render / Railway)

1. Set all `.env` variables in the platform dashboard.
2. Set `DEBUG=false` and `FRONTEND_URL=https://your-frontend.vercel.app`.
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
