"""
LyriBotix – FastAPI Application Entry Point

Configures middleware, registers routers, and handles startup/shutdown lifecycle.
"""

import logging
import sys
import time
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.database import connect_db, close_db
from app.routes import auth, chat, music, interactions, profile, playlists, dashboard
from app.routes import ml
from app.services import ai_service

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("lyribotix")

# ── Settings ─────────────────────────────────────────────────────────────────
settings = get_settings()


# ── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("LyriBotix API v3.0 starting up…")

    # Validate critical config
    if not settings.JWT_SECRET:
        logger.warning("JWT_SECRET is empty — set it in .env for production!")
    if not settings.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY is empty — AI features will use fallback mode.")

    await connect_db()

    # Start rate-limiter windows from zero on every boot (a dev reload or
    # restart must not inherit stale counters from the previous process).
    from app.middleware.rate_limiter import reset_store
    reset_store()

    logger.info("LyriBotix API ready ✓ — Music by JioSaavn | AI by Gemini (%s)", settings.GEMINI_MODEL)

    yield

    # Shutdown
    logger.info("LyriBotix API shutting down…")
    await ai_service.close_http_client()
    await close_db()
    # Cancel any still-pending background tasks cleanly.
    try:
        from ml import background as _bg
        pending = [t for t in _bg._tasks if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            logger.info("Cancelled %d pending background tasks", len(pending))
    except Exception:
        logger.warning("Background task shutdown incomplete", exc_info=True)


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LyriBotix API",
    description="AI-Powered Emotion Assistant & Self-Learning Music Recommender — Powered by JioSaavn",
    version="3.0.0",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────────────
origins = [
    settings.FRONTEND_URL,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# ── Observability: per-request timing + slow-request logging ────────────────
@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    """Attach X-Process-Time to every response and log slow requests.
    Slow-request logs are the cheapest early-warning signal for DB or
    upstream-API degradation — they surface issues before users report them."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time"] = f"{elapsed_ms:.1f}ms"
    if elapsed_ms > 2000:
        logger.warning(
            "SLOW REQUEST: %s %s took %.0fms",
            request.method, request.url.path, elapsed_ms,
        )
    return response


# ── Health ───────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "app": "LyriBotix API",
        "version": "3.0.0",
        "music_provider": "JioSaavn",
        "ai_provider": "Gemini",
        "ai_model": settings.GEMINI_MODEL,
    }


@app.get("/health/deep", tags=["System"])
async def health_deep():
    """Deep health probe for monitoring/uptime checks.

    Returns dependency status (DB, Gemini) plus process vitals and AI
    fallback telemetry. HTTP 503 when a critical dependency is down so
    load balancers can pull this instance; 200 otherwise."""
    import os

    # DB check (bounded, fast)
    db_ok = False
    db_latency_ms = None
    try:
        from app.database import client as db_client
        if db_client is not None:
            t0 = time.perf_counter()
            await asyncio.wait_for(db_client.admin.command("ping"), timeout=2.0)
            db_latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            db_ok = True
    except Exception as exc:
        logger.warning("Deep health DB check failed: %s", exc)

    ai = ai_service.AI_HEALTH
    breaker_open = ai_service._GEMINI_BREAKER.is_open
    rss = _rss_bytes()

    payload = {
        "status": "ok" if db_ok else "degraded",
        "app": "LyriBotix API",
        "version": "3.0.0",
        "checks": {
            "database": {"ok": db_ok, "ping_ms": db_latency_ms},
            "gemini": {
                "configured": bool(settings.GEMINI_API_KEY),
                "circuit_open": breaker_open,
                "successes": ai["gemini_successes"],
                "errors": ai["gemini_errors"],
                "fallbacks_used": ai["fallbacks_used"],
                "last_error": ai["last_error"] or None,
                "last_success_at": (
                    datetime.fromtimestamp(ai["last_success_epoch"], tz=timezone.utc).isoformat()
                    if ai["last_success_epoch"] else None
                ),
            },
            "process": {
                "rss_mb": round(rss / 1048576, 1) if rss else None,
                "pending_background_tasks": len(_background_tasks()),
                "pid": os.getpid(),
            },
        },
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)


def _rss_bytes():
    """Best-effort RSS without adding psutil as a dependency."""
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # kB → bytes
    except OSError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except Exception:
        return 0


def _background_tasks():
    try:
        from ml import background as _bg
        return _bg._tasks
    except Exception:
        return set()


# ── Routers ──────────────────────────────────────────────────────────────────
app.include_router(auth.router,         prefix="/auth",         tags=["Auth"])
app.include_router(chat.router,         prefix="/chat",         tags=["Chat"])
app.include_router(music.router,        prefix="/music",        tags=["Music"])
app.include_router(interactions.router, prefix="/interactions", tags=["Interactions"])
app.include_router(profile.router,      prefix="/profile",      tags=["Profile"])
app.include_router(playlists.router,    prefix="/playlists",    tags=["Playlists"])
app.include_router(dashboard.router,    prefix="/dashboard",    tags=["Dashboard"])
app.include_router(ml.router,           prefix="/ml",           tags=["ML"])
