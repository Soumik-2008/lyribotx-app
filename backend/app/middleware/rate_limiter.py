"""
LyriBotix – Rate Limiting

In-memory sliding-window rate limiter (dependency-free).

Correctness & memory notes:
- Counters are pruned lazily on every check AND on a periodic sweep, so the
  store cannot grow without bound even with many unique IPs/users (the old
  implementation kept every key forever — a slow memory leak).
- IMPORTANT LIMITATION - read before deploying multi-instance:
  This limiter keeps counters in local process memory. It is correct for a
  single-process deployment (one Uvicorn worker, dev/staging, small
  production). Behind multiple workers/replicas each process has its own
  counters and the *effective* limit becomes
  (per-process limit × number of processes). For horizontally-scaled
  deployments replace the in-memory store below with Redis INCR + EXPIRE
  (same interface) — that is an infrastructure dependency, not a
  code-only change.
"""

import time
from collections import defaultdict
from threading import Lock

from fastapi import HTTPException, Request, status

# window -> {key: [timestamps]}
_hits: dict[str, list[float]] = defaultdict(list)
_lock = Lock()

# Housekeeping
_SWEEP_INTERVAL_SECONDS = 300
_last_sweep = time.monotonic()


def reset_store() -> None:
    """Clear all counters. Called on app startup so a dev reload (or a
    process restart) doesn't inherit stale windows from a previous run."""
    global _last_sweep
    with _lock:
        _hits.clear()
        _last_sweep = time.monotonic()


def _maybe_sweep(now: float) -> None:
    """Periodically drop fully-expired buckets. Called with the lock held."""
    global _last_sweep
    if now - _last_sweep < _SWEEP_INTERVAL_SECONDS:
        return
    _last_sweep = now
    # A bucket is dead when its newest hit is older than the largest window
    # we've seen for it; conservative cutoff of 1 hour keeps this simple.
    cutoff = now - 3600
    dead_keys = [
        key for key, bucket in _hits.items()
        if not bucket or bucket[-1] < cutoff
    ]
    for key in dead_keys:
        del _hits[key]


def _check(key: str, max_requests: int, window_seconds: int) -> None:
    now = time.monotonic()
    with _lock:
        _maybe_sweep(now)
        bucket = _hits[key]
        cutoff = now - window_seconds
        # Drop expired hits
        while bucket and bucket[0] < cutoff:
            bucket.pop(0)
        if len(bucket) >= max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please slow down and try again shortly.",
            )
        bucket.append(now)


def rate_limit(prefix: str, max_requests: int, window_seconds: int = 60):
    """
    FastAPI dependency factory. Keys on client IP (pre-auth routes like
    login/signup). For authenticated routes, prefer rate_limit_by_user
    below so limits are per-account, not per-IP (multiple legitimate users
    can share an IP/NAT).
    """
    def dependency(request: Request):
        client_ip = request.client.host if request.client else "unknown"
        _check(f"{prefix}:{client_ip}", max_requests, window_seconds)
    return dependency


def rate_limit_by_user(prefix: str, max_requests: int, window_seconds: int = 60):
    """Per-authenticated-user rate limit. Use as a Depends() after
    get_current_user resolves, or call _check directly with the user id
    inside a route that already has current_user."""
    def dependency(user_id: str):
        _check(f"{prefix}:{user_id}", max_requests, window_seconds)
    return dependency
