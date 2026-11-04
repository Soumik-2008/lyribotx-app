"""
LyriBotix – Background Task Registry
=====================================

Central fire-and-forget task management with two guarantees the bare
`asyncio.create_task(...)` pattern does not provide:

1. Strong references — the event loop only keeps weak references to tasks.
   Bare create_task() calls whose result nobody stores can be
   garbage-collected mid-execution, silently dropping background work
   (ML training, mood updates) under load.
2. Exception visibility — an unretrieved exception in a fire-and-forget
   task surfaces only as a "Task exception was never retrieved" warning,
   disconnected from the user/action that caused it. Here every task gets
   a done-callback that logs the failure with full context.

Also provides a Redis-style telemetry-free in-memory circuit breaker used
by outbound integrations (Gemini, JioSaavn) so a failing dependency fails
fast instead of burning the request timeout on every call.
"""

import asyncio
import logging
import time
from typing import Awaitable, Callable, Optional, Set

logger = logging.getLogger("lyribotix.background")

_tasks: Set["asyncio.Task"] = set()


def spawn(coro, *, name: Optional[str] = None) -> Optional["asyncio.Task"]:
    """
    Fire-and-forget task spawn that will NOT be garbage-collected
    mid-flight and whose exceptions are logged with context.
    Returns None outside a running event loop (callers may then await
    the coroutine directly if they need synchronous behavior).
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(coro, name=name)

    # Keep a strong reference for the task's lifetime.
    _tasks.add(task)
    task.add_done_callback(_on_done)
    return task


def _on_done(task: "asyncio.Task") -> None:
    _tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(
            "Background task %s failed: %s", task.get_name(), exc,
            exc_info=exc,
        )


# ── Circuit Breaker ──────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Minimal dependency circuit breaker (closed → open → half-open).

    After `failure_threshold` consecutive failures within the window, the
    circuit opens for `reset_timeout` seconds and calls fail fast (raising
    BreakerOpenError) instead of paying the full timeout per request.
    One trial call is allowed after the timeout to probe recovery.
    Thread-free by design: all callers run on one event loop.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if time.monotonic() - self._opened_at >= self.reset_timeout:
            # Half-open: allow one probe through.
            self._opened_at = None
            self._consecutive_failures = self.failure_threshold - 1
            return False
        return True

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_at = time.monotonic()
            logger.warning(
                "Circuit breaker '%s' OPEN after %d consecutive failures "
                "(retry window %.0fs)",
                self.name, self._consecutive_failures, self.reset_timeout,
            )


class BreakerOpenError(RuntimeError):
    """Raised when a call is attempted on an open circuit."""


async def call_with_breaker(
    breaker: CircuitBreaker,
    func: Callable[..., Awaitable],
    *args,
    **kwargs,
):
    """Await `func` guarded by `breaker`. Fails fast when open."""
    if breaker.is_open:
        raise BreakerOpenError(f"Circuit '{breaker.name}' is open")
    try:
        result = await func(*args, **kwargs)
    except Exception:
        breaker.record_failure()
        raise
    breaker.record_success()
    return result
