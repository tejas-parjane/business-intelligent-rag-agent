"""Shared FastAPI dependencies: authentication and rate limiting.

Kept in one module so the auth policy for every mutating route is auditable in a
single place rather than scattered across route files where it is easy to forget
one.
"""

from __future__ import annotations

import hmac
import time
from collections import deque
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings
from app.obs.logging import log

API_KEY_HEADER = "X-API-Key"

# auto_error=False so the "no API_KEY configured" case can fall through open for
# local development; the check itself happens in require_api_key. Declaring the
# scheme properly is what makes Swagger's "Authorize" button work.
api_key_scheme = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def _unauthorised(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": API_KEY_HEADER},
    )


def require_api_key(
    request: Request,
    provided: str | None = Depends(api_key_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Guard a mutating endpoint with the shared ``API_KEY`` token.

    Behaviour is deliberately keyed off configuration rather than environment, so
    tests can exercise it without monkeypatching:

    * ``API_KEY`` set - the token is required and compared in constant time.
    * ``API_KEY`` unset - the route stays open for local development, and the
      refusal is logged. ``Settings.require_safe_exposure()`` turns this into a
      boot failure under ``ENVIRONMENT=prod``.
    """
    expected = settings.api_key.get_secret_value()
    if not expected:
        log.warning(
            "auth.open_write_route",
            path=request.url.path,
            hint="set API_KEY before exposing this endpoint publicly",
        )
        return

    # compare_digest avoids leaking the token length/content through timing.
    if not provided or not hmac.compare_digest(provided, expected):
        log.warning("auth.rejected", path=request.url.path, client=_client_ip(request))
        raise _unauthorised("A valid X-API-Key header is required for this endpoint.")


def _client_ip(request: Request) -> str:
    """Best-effort client identity for rate limiting and logs.

    ``X-Forwarded-For`` is only consulted because the app is expected to sit
    behind a proxy in production. A client can spoof that header, so it must not
    be treated as an identity for anything but throttling.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# --------------------------------------------------------------------------- #
# rate limiting
# --------------------------------------------------------------------------- #
@dataclass
class _Bucket:
    """Sliding-window counter for one client."""

    limit: int
    window_seconds: float = 60.0
    hits: deque[float] = field(default_factory=deque)

    def allow(self, now: float) -> bool:
        cutoff = now - self.window_seconds
        while self.hits and self.hits[0] <= cutoff:
            self.hits.popleft()
        if len(self.hits) >= self.limit:
            return False
        self.hits.append(now)
        return True

    def retry_after(self, now: float) -> int:
        if not self.hits:
            return 0
        return max(1, int(self.window_seconds - (now - self.hits[0])) + 1)


class RateLimiter:
    """In-process sliding-window limiter.

    Deliberately dependency-free and per-process: it protects a single-instance
    demo deployment from a runaway client without adding Redis. It is *not* a
    distributed quota - behind multiple replicas each keeps its own counters.
    """

    def __init__(self, limit: int = 0, window_seconds: float = 60.0) -> None:
        self._limit = limit
        self._window = window_seconds
        self._buckets: dict[str, _Bucket] = {}
        self._last_sweep = time.monotonic()

    def configure(self, limit: int, window_seconds: float = 60.0) -> None:
        """Adopt new settings, discarding state only when they actually change.

        Reconfiguring must not silently reset counters on every request, or the
        limit would never be reached.
        """
        if limit == self._limit and window_seconds == self._window:
            return
        self._limit = limit
        self._window = window_seconds
        self._buckets.clear()
        self._last_sweep = time.monotonic()

    def check(self, key: str) -> None:
        """Raise ``429`` when ``key`` has exceeded the configured limit."""
        now = time.monotonic()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = _Bucket(limit=self._limit, window_seconds=self._window)
        elif bucket.limit != self._limit:
            # Limit changed under us; keep the hits but re-apply the new ceiling.
            bucket.limit = self._limit

        if not bucket.allow(now):
            retry = bucket.retry_after(now)
            log.warning("ratelimit.exceeded", key=key, limit=self._limit, retry_after_s=retry)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please slow down.",
                headers={"Retry-After": str(retry)},
            )
        self._sweep(now)

    def _sweep(self, now: float) -> None:
        """Drop idle buckets so a long-running process does not grow unbounded."""
        if now - self._last_sweep < 300:
            return
        self._last_sweep = now
        cutoff = now - self._window
        for key in [k for k, b in self._buckets.items() if not b.hits or b.hits[-1] <= cutoff]:
            del self._buckets[key]

    def reset(self) -> None:
        self._buckets.clear()
        self._last_sweep = time.monotonic()


rate_limiter = RateLimiter()


def limit_ask(request: Request, settings: Settings = Depends(get_settings)) -> None:
    """Throttle the LLM-backed query endpoint per client IP."""
    if not settings.rate_limit_enabled or settings.ask_rate_limit_per_minute <= 0:
        return
    rate_limiter.configure(settings.ask_rate_limit_per_minute)
    rate_limiter.check(f"ask:{_client_ip(request)}")


__all__ = [
    "API_KEY_HEADER",
    "RateLimiter",
    "api_key_scheme",
    "limit_ask",
    "rate_limiter",
    "require_api_key",
]
