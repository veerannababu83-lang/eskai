"""In-memory sliding-window rate limiting (per process)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import settings

logger = logging.getLogger(__name__)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def allow(self, key: str, limit: int, window_seconds: float) -> tuple[bool, int]:
        now = time.monotonic()
        async with self._lock:
            window = self._hits[key]
            cutoff = now - window_seconds
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= limit:
                retry_after = int(window[0] + window_seconds - now) + 1
                return False, max(retry_after, 1)
            window.append(now)
            return True, 0

    async def reset(self) -> None:
        async with self._lock:
            self._hits.clear()


_limiter = SlidingWindowLimiter()


def _raise_rate_limit(scope: str, retry_after: int) -> None:
    logger.warning("Rate limit exceeded: scope=%s retry_after=%ss", scope, retry_after)
    raise HTTPException(
        status_code=429,
        detail="Too many requests. Please wait and try again.",
        headers={"Retry-After": str(retry_after)},
    )


async def enforce_chat_rate_limit(iga: str) -> None:
    if not settings.rate_limit_enabled:
        return
    allowed, retry_after = await _limiter.allow(
        f"chat:{iga}",
        settings.rate_limit_chat_per_minute,
        60.0,
    )
    if not allowed:
        _raise_rate_limit("chat", retry_after)


async def enforce_api_rate_limit(request: Request, *, iga: str | None = None) -> None:
    if not settings.rate_limit_enabled:
        return
    key = f"api:iga:{iga}" if iga else f"api:ip:{client_ip(request)}"
    allowed, retry_after = await _limiter.allow(
        key,
        settings.rate_limit_api_per_minute,
        60.0,
    )
    if not allowed:
        _raise_rate_limit("api", retry_after)


async def enforce_upload_rate_limit(request: Request) -> None:
    if not settings.rate_limit_enabled:
        return
    allowed, retry_after = await _limiter.allow(
        f"upload:{client_ip(request)}",
        settings.rate_limit_upload_per_hour,
        3600.0,
    )
    if not allowed:
        _raise_rate_limit("upload", retry_after)
