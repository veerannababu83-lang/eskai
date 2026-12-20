"""Rate-limit middleware for API routes with IGA in path or query."""

from __future__ import annotations

import logging

from fastapi import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.config import settings
from app.services.rate_limiter import client_ip, enforce_api_rate_limit

logger = logging.getLogger(__name__)

_SKIP_PATHS = frozenset({"/health", "/docs", "/openapi.json", "/redoc"})


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if not settings.rate_limit_enabled:
            return await call_next(request)

        path = request.url.path
        if path in _SKIP_PATHS or not path.startswith("/api/"):
            return await call_next(request)

        # Chat and uploads enforce stricter limits inside route handlers.
        if path.startswith("/api/chat/") or path.startswith("/api/policies/upload"):
            return await call_next(request)

        iga = request.path_params.get("iga") or request.query_params.get("iga")
        try:
            await enforce_api_rate_limit(request, iga=iga)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )

        return await call_next(request)
