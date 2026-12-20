"""Rate limiting for A2A token exchange endpoints."""

from __future__ import annotations

from starlette.requests import Request

from app.a2a.token_config import A2A_TOKEN_RATE_LIMIT_PER_MINUTE
from app.services.rate_limiter import _limiter, client_ip


class TokenRateLimitExceeded(Exception):
    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__("Token endpoint rate limit exceeded.")


async def enforce_token_rate_limit(request: Request, *, integrator_id: str = "default") -> None:
    key = f"a2a:token:{integrator_id}:{client_ip(request)}"
    allowed, retry_after = await _limiter.allow(
        key,
        A2A_TOKEN_RATE_LIMIT_PER_MINUTE,
        60.0,
    )
    if not allowed:
        raise TokenRateLimitExceeded(retry_after)