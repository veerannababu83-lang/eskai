"""A2A JWT token exchange configuration (env-driven)."""

from __future__ import annotations

import os


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


A2A_JWT_SECRET = os.getenv("A2A_JWT_SECRET", "test1").strip()
A2A_JWT_ISSUER = os.getenv("A2A_JWT_ISSUER", "6eskai-hr-a2a").strip()
A2A_JWT_AUDIENCE = os.getenv("A2A_JWT_AUDIENCE", "a2a-integrator").strip()
A2A_JWT_ALGORITHM = os.getenv("A2A_JWT_ALGORITHM", "HS256").strip()
A2A_JWT_TTL_SECONDS = int(os.getenv("A2A_JWT_TTL_SECONDS", "5400"))

A2A_JWT_ENABLED = _env_bool("A2A_JWT_ENABLED", default=bool(A2A_JWT_SECRET))
A2A_ALLOW_LEGACY_IGA = _env_bool(
    "A2A_ALLOW_LEGACY_IGA",
    default=not A2A_JWT_ENABLED,
)

# Phase 3 — external employee assertion (corporate IdP / integrator-signed JWT)
A2A_ASSERTION_JWKS_URL = os.getenv("A2A_ASSERTION_JWKS_URL", "").strip()
A2A_ASSERTION_ISSUER = os.getenv("A2A_ASSERTION_ISSUER", "").strip()
A2A_ASSERTION_AUDIENCE = os.getenv("A2A_ASSERTION_AUDIENCE", "").strip()
A2A_ASSERTION_HS256_SECRET = os.getenv("A2A_ASSERTION_HS256_SECRET", "").strip()
A2A_ASSERTION_IGA_CLAIM = os.getenv("A2A_ASSERTION_IGA_CLAIM", "iga").strip()
A2A_ASSERTION_ALGORITHMS = [
    part.strip()
    for part in os.getenv("A2A_ASSERTION_ALGORITHMS", "RS256,HS256").split(",")
    if part.strip()
]

# Local dev only — token exchange with raw iga (no assertion JWT)
A2A_TOKEN_DEV_ALLOW_RAW_IGA = _env_bool("A2A_TOKEN_DEV_ALLOW_RAW_IGA", default=True)

# Phase 4
A2A_AUDIT_LOG_ENABLED = _env_bool("A2A_AUDIT_LOG_ENABLED", default=True)
A2A_TOKEN_RATE_LIMIT_PER_MINUTE = int(os.getenv("A2A_TOKEN_RATE_LIMIT_PER_MINUTE", "30"))


def jwt_required_for_messages() -> bool:
    """When True, A2A message calls must use Bearer access tokens (unless legacy allowed)."""
    return A2A_JWT_ENABLED and bool(A2A_JWT_SECRET)


def token_exchange_configured() -> bool:
    return jwt_required_for_messages()