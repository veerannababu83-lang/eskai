"""Issue and validate HR-issued A2A access tokens."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from app.a2a.audit import audit_event
from app.a2a.session_helpers import resolve_user
from app.a2a.token_config import (
    A2A_JWT_ALGORITHM,
    A2A_JWT_AUDIENCE,
    A2A_JWT_ISSUER,
    A2A_JWT_SECRET,
    A2A_JWT_TTL_SECONDS,
    jwt_required_for_messages,
)
from app.a2a.token_store import token_store


class AccessTokenError(ValueError):
    pass


@dataclass(frozen=True)
class AccessTokenClaims:
    subject: str
    jti: str
    integrator_id: str
    iga: str
    expires_at: datetime


def _require_secret() -> str:
    if not A2A_JWT_SECRET:
        raise AccessTokenError(
            "A2A JWT is not configured. Set A2A_JWT_SECRET on the server."
        )
    return A2A_JWT_SECRET


def issue_access_token(
    *,
    iga: str,
    integrator_id: str = "default",
    user_verified: bool = False,
) -> dict[str, Any]:
    """Create a short-lived stateless access token for agent-to-agent calls."""
    secret = _require_secret()
    if not user_verified:
        resolve_user(iga)

    subject = f"usr_{uuid.uuid4().hex}"
    jti = uuid.uuid4().hex
    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=A2A_JWT_TTL_SECONDS)

    payload = {
        "iss": A2A_JWT_ISSUER,
        "aud": A2A_JWT_AUDIENCE,
        "sub": subject,
        "jti": jti,
        "iga": iga,
        "integrator_id": integrator_id,
        "integrator": integrator_id,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    access_token = jwt.encode(payload, secret, algorithm=A2A_JWT_ALGORITHM)

    audit_event(
        "token_issued",
        subject=subject,
        integrator_id=integrator_id,
        jti=jti,
        expires_at=expires_at.isoformat(),
    )
    return {
        "access_token": access_token,
        "token_type": "Bearer",
        "expires_in": A2A_JWT_TTL_SECONDS,
    }


def validate_access_token(token: str) -> AccessTokenClaims:
    """Validate Bearer access token and resolve employee identity from JWT claims."""
    if not token or not token.strip():
        raise AccessTokenError("Missing access token.")

    if not jwt_required_for_messages():
        raise AccessTokenError("JWT authentication is not enabled on this server.")

    secret = _require_secret()
    token = token.strip()

    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[A2A_JWT_ALGORITHM],
            audience=A2A_JWT_AUDIENCE,
            issuer=A2A_JWT_ISSUER,
            options={"require": ["exp", "sub", "jti", "iga"]},
        )
    except jwt.PyJWTError as exc:
        audit_event("token_rejected", reason=str(exc))
        raise AccessTokenError(f"Invalid access token: {exc}") from exc

    jti = str(claims["jti"])
    if token_store.is_revoked(jti):
        audit_event("token_rejected", reason="revoked", jti=jti)
        raise AccessTokenError("Access token has been revoked.")

    subject = str(claims["sub"])
    iga = str(claims.get("iga") or "").strip()
    if not iga:
        audit_event("token_rejected", reason="missing_iga_claim", subject=subject)
        raise AccessTokenError("Invalid access token: missing employee identity claim.")

    integrator_id = str(
        claims.get("integrator_id")
        or claims.get("integrator")
        or "default"
    )

    expires_at = datetime.fromtimestamp(int(claims["exp"]), tz=UTC)
    audit_event(
        "token_validated",
        subject=subject,
        jti=jti,
        integrator_id=integrator_id,
    )

    return AccessTokenClaims(
        subject=subject,
        jti=jti,
        integrator_id=integrator_id,
        iga=iga,
        expires_at=expires_at,
    )


def revoke_access_token(token: str) -> dict[str, str]:
    claims = validate_access_token(token)
    token_store.revoke_jti(claims.jti)
    audit_event("token_revoked", jti=claims.jti, subject=claims.subject)
    return {"status": "revoked", "jti": claims.jti}