"""Validate employee assertions from corporate IdP or integrator backends."""

from __future__ import annotations

import logging
from typing import Any

import jwt

from app.a2a.audit import audit_event
from app.a2a.token_config import (
    A2A_ASSERTION_ALGORITHMS,
    A2A_ASSERTION_AUDIENCE,
    A2A_ASSERTION_HS256_SECRET,
    A2A_ASSERTION_IGA_CLAIM,
    A2A_ASSERTION_ISSUER,
    A2A_ASSERTION_JWKS_URL,
)

logger = logging.getLogger(__name__)

_jwk_client: jwt.PyJWKClient | None = None


class EmployeeAssertionError(ValueError):
    pass


def _get_jwk_client() -> jwt.PyJWKClient:
    global _jwk_client
    if _jwk_client is None:
        if not A2A_ASSERTION_JWKS_URL:
            raise EmployeeAssertionError("A2A_ASSERTION_JWKS_URL is not configured.")
        _jwk_client = jwt.PyJWKClient(A2A_ASSERTION_JWKS_URL)
    return _jwk_client


def _decode_options() -> dict[str, bool]:
    return {
        "verify_signature": True,
        "verify_exp": True,
        "verify_aud": bool(A2A_ASSERTION_AUDIENCE),
        "verify_iss": bool(A2A_ASSERTION_ISSUER),
    }


def _extract_iga_from_claims(claims: dict[str, Any]) -> str:
    for key in (
        A2A_ASSERTION_IGA_CLAIM,
        "iga",
        "employee_iga",
        "employeeId",
        "employee_id",
    ):
        value = claims.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    sub = claims.get("sub")
    if sub is not None and str(sub).strip():
        return str(sub).strip()

    raise EmployeeAssertionError(
        f"Employee assertion missing IGA claim ({A2A_ASSERTION_IGA_CLAIM})."
    )


def validate_employee_assertion(token: str) -> str:
    """Validate a signed employee assertion JWT and return the resolved IGA."""
    if not token or not token.strip():
        raise EmployeeAssertionError("employee_assertion is required.")

    token = token.strip()
    decode_kwargs: dict[str, Any] = {
        "algorithms": A2A_ASSERTION_ALGORITHMS,
        "options": _decode_options(),
    }
    if A2A_ASSERTION_AUDIENCE:
        decode_kwargs["audience"] = A2A_ASSERTION_AUDIENCE
    if A2A_ASSERTION_ISSUER:
        decode_kwargs["issuer"] = A2A_ASSERTION_ISSUER

    last_error: Exception | None = None

    if A2A_ASSERTION_JWKS_URL:
        try:
            signing_key = _get_jwk_client().get_signing_key_from_jwt(token)
            claims = jwt.decode(token, signing_key.key, **decode_kwargs)
            iga = _extract_iga_from_claims(claims)
            audit_event(
                "assertion_validated",
                method="jwks",
                iga=iga,
                issuer=claims.get("iss"),
                subject=claims.get("sub"),
            )
            return iga
        except Exception as exc:
            last_error = exc
            logger.debug("JWKS assertion validation failed: %s", exc)

    if A2A_ASSERTION_HS256_SECRET:
        try:
            claims = jwt.decode(
                token,
                A2A_ASSERTION_HS256_SECRET,
                algorithms=["HS256"],
                options=_decode_options(),
                audience=A2A_ASSERTION_AUDIENCE or None,
                issuer=A2A_ASSERTION_ISSUER or None,
            )
            iga = _extract_iga_from_claims(claims)
            audit_event(
                "assertion_validated",
                method="hs256",
                iga=iga,
                issuer=claims.get("iss"),
                subject=claims.get("sub"),
            )
            return iga
        except Exception as exc:
            last_error = exc
            logger.debug("HS256 assertion validation failed: %s", exc)

    if A2A_ASSERTION_JWKS_URL or A2A_ASSERTION_HS256_SECRET:
        raise EmployeeAssertionError(
            f"Invalid employee assertion: {last_error or 'validation failed'}"
        ) from last_error

    raise EmployeeAssertionError(
        "Employee assertion validation is not configured. "
        "Set A2A_ASSERTION_JWKS_URL and/or A2A_ASSERTION_HS256_SECRET, "
        "or use A2A_TOKEN_DEV_ALLOW_RAW_IGA for local development only."
    )