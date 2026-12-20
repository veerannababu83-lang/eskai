"""Resolve employee identity from JWT access tokens or legacy IGA metadata."""

from __future__ import annotations

from typing import Any

from app.a2a.audit import audit_event
from app.a2a.auth import (
    a2a_api_key_required,
    extract_access_token_from_headers,
    extract_api_key_from_headers,
    extract_legacy_iga_from_headers,
    validate_api_key,
)
from app.a2a.token_config import A2A_ALLOW_LEGACY_IGA, jwt_required_for_messages
from app.a2a.token_service import AccessTokenError, validate_access_token


class IdentityResolutionError(ValueError):
    pass


def resolve_employee_identity(headers: dict[str, str]) -> dict[str, Any]:
    """
    Resolve employee IGA for an A2A call.

    Returns state fields: iga, access_token_subject, integrator_id (optional).
    """
    if a2a_api_key_required():
        provided = extract_api_key_from_headers(headers)
        if not validate_api_key(provided):
            raise IdentityResolutionError(
                "Missing or invalid integrator API key. "
                "See /a2a/integrator.json for required headers."
            )

    access_token = extract_access_token_from_headers(headers)
    if access_token:
        try:
            claims = validate_access_token(access_token)
        except AccessTokenError as exc:
            raise IdentityResolutionError(str(exc)) from exc
        return {
            "iga": claims.iga,
            "access_token_subject": claims.subject,
            "integrator_id": claims.integrator_id,
            "auth_mode": "bearer",
        }

    if jwt_required_for_messages() and not A2A_ALLOW_LEGACY_IGA:
        raise IdentityResolutionError(
            "Missing employee access token. "
            "Obtain one from POST /a2a/auth/token and send Authorization: Bearer <token>."
        )

    iga = extract_legacy_iga_from_headers(headers)
    if iga:
        if jwt_required_for_messages():
            audit_event("legacy_iga_used", iga=iga)
        return {"iga": iga, "auth_mode": "legacy_iga"}

    raise IdentityResolutionError(
        "Missing employee identity. Use Authorization: Bearer <access_token> "
        "from POST /a2a/auth/token."
        + (
            " Legacy metadata 'iga' is also accepted while A2A_ALLOW_LEGACY_IGA=true."
            if A2A_ALLOW_LEGACY_IGA
            else ""
        )
    )