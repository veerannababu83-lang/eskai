"""Token exchange and revocation endpoints for A2A integrators."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.a2a.audit import audit_event
from app.a2a.auth import (
    a2a_api_key_required,
    extract_api_key_from_request,
    validate_api_key,
    validate_a2a_user_key
)
from app.a2a.employee_assertion import EmployeeAssertionError, validate_employee_assertion
from app.a2a.session_helpers import resolve_user
from app.a2a.token_config import (
    A2A_TOKEN_DEV_ALLOW_RAW_IGA,
    token_exchange_configured,
)
from app.a2a.token_rate_limit import TokenRateLimitExceeded, enforce_token_rate_limit
from app.a2a.token_service import AccessTokenError, issue_access_token, revoke_access_token


class TokenExchangeRequest(BaseModel):
    employee_assertion: str | None = Field(default=None, alias="employeeAssertion")
    iga: str | None = None
    integrator_id: str | None = Field(default=None, alias="integratorId")

    model_config = {"populate_by_name": True}


class TokenRevokeRequest(BaseModel):
    access_token: str | None = Field(default=None, alias="accessToken")

    model_config = {"populate_by_name": True}


def _require_integrator_auth(request) -> str:
    if not a2a_api_key_required():
        return "default"
    provided = extract_api_key_from_request(request)
    if not validate_api_key(provided):
        raise PermissionError("Missing or invalid integrator API key.")
    return "default"


async def exchange_a2a_token(request, payload: TokenExchangeRequest) -> dict:
    if not token_exchange_configured():
        raise RuntimeError(
            "Token exchange is not configured. Set A2A_JWT_SECRET on the server."
        )

    try:
        integrator_id = _require_integrator_auth(request)
        await enforce_token_rate_limit(request, integrator_id=integrator_id)
    except TokenRateLimitExceeded as exc:
        raise RuntimeError(f"Rate limit exceeded. Retry after {exc.retry_after}s.") from exc
    except PermissionError:
        raise

    iga: str | None = None

    if payload.employee_assertion:
        try:
            iga = validate_employee_assertion(payload.employee_assertion)
        except EmployeeAssertionError as exc:
            audit_event("token_exchange_rejected", reason=str(exc))
            raise ValueError(str(exc)) from exc
    elif payload.iga and A2A_TOKEN_DEV_ALLOW_RAW_IGA:
        iga = payload.iga.strip()
        audit_event("token_exchange_dev_raw_iga", iga=iga)
    else:
        raise ValueError(
            "employee_assertion is required. "
            "For local dev only, set A2A_TOKEN_DEV_ALLOW_RAW_IGA=true and send iga."
        )

    integrator_id = payload.integrator_id or integrator_id
    try:
        resolve_user(iga)
    except ValueError as exc:
        audit_event("token_exchange_rejected", reason=str(exc), iga=iga)
        raise ValueError(str(exc)) from exc

    if not validate_a2a_user_key(request):
        audit_event("token_exchange_rejected", reason="Invalid or missing user_key header", iga=iga)
        raise PermissionError("Missing or invalid user key.")

    return issue_access_token(
        iga=iga,
        integrator_id=integrator_id,
        user_verified=True,
    )


async def revoke_a2a_token(request, payload: TokenRevokeRequest) -> dict:
    try:
        _require_integrator_auth(request)
    except PermissionError:
        raise
    
    if not validate_a2a_user_key(request):
        audit_event("token_exchange_rejected", reason = "Invalid or missing user_key header")
        raise PermissionError("Missing or invalid user key.")

    token = payload.access_token
    if not token:
        raise ValueError("access_token is required.")

    try:
        return revoke_access_token(token)
    except AccessTokenError as exc:
        raise ValueError(str(exc)) from exc