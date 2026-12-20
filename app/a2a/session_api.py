"""A2A integrator session lifecycle helpers."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from app.a2a.auth import extract_access_token_from_headers
from app.a2a.hr_identity import IdentityResolutionError, resolve_employee_identity
from app.services.analytics_service import analytics_service
from app.services.chat_store import chat_store
from app.services.session_cache import session_cache


class A2ASessionCloseRequest(BaseModel):
    """Close an A2A conversation thread (maps contextId to backend session_id)."""

    iga: str | None = None
    session_id: str | None = None
    context_id: str | None = Field(default=None, alias="contextId")

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def require_session_identifier(self) -> A2ASessionCloseRequest:
        if not (self.session_id or self.context_id):
            raise ValueError("Either contextId or session_id is required.")
        return self

    @property
    def resolved_session_id(self) -> str:
        return self.session_id or self.context_id or ""


class SessionNotFoundError(LookupError):
    pass


def resolve_iga_for_session_close(
    payload: A2ASessionCloseRequest,
    headers: dict[str, str],
) -> str:
    if payload.iga:
        return payload.iga.strip()
    identity = resolve_employee_identity(headers)
    return str(identity["iga"])


async def close_a2a_session(
    session_id: str,
    *,
    iga: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    header_map = {key.lower(): value for key, value in (headers or {}).items()}
    resolved_iga = iga
    if not resolved_iga:
        if extract_access_token_from_headers(header_map):
            resolved_iga = resolve_employee_identity(header_map)["iga"]
        else:
            raise IdentityResolutionError(
                "Missing employee identity. Send Authorization: Bearer <access_token> "
                "or include iga while A2A_ALLOW_LEGACY_IGA=true."
            )

    session = await chat_store.close_session(session_id, resolved_iga)
    if not session:
        raise SessionNotFoundError(f"Session not found for contextId/session_id={session_id}")

    session_cache.invalidate(session_id)

    await analytics_service.log_event(
        iga=resolved_iga,
        event_type="session_close",
        session_id=session_id,
        metadata={"status": session.status, "source": "a2a"},
    )

    return {
        "session_id": session.session_id,
        "contextId": session.session_id,
        "status": session.status,
    }