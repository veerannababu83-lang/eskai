"""Optional A2A integrator authentication (HTTP + gRPC)."""

from __future__ import annotations

import os

from starlette.requests import Request

A2A_API_KEY = os.getenv("A2A_API_KEY", "").strip()
A2A_API_KEY_HEADER = os.getenv("A2A_API_KEY_HEADER", "X-API-Key").strip() or "X-API-Key"
A2A_USER_KEY = os.getenv("A2A_USER_KEY", "").strip()

def a2a_api_key_required() -> bool:
    return bool(A2A_API_KEY)


def _normalize_header(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _looks_like_jwt(value: str) -> bool:
    return value.count(".") == 2 and len(value) > 20


def extract_access_token_from_headers(headers: dict[str, str]) -> str | None:
    """Extract HR-issued employee access token from Authorization: Bearer."""
    auth = _normalize_header(headers.get("authorization"))
    if not auth or not auth.lower().startswith("bearer "):
        return None
    token = _normalize_header(auth[7:])
    if not token or not _looks_like_jwt(token):
        return None
    return token


def extract_api_key_from_headers(headers: dict[str, str]) -> str | None:
    lower_headers = {key.lower(): value for key, value in headers.items()}

    direct = _normalize_header(lower_headers.get(A2A_API_KEY_HEADER.lower()))
    if direct:
        return direct

    auth = _normalize_header(lower_headers.get("authorization"))
    if auth and auth.lower().startswith("bearer "):
        token = _normalize_header(auth[7:])
        if token and not _looks_like_jwt(token):
            return token
    return None


def extract_legacy_iga_from_headers(headers: dict[str, str]) -> str | None:
    lower_headers = {key.lower(): value for key, value in headers.items()}
    for key in ("iga", "x-iga", "employee_iga"):
        value = _normalize_header(lower_headers.get(key))
        if value:
            return value
    return None


def extract_api_key_from_request(request: Request) -> str | None:
    return extract_api_key_from_headers(dict(request.headers))


def validate_api_key(provided: str | None) -> bool:
    if not a2a_api_key_required():
        return True
    return provided == A2A_API_KEY


def is_public_a2a_path(path: str) -> bool:
    public_suffixes = (
        "/health",
        "/agent-card.json",
        "/.well-known/agent-card.json",
        "/integrator.json",
        "/proto/a2a.proto",
    )
    normalized = path.rstrip("/")
    return any(normalized.endswith(suffix.rstrip("/")) for suffix in public_suffixes)

def validate_a2a_user_key(request: Request) -> bool:
    if not A2A_USER_KEY:
        return True
    lower_headers = {key.lower(): value for key, value in request.headers.items()}
    provided = _normalize_header(lower_headers.get("user_key"))
    return provided == A2A_USER_KEY