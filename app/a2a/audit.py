"""Structured audit logging for A2A token and identity events."""

from __future__ import annotations

import logging
from typing import Any

from app.a2a.token_config import A2A_AUDIT_LOG_ENABLED

logger = logging.getLogger("app.a2a.audit")


def audit_event(event: str, **fields: Any) -> None:
    if not A2A_AUDIT_LOG_ENABLED:
        return
    safe_fields = {key: value for key, value in fields.items() if value is not None}
    logger.warning("A2A_AUDIT event=%s %s", event, safe_fields)