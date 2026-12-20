from __future__ import annotations

import logging
import os
import time
import threading
import atexit
from contextlib import contextmanager

from app.config import settings

logger = logging.getLogger(__name__)

# Application Insights telemetry client (best-effort)
_ai_client = None
try:
    from applicationinsights import TelemetryClient as _AppInsightsTelemetryClient
except Exception:
    _AppInsightsTelemetryClient = None

try:
    conn = os.getenv("AZURE_APP_INSIGHTS")
    if conn and _AppInsightsTelemetryClient is not None:
        ikey = None
        if "InstrumentationKey=" in conn:
            for part in conn.split(";"):
                if part.strip().startswith("InstrumentationKey="):
                    ikey = part.split("=", 1)[1].strip()
                    break
        else:
            ikey = conn
        if ikey:
            _ai_client = _AppInsightsTelemetryClient(ikey)
except Exception:
    _ai_client = None

_last_ai_flush = 0.0

if _ai_client is not None:
    try:
        atexit.register(lambda c=_ai_client: c.flush())
    except Exception:
        pass


def _maybe_flush_ai() -> None:
    global _last_ai_flush
    if _ai_client is None:
        return
    try:
        interval = float(os.getenv("TELEMETRY_FLUSH_INTERVAL_SECONDS", "15"))
    except Exception:
        interval = 15.0
    now = time.monotonic()
    if now - _last_ai_flush < interval:
        return
    _last_ai_flush = now
    try:
        threading.Thread(target=_ai_client.flush, daemon=True).start()
    except Exception:
        pass


@contextmanager
def policy_step(step: str, agent_id: str | None = None, session_id: str | None = None):
    if not settings.policy_flow_timing:
        yield
        return
    start = time.perf_counter()
    yield
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if agent_id or session_id:
        logger.info("policy_flow %s=%sms agent_id=%s session_id=%s", step, elapsed_ms, agent_id, session_id)
    else:
        logger.info("policy_flow %s=%sms", step, elapsed_ms)
    if _ai_client is not None:
        try:
            props = {"step": step, "elapsed_ms": str(elapsed_ms)}
            if agent_id:
                props["agent_id"] = str(agent_id)
            if session_id:
                props["session_id"] = str(session_id)
            _ai_client.track_event("policy_flow", props)
            _maybe_flush_ai()
        except Exception:
            pass


@contextmanager
def chat_step(step: str, agent_id: str | None = None, session_id: str | None = None):
    if not settings.policy_flow_timing:
        yield
        return
    start = time.perf_counter()
    yield
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if agent_id or session_id:
        logger.info("chat_flow %s=%sms agent_id=%s session_id=%s", step, elapsed_ms, agent_id, session_id)
    else:
        logger.info("chat_flow %s=%sms", step, elapsed_ms)
    if _ai_client is not None:
        try:
            props = {"step": step, "elapsed_ms": str(elapsed_ms)}
            if agent_id:
                props["agent_id"] = str(agent_id)
            if session_id:
                props["session_id"] = str(session_id)
            _ai_client.track_event("chat_flow", props)
            _maybe_flush_ai()
        except Exception:
            pass


@contextmanager
def orchestrator_step(step: str, agent_id: str | None = None, session_id: str | None = None):
    if not settings.policy_flow_timing:
        yield
        return
    start = time.perf_counter()
    yield
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if agent_id or session_id:
        logger.info("orchestrator_flow %s=%sms agent_id=%s session_id=%s", step, elapsed_ms, agent_id, session_id)
    else:
        logger.info("orchestrator_flow %s=%sms", step, elapsed_ms)
    if _ai_client is not None:
        try:
            props = {"step": step, "elapsed_ms": str(elapsed_ms)}
            if agent_id:
                props["agent_id"] = str(agent_id)
            if session_id:
                props["session_id"] = str(session_id)
            _ai_client.track_event("orchestrator_flow", props)
            _maybe_flush_ai()
        except Exception:
            pass
