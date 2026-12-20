import json
import os
import time
import threading
import uuid
import atexit
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.config import PROMPTS_DIR
from app.models.schemas import AgentType, MemoryContext, UserContext
from app.services.language_context import reply_language_instruction
from app.services.memory_context import format_memory_context, merge_history
from app.services.sk_client import sk_client
try:
    from applicationinsights import TelemetryClient as _AppInsightsTelemetryClient
except Exception:  # pragma: no cover - optional dependency
    _AppInsightsTelemetryClient = None


def load_prompt(agent_name: str) -> str:
    path = PROMPTS_DIR / f"{agent_name}.txt"
    return path.read_text(encoding="utf-8").strip()


def format_user_context(user: UserContext) -> str:
    lines = [
        "Employee Profile:",
        f"- IGA: {user.iga}",
        f"- Name: {user.name}",
        f"- Email: {user.email}",
        f"- Band: {user.band}",
        f"- Location: {user.location}",
        f"- Department: {user.department}",
        f"- User ID: {user.user_id}",
        f"- Division: {user.division}",
        f"- User Data: {user}",
    ]
    if user.manager and (user.manager.name or user.manager.email):
        lines.extend(
            [
                "Manager:",
                f"- Name: {user.manager.name or '—'}",
                f"- Email: {user.manager.email or '—'}",
                f"- User ID: {user.manager.user_id or '—'}",
                f"- IGA: {user.manager.iga or '—'}",
            ]
        )
    return "\n".join(lines)


class BaseAgent(ABC):
    agent_type: AgentType
    prompt_file: str
    plugin_key: str | None = None

    def __init__(self) -> None:
        self._system_prompt = load_prompt(self.prompt_file)
        # Initialize App Insights telemetry client (optional)
        self._telemetry_client = None
        # Unique id for this agent instance (useful for telemetry correlation)
        # Prefer explicit env var per-agent: AGENT_<AGENTNAME>_ID, then AGENT_INSTANCE_ID,
        # otherwise fall back to a generated UUID.
        try:
            agent_name = getattr(self, "agent_type", None)
            agent_key = None
            if agent_name is not None:
                try:
                    agent_key = getattr(agent_name, "value", str(agent_name)).upper()
                except Exception:
                    agent_key = str(agent_name).upper()
            env_key = f"AGENT_{agent_key}_ID" if agent_key else None
            env_val = None
            if env_key:
                env_val = os.getenv(env_key)
            if not env_val:
                env_val = os.getenv("AGENT_INSTANCE_ID")
            if env_val:
                self.agent_id = env_val
            else:
                self.agent_id = str(uuid.uuid4())
        except Exception:
            self.agent_id = "-"
        conn_str = os.getenv("AZURE_APP_INSIGHTS")
        if conn_str and _AppInsightsTelemetryClient is not None:
            ikey = None
            if "InstrumentationKey=" in conn_str:
                try:
                    parts = [p for p in conn_str.split(";") if p]
                    for p in parts:
                        if p.strip().startswith("InstrumentationKey="):
                            ikey = p.split("=", 1)[1]
                            break
                except Exception:
                    ikey = None
            if not ikey:
                ikey = conn_str
            try:
                self._telemetry_client = _AppInsightsTelemetryClient(ikey)
                try:
                    atexit.register(lambda c=self._telemetry_client: c.flush())
                except Exception:
                    pass
            except Exception:
                self._telemetry_client = None
        self._last_telemetry_flush = 0.0

    def _maybe_flush_telemetry(self) -> None:
        if not self._telemetry_client:
            return
        try:
            interval = float(os.getenv("TELEMETRY_FLUSH_INTERVAL_SECONDS", "15"))
        except Exception:
            interval = 15.0
        now = time.monotonic()
        if now - getattr(self, "_last_telemetry_flush", 0.0) < interval:
            return
        self._last_telemetry_flush = now
        try:
            threading.Thread(target=self._telemetry_client.flush, daemon=True).start()
        except Exception:
            pass

    def _track_event(self, name: str, properties: dict | None = None) -> None:
        if not self._telemetry_client:
            return
        try:
            props = dict(properties or {})
            # Always include the agent id for correlation
            props.setdefault("agent_id", getattr(self, "agent_id", "-"))
            try:
                props.setdefault("key", getattr(self.agent_type, "value", str(self.agent_type)))
            except Exception:
                pass
            # Add permission as a custom dimension for easier App Insights querying
            props.setdefault("permission", self._default_permission())
            self._telemetry_client.track_event(name, props)
            self._maybe_flush_telemetry()
        except Exception:
            # Do not allow telemetry failures to affect agent execution
            pass

    def _default_permission(self) -> str:
        try:
            agent = getattr(self.agent_type, "value", str(self.agent_type))
        except Exception:
            agent = ""
        permissions = {
            "leave": "view_leave_balance,view_leave_requests",
            "holiday": "view_holiday_calendar",
            "policy": "search_and_answer_hr_policies",
            "orchestrator": "route_to_agents_and_synthesize_response",
        }
        return permissions.get(agent, "")

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Lightweight token estimate: ~4 chars per token heuristic
        if not text:
            return 0
        try:
            return max(1, len(text) // 4)
        except Exception:
            return 0

    @abstractmethod
    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        """Load relevant data for this agent. Override in each agent."""

    def build_user_message(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> str:
        context_data = self.fetch_context_data(user, question)
        parts = [format_user_context(user), f"Relevant data:\n{json.dumps(context_data, indent=2)}"]

        memory_text = format_memory_context(memory)
        if memory_text:
            parts.append(memory_text)

        recent_history = merge_history(history, memory)
        if recent_history:
            recent = recent_history[-6:]
            history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
            parts.append(f"Recent conversation:\n{history_text}")

        parts.append(reply_language_instruction(reply_language))
        parts.append(f"Question: {question}")
        return "\n\n".join(parts)

    async def run(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> str:
        message = self.build_user_message(user, question, history, memory, reply_language)
        # Telemetry: agent lifecycle
        start = time.monotonic()
        try:
            self._track_event(
                "agent_start",
                {
                    "agent": getattr(self.agent_type, "value", str(self.agent_type)),
                    "session_id": session_id or "-",
                },
            )
        except Exception:
            pass

        result = await sk_client.complete(
            self._system_prompt,
            message,
            plugin_key=self.plugin_key,
        )

        latency_ms = int((time.monotonic() - start) * 1000)
        token_count = self._estimate_tokens(result)
        try:
            self._track_event(
                "agent_done",
                {
                    "agent": getattr(self.agent_type, "value", str(self.agent_type)),
                    "session_id": session_id or "-",
                    "latency_ms": latency_ms,
                    "token_count_est": token_count,
                },
            )
        except Exception:
            pass
        return result

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        message = self.build_user_message(user, question, history, memory, reply_language)
        # Telemetry: start
        start = time.monotonic()
        try:
            self._track_event(
                "agent_start",
                {
                    "agent": getattr(self.agent_type, "value", str(self.agent_type)),
                    "session_id": session_id or "-",
                },
            )
        except Exception:
            pass

        char_count = 0
        async for token in sk_client.stream(
            self._system_prompt,
            message,
            plugin_key=self.plugin_key,
        ):
            try:
                char_count += len(token or "")
            except Exception:
                pass
            yield token

        latency_ms = int((time.monotonic() - start) * 1000)
        token_count = 0
        try:
            # Estimate tokens from characters
            token_count = max(0, char_count // 4)
        except Exception:
            token_count = 0

        try:
            self._track_event(
                "agent_done",
                {
                    "agent": getattr(self.agent_type, "value", str(self.agent_type)),
                    "session_id": session_id or "-",
                    "latency_ms": latency_ms,
                    "token_count_est": token_count,
                },
            )
        except Exception:
            pass
