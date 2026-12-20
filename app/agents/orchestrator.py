import asyncio
import json
import os
import time
import threading
import uuid
import atexit
from collections.abc import AsyncIterator

from app.agents.base import load_prompt
from app.agents.registry import AGENT_REGISTRY
from app.config import settings
from app.models.schemas import (
    AgentTask,
    AgentType,
    MemoryContext,
    OrchestratorPlan,
    StreamEvent,
    StreamEventType,
    UserContext,
)
from app.services.leave_actions import try_leave_balance_reply
from app.services.fast_router import agent_skips_memory, try_fast_route
from app.services.language_context import reply_language_instruction, resolve_reply_language
from app.services.memory_context import format_memory_context, merge_history
from app.services.memory_service import memory_service
from app.services.policy.flow_timing import orchestrator_step
from app.services.policy.query_rewriter import rephrase_policy_query
from app.services.sk_client import sk_client
from app.services.hr_data import hr_data
try:
    from applicationinsights import TelemetryClient as _AppInsightsTelemetryClient
except Exception:  # pragma: no cover - optional dependency
    _AppInsightsTelemetryClient = None

CONSOLIDATED_AGENT = "assistant"

POLICY_STATUS_UNDERSTAND = "Understanding your question..."

AGENT_STATUS_MESSAGES = {
    AgentType.ASSISTANT: "Getting your answer...",
    AgentType.LEAVE: "Checking leave records...",
    AgentType.HOLIDAY: "Loading holiday calendar...",
    AgentType.SLT: "Checking SLT nominees...",
    AgentType.SERVICENOW: "Fetching your SNOW tickets...",
    AgentType.POLICY: "Searching HR policies...",
    AgentType.CLARIFICATION: "Understanding your request...",
    AgentType.OT: "Checking overtime records...",
}


class OrchestratorAgent:
    agent_type = AgentType.ORCHESTRATOR
    prompt_file = "orchestrator"

    def __init__(self) -> None:
        self._system_prompt = load_prompt(self.prompt_file)
        self._synthesis_prompt = load_prompt("synthesizer")
        # Initialize Azure Application Insights for orchestrator (optional)
        self._telemetry_client = None
        # unique id for orchestrator instance — prefer ORCHESTRATOR_ID then AGENT_INSTANCE_ID
        try:
            env_val = os.getenv("ORCHESTRATOR_ID") or os.getenv("AGENT_INSTANCE_ID")
            if env_val:
                self.agent_id = env_val
            else:
                self.agent_id = str(uuid.uuid4())
        except Exception:
            self.agent_id = "-"
        conn_str = os.getenv("AZURE_APP_INSIGHTS")
        if conn_str and _AppInsightsTelemetryClient is not None:
            # Try to extract InstrumentationKey from connection string if present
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

            # Fall back: use the whole conn_str as instrumentation key if parsing failed
            if not ikey:
                ikey = conn_str

            try:
                self._telemetry_client = _AppInsightsTelemetryClient(ikey)
                try:
                    atexit.register(lambda c=self._telemetry_client: c.flush())
                except Exception:
                    pass
                # Send a quick start/test event so we can verify setup
                try:
                    # include orchestrator id for correlation
                    self._telemetry_client.track_event(
                        "orchestrator_initialized",
                        {"module": "orchestrator", "orchestrator_id": getattr(self, "agent_id", "-")},
                    )
                except Exception:
                    # Swallow telemetry errors — instrumentation should not break app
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
            props.setdefault("orchestrator_id", getattr(self, "agent_id", "-"))
            props.setdefault("key", "orchestrator")
            props.setdefault("permission", "route_to_agents_and_synthesize_response")
            self._telemetry_client.track_event(name, props)
            self._maybe_flush_telemetry()
        except Exception:
            pass

    @staticmethod
    def _permission_for_agent(agent: AgentType) -> str:
        permissions = {
            AgentType.LEAVE: "view_leave_balance,view_leave_requests,submit_leave_request",
            AgentType.HOLIDAY: "view_holiday_calendar",
            AgentType.POLICY: "search_and_answer_hr_policies",
        }
        return permissions.get(agent, "")

    async def plan(
        self,
        user: UserContext,
        message: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> OrchestratorPlan:
        parts = [
            f"Employee: {user.name} ({user.email}), Band {user.band}, {user.location}",
            f"Message: {message}",
        ]
        memory_text = format_memory_context(memory)
        if memory_text:
            
            parts.insert(1, memory_text)

        recent_history = merge_history(history, memory)
        if recent_history:
            history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent_history[-8:])
            parts.insert(1 if not memory_text else 2, f"Recent conversation:\n{history_text}")

        parts.append(reply_language_instruction(reply_language))
        planner_message = "\n\n".join(parts)
        raw = await sk_client.complete(
            self._system_prompt,
            planner_message,
            temperature=1,
            mock_fn="orchestrator",
        )
        return self._parse_plan(raw, message)

    def _parse_plan(self, raw: str, fallback_message: str) -> OrchestratorPlan:
        try:
            cleaned = raw.strip()

            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            data = json.loads(cleaned)

            if not isinstance(data, dict):
                raise ValueError("Plan must be a JSON object")

            tasks = [
                AgentTask(
                    agent=AgentType(t["agent"]),
                    question=t["question"],
                    confidence=float(t.get("confidence", 1.0)),
                )
                for t in data.get("tasks", [])
            ]

            if not tasks:
                raise ValueError("No tasks in plan")
            return OrchestratorPlan(tasks=tasks, reasoning=data.get("reasoning", ""))
        except (json.JSONDecodeError, ValueError, KeyError):

            return OrchestratorPlan(
                reasoning="Could not parse plan — requesting clarification.",
                tasks=[
                    AgentTask(
                        agent=AgentType.CLARIFICATION,
                        question=fallback_message,
                        confidence=1,
                    )
                ],
            )

    async def _prepare_policy_task(
        self,
        user: UserContext,
        message: str,
        history: list[dict[str, str]] | None,
        task: AgentTask,
    ) -> AgentTask:
        search_question = await rephrase_policy_query(user, task.question, history)
        return task.model_copy(
            update={
                "question": task.question,
                "search_question": search_question,
            }
        )

    @staticmethod
    def _plan_needs_memory(plan: OrchestratorPlan) -> bool:
        """Cosmos semantic/episodic memory is only used when synthesizing multi-part answers."""
        return len(plan.tasks) > 1

    async def execute_stream(
        self,
        user: UserContext,
        message: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        language_hint: str | None = None,
        emit_status_events: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        resolved_language = resolve_reply_language(message, language_hint or reply_language)
        start = time.monotonic()
        # telemetry: record incoming orchestrator request
        try:
            # include only minimal orchestrator metadata for telemetry
            self._track_event(
                "orchestrator_request",
                {
                    "iga": user.iga,
                    "session_id": session_id or "-",
                    "hr_data_backend": getattr(hr_data, 'backend', 'unknown'),
                },
            )
        except Exception:
            pass
        normalized_message = message.strip().lower().strip("!.,?")
        confirmation_signals = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "please do", "go ahead", "proceed"}
        policy_ticket_signals = (
            "raise a servicenow ticket",
            "raise a service now ticket",
            "would you like me to raise a servicenow ticket",
            "would you like me to raise a service now ticket",
            "would you like me to raise a service now ticket for further assistance",
            "could not find that detail in policies available to the employee",
        )

        fast_plan = None
        if history and (
            normalized_message in confirmation_signals
            or any(normalized_message.startswith(f"{signal} ") or normalized_message.startswith(f"{signal},") for signal in confirmation_signals)
        ):
            previous_assistant = next(
                (entry.get("content", "") for entry in reversed(history) if entry.get("role") == "assistant"),
                "",
            )
            if previous_assistant and any(signal in previous_assistant.lower() for signal in policy_ticket_signals):
                fast_plan = OrchestratorPlan(
                    reasoning="Fast route: confirm policy fallback ticket",
                    tasks=[AgentTask(agent=AgentType.SERVICENOW, question=message, confidence=0.95)],
                )
        # if fast_plan is None:
        #     fast_plan = try_fast_route(message)
        if (
            fast_plan
            and len(fast_plan.tasks) == 1
            and fast_plan.tasks[0].agent == AgentType.LEAVE
        ):
            balance_reply = try_leave_balance_reply(user, message, resolved_language)
            if balance_reply:
                yield StreamEvent(
                    type=StreamEventType.PLAN,
                    data={
                        "reasoning": "Fast route: leave balance lookup.",
                        "tasks": [
                            {
                                "agent": AgentType.LEAVE.value,
                                "question": message,
                                "confidence": 1.0,
                            }
                        ],
                        "consolidated": False,
                    },
                )
                if emit_status_events:
                    yield StreamEvent(
                        type=StreamEventType.STATUS,
                        data={
                            "agent": AgentType.LEAVE.value,
                            "message": AGENT_STATUS_MESSAGES[AgentType.LEAVE],
                        },
                    )
                async for event in self._emit_direct_response(balance_reply):
                    yield event
                yield StreamEvent(type=StreamEventType.DONE, data={"session_complete": True})
                return

        if fast_plan and len(fast_plan.tasks) == 1 and agent_skips_memory(fast_plan.tasks[0].agent):
            memory = MemoryContext()
            if fast_plan.tasks[0].agent == AgentType.POLICY:
                if emit_status_events:
                    yield StreamEvent(
                        type=StreamEventType.STATUS,
                        data={
                            "agent": AgentType.POLICY.value,
                            "message": POLICY_STATUS_UNDERSTAND,
                        },
                    )
                plan = OrchestratorPlan(
                    reasoning=fast_plan.reasoning,
                    tasks=[
                        await self._prepare_policy_task(
                            user, message, history, fast_plan.tasks[0]
                        )
                    ],
                )
            else:
                plan = fast_plan
        else:
            memory = MemoryContext()
            if fast_plan is None:
                if emit_status_events:
                    yield StreamEvent(
                        type=StreamEventType.STATUS,
                        data={
                            "agent": CONSOLIDATED_AGENT,
                            "message": POLICY_STATUS_UNDERSTAND,
                        },
                    )
                with orchestrator_step("llm_planner"):
                    plan = await self.plan(user, message, history, memory, resolved_language)
            else:
                plan = fast_plan

            if len(plan.tasks) == 1 and plan.tasks[0].agent == AgentType.POLICY:
                if fast_plan is None and emit_status_events:
                    yield StreamEvent(
                        type=StreamEventType.STATUS,
                        data={
                            "agent": AgentType.POLICY.value,
                            "message": POLICY_STATUS_UNDERSTAND,
                        },
                    )
                plan = OrchestratorPlan(
                    reasoning=plan.reasoning,
                    tasks=[
                        await self._prepare_policy_task(
                            user, message, history, plan.tasks[0]
                        )
                    ],
                )
            elif self._plan_needs_memory(plan):
                with orchestrator_step("memory_load"):
                    memory = await memory_service.build_context(user, message, history)
            else:
                memory = MemoryContext(short_term=(history or [])[-settings.memory_short_term_limit :])
        yield StreamEvent(
            type=StreamEventType.PLAN,
            data={
                "reasoning": plan.reasoning,
                "tasks": [t.model_dump() for t in plan.tasks],
                "consolidated": len(plan.tasks) > 1,
            },
        )

        if len(plan.tasks) == 1:
            async for event in self._run_agent_stream(
                plan.tasks[0], user, history, memory, resolved_language, emit_status_events, session_id
            ):
                yield event
        else:
            async for event in self._run_consolidated(
                plan.tasks,
                user,
                message,
                history,
                memory,
                resolved_language,
                emit_status_events,
                session_id,
            ):
                yield event

        yield StreamEvent(type=StreamEventType.DONE, data={"session_complete": True})
        try:
            latency_ms = int((time.monotonic() - start) * 1000)
            self._track_event(
                "orchestrator_done",
                {"iga": user.iga, "session_id": session_id or "-", "latency_ms": latency_ms},
            )
        except Exception:
            pass

    async def _emit_direct_response(self, content: str) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            type=StreamEventType.AGENT_START,
            data={"agent": CONSOLIDATED_AGENT, "question": ""},
        )
        yield StreamEvent(
            type=StreamEventType.TOKEN,
            data={"agent": CONSOLIDATED_AGENT, "token": content},
        )
        yield StreamEvent(
            type=StreamEventType.AGENT_DONE,
            data={"agent": CONSOLIDATED_AGENT, "content": content},
        )

    async def _run_agent_stream(
        self,
        task: AgentTask,
        user: UserContext,
        history: list[dict[str, str]] | None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        emit_status_events: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if task.agent == AgentType.POLICY:
            async for event in self._run_policy_stream(
                task,
                user,
                history,
                memory,
                reply_language,
                emit_status_events,
                session_id=session_id,
            ):
                yield event
            return

        agent = AGENT_REGISTRY[task.agent]
        # Build permission metadata for common agents
        perms = {}
        try:
            if task.agent == AgentType.LEAVE or task.agent == AgentType.HOLIDAY:
                perms["key"] = task.agent.value
                perms["hr_data_backend"] = getattr(hr_data, "backend", "unknown")
                perms["use_sap_hr_data"] = bool(getattr(hr_data, "backend", "") == "sap")
                perms["servicenow_configured"] = bool(
                    os.getenv("SERVICENOW_CLIENT_ID") or os.getenv("SERVICENOW_USERNAME")
                )
            if task.agent == AgentType.OT:
                ot_agent = AGENT_REGISTRY.get(AgentType.OT)
                perms["key"] = task.agent.value
                perms["ot_departments"] = list(getattr(ot_agent, "OT_DATA_DEPARTMENTS", []))
        except Exception:
            perms = {}

        yield StreamEvent(
            type=StreamEventType.AGENT_START,
            data={"agent": task.agent.value, "question": task.question, "agent_id": getattr(agent, "agent_id", None), "permissions": perms},
        )
        try:
            self._track_event(
                "agent_start",
                {
                    "agent": task.agent.value,
                    "session_id": session_id or "-",
                    "agent_id": getattr(agent, "agent_id", "-"),
                    "key": task.agent.value,
                    "permission": self._permission_for_agent(task.agent),
                },
            )
        except Exception:
            pass
        if emit_status_events:
            yield StreamEvent(
                type=StreamEventType.STATUS,
                data={
                    "agent": task.agent.value,
                    "message": AGENT_STATUS_MESSAGES.get(task.agent, "Getting your answer..."),
                },
            )

        full_response: list[str] = []
        stream_kwargs = {}
        # Forward session_id to all agents if present so telemetry can correlate
        if session_id:
            stream_kwargs["session_id"] = session_id
        async for token in agent.stream(user, task.question, history, memory, reply_language, **stream_kwargs):
            full_response.append(token)
            yield StreamEvent(
                type=StreamEventType.TOKEN,
                data={"agent": task.agent.value, "token": token},
            )

        yield StreamEvent(
            type=StreamEventType.AGENT_DONE,
            data={
                "agent": task.agent.value,
                "content": "".join(full_response),
            },
        )
        try:
            self._track_event(
                "agent_done",
                {
                    "agent": task.agent.value,
                    "session_id": session_id or "-",
                    "agent_id": getattr(agent, "agent_id", "-"),
                    "key": task.agent.value,
                    "permission": self._permission_for_agent(task.agent),
                },
            )
        except Exception:
            pass

    async def _run_policy_stream(
        self,
        task: AgentTask,
        user: UserContext,
        history: list[dict[str, str]] | None,
        memory: MemoryContext | None,
        reply_language: str,
        emit_status_events: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        from app.services.policy.rag_service import policy_rag_service
        agent_key = AgentType.POLICY.value
        policy_agent = AGENT_REGISTRY[AgentType.POLICY]
        yield StreamEvent(
            type=StreamEventType.AGENT_START,
            data={"agent": agent_key, "question": task.question, "agent_id": getattr(policy_agent, "agent_id", None)},
        )
        try:
            self._track_event(
                "agent_start",
                {
                    "agent": agent_key,
                    "session_id": session_id or "-",
                    "agent_id": getattr(policy_agent, "agent_id", "-"),
                    "key": "policy",
                    "permission": "search_and_answer_hr_policies",
                },
            )
        except Exception:
            pass

        queue: asyncio.Queue[str | tuple[str, str] | None] = asyncio.Queue()

        async def on_status(message: str) -> None:
            await queue.put(message)

        async def run_rag() -> None:
            try:
                async for token in policy_rag_service.stream(
                    user,
                    task.question,
                    reply_language,
                    search_query=task.search_question,
                    on_status=on_status if emit_status_events else None,
                    agent_id=getattr(policy_agent, "agent_id", None),
                    session_id=session_id,
                ):
                    await queue.put(("token", token))
            finally:
                await queue.put(None)

        rag_task = asyncio.create_task(run_rag())
        full_response: list[str] = []

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, str):
                yield StreamEvent(
                    type=StreamEventType.STATUS,
                    data={"agent": agent_key, "message": item},
                )
            else:
                _, token = item
                full_response.append(token)
                yield StreamEvent(
                    type=StreamEventType.TOKEN,
                    data={"agent": agent_key, "token": token},
                )

        await rag_task

        yield StreamEvent(
            type=StreamEventType.AGENT_DONE,
            data={"agent": agent_key, "content": "".join(full_response), "agent_id": getattr(policy_agent, "agent_id", None)},
        )
        try:
            self._track_event(
                "agent_done",
                {
                    "agent": agent_key,
                    "session_id": session_id or "-",
                    "agent_id": getattr(policy_agent, "agent_id", "-"),
                    "key": "policy",
                    "permission": "search_and_answer_hr_policies",
                },
            )
        except Exception:
            pass

    async def _collect_agent_response(
        self,
        task: AgentTask,
        user: UserContext,
        history: list[dict[str, str]] | None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> tuple[str, str]:
        agent = AGENT_REGISTRY[task.agent]
        parts: list[str] = []
        stream_kwargs = {}
        # Forward session_id to agent stream for telemetry correlation
        if session_id:
            stream_kwargs["session_id"] = session_id
        async for token in agent.stream(user, task.question, history, memory, reply_language, **stream_kwargs):
            parts.append(token)
        return task.agent.value, "".join(parts)

    async def _run_consolidated(
        self,
        tasks: list[AgentTask],
        user: UserContext,
        message: str,
        history: list[dict[str, str]] | None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        emit_status_events: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Run specialists in parallel, then stream one synthesized answer."""
        yield StreamEvent(
            type=StreamEventType.AGENT_START,
            data={"agent": CONSOLIDATED_AGENT, "question": message},
        )
        if emit_status_events:
            yield StreamEvent(
                type=StreamEventType.STATUS,
                data={"agent": CONSOLIDATED_AGENT, "message": "Analyzing your question..."},
            )

        if emit_status_events:
            for task in tasks:
                yield StreamEvent(
                    type=StreamEventType.STATUS,
                    data={
                        "agent": CONSOLIDATED_AGENT,
                        "message": AGENT_STATUS_MESSAGES.get(task.agent, "Consulting specialists..."),
                    },
                )

        results = await asyncio.gather(
            *[
                self._collect_agent_response(task, user, history, memory, reply_language, session_id)
                for task in tasks
            ],
            return_exceptions=True,
        )

        if emit_status_events:
            yield StreamEvent(
                type=StreamEventType.STATUS,
                data={"agent": CONSOLIDATED_AGENT, "message": "Preparing your answer..."},
            )

        specialist_answers: list[tuple[str, str]] = []
        for index, result in enumerate(results):
            if isinstance(result, BaseException):
                specialist_answers.append((tasks[index].agent.value, f"Error: {result}"))
            else:
                specialist_answers.append(result)

        full_response: list[str] = []
        async for token in self._stream_synthesis(
            user, message, specialist_answers, memory, reply_language
        ):
            full_response.append(token)
            yield StreamEvent(
                type=StreamEventType.TOKEN,
                data={"agent": CONSOLIDATED_AGENT, "token": token},
            )

        yield StreamEvent(
            type=StreamEventType.AGENT_DONE,
            data={
                "agent": CONSOLIDATED_AGENT,
                "content": "".join(full_response),
            },
        )

    async def _stream_synthesis(
        self,
        user: UserContext,
        message: str,
        specialist_answers: list[tuple[str, str]],
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> AsyncIterator[str]:
        answer_blocks = "\n\n".join(
            f"### {agent_key}\n{content}" for agent_key, content in specialist_answers
        )
        memory_text = format_memory_context(memory)
        synthesis_message = (
            f"Employee: {user.name} (IGA {user.iga}, Band {user.band}, {user.location})\n\n"
            f"Original question: {message}\n\n"
        )
        if memory_text:
            synthesis_message += f"{memory_text}\n\n"
        synthesis_message += f"{reply_language_instruction(reply_language)}\n\n"
        synthesis_message += f"Specialist answers:\n{answer_blocks}"
        async for token in sk_client.stream(self._synthesis_prompt, synthesis_message):
            yield token


orchestrator_agent = OrchestratorAgent()
