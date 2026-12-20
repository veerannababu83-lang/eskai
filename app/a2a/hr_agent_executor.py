import logging
import json

from a2a.helpers import new_message, new_task_from_user_message, new_text_message, new_text_part, new_data_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import TaskState

from app.agents.orchestrator import orchestrator_agent
from app.a2a.audit import audit_event
from app.a2a.hr_identity import IdentityResolutionError, resolve_employee_identity
from app.a2a.session_helpers import (
    assert_a2a_context_owner,
    history_from_session,
    load_chat_session,
    map_a2a_context_to_session,
    persist_turn,
    resolve_session_id_from_a2a_context,
    resolve_user,
)
from app.models.schemas import StreamEventType
from app.services.hr_data import HRDataUnavailableError
from app.services.language_context import resolve_reply_language
from app.services.memory_service import memory_service

logger = logging.getLogger(__name__)


def _extract_iga(context: RequestContext) -> str:
    identity_error = context.call_context.state.get("identity_error")
    if identity_error:
        raise IdentityResolutionError(str(identity_error))

    iga = context.call_context.state.get("iga")
    if iga:
        return str(iga)

    metadata = context.metadata or {}
    header_map = context.call_context.state.get("headers") or {}
    if isinstance(header_map, dict):
        normalized = {str(k).lower(): str(v) for k, v in header_map.items()}
        try:
            identity = resolve_employee_identity(normalized)
            return str(identity["iga"])
        except IdentityResolutionError:
            pass

    for key in ("iga", "employee_iga", "x-iga"):
        value = metadata.get(key)
        if value:
            audit_event("legacy_iga_metadata_used")
            return str(value)

    raise IdentityResolutionError(
        "Missing employee identity. Obtain POST /a2a/auth/token and send "
        "Authorization: Bearer <access_token>."
    )


class HrAgentExecutor(AgentExecutor):
    """A2A adapter that delegates HR requests to OrchestratorAgent.execute_stream()."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        updater: TaskUpdater | None = None

        try:
            iga = _extract_iga(context)
            user = resolve_user(iga)
            question = context.get_user_input().strip()
            if not question:
                raise ValueError("Empty message text.")

            # If client omits contextId on first turn, pin one before enqueue so
            # A2A events and our session mapping share the same stable identifier.
            if not (context.context_id or task.context_id):
                task.context_id = task.id

            requested_context_id = context.context_id or task.context_id
            # Reject only when this contextId is already owned by another user.
            # A2A contextId is not the same as chat session_id, so unknown ids
            # for the current user must still be allowed and mapped.
            assert_a2a_context_owner(user.iga, requested_context_id)

            session = await load_chat_session(user, requested_context_id)
            if session is None and requested_context_id:
                mapped_session_id = resolve_session_id_from_a2a_context(
                    user.iga,
                    requested_context_id,
                )
                if mapped_session_id:
                    session = await load_chat_session(user, mapped_session_id)
            if session is None:
                # First A2A turn can arrive with a generated/non-persisted context id.
                # Fall back to canonical per-user session so subsequent turns can reuse it.
                session = await load_chat_session(user, None)

            if session is None:
                raise RuntimeError("Unable to initialize chat session for this A2A request.")

            session_id = session.session_id
            history = history_from_session(session)

            await event_queue.enqueue_event(task)

            # IMPORTANT: when client omits contextId on first turn, the framework may
            # generate task.context_id during enqueue. Map after enqueue to capture it.
            if requested_context_id:
                map_a2a_context_to_session(user.iga, requested_context_id, session_id)
            if task.context_id:
                map_a2a_context_to_session(user.iga, task.context_id, session_id)

            updater = TaskUpdater(
                event_queue=event_queue,
                task_id=task.id,
                context_id=task.context_id,
            )

            audit_event(
                "message_executed",
                auth_mode=context.call_context.state.get("auth_mode"),
                context_id=task.context_id,
                task_id=task.id,
            )

            # await updater.update_status(
            #     state=TaskState.TASK_STATE_WORKING,
            #     message=new_text_message("Processing HR request..."),
            # )

            reply_language = resolve_reply_language(question, "en-IN")
            token_buffer: list[str] = []
            final_content = ""
            last_status = ""

            async for event in orchestrator_agent.execute_stream(
                user,
                question,
                history,
                memory=None,
                reply_language=reply_language,
                emit_status_events=False,
                session_id=session_id,
            ):
                if event.type == StreamEventType.STATUS:
                    status_message = str(event.data.get("message", "")).strip()
                    if status_message and status_message != last_status:
                        last_status = status_message
                        await updater.update_status(
                            state=TaskState.TASK_STATE_WORKING,
                            message=new_text_message(status_message),
                        )
                elif event.type == StreamEventType.TOKEN:
                    token = str(event.data.get("token", ""))
                    if token:
                        token_buffer.append(token)
                elif event.type == StreamEventType.AGENT_DONE:
                    content = str(event.data.get("content") or "").strip()
                    if content:
                        final_content = content
                elif event.type == StreamEventType.ERROR:
                    error_message = str(event.data.get("error", "Unknown orchestrator error"))
                    raise RuntimeError(error_message)

            answer = final_content or "".join(token_buffer).strip()
            if not answer:
                answer = "I could not produce a response for that request."

            # Try to parse answer as JSON. If it's the SLT form payload,
            # attach a separate data Part containing the structured JSON under
            # the key `json_data` so clients can display text and JSON separately.
            parsed_answer = None
            try:
                candidate = json.loads(answer)
                if isinstance(candidate, dict) and (
                    "show_ui_form" in candidate
                    or candidate.get("type")
                    in {"slt_add_nominee_form", "slt_update_nominee_form"}
                ):
                    parsed_answer = candidate
            except Exception:
                parsed_answer = None

            display_text = answer
            if isinstance(parsed_answer, dict):
                candidate_text = parsed_answer.get("message")
                if isinstance(candidate_text, str) and candidate_text.strip():
                    display_text = candidate_text.strip()

            parts = [new_text_part(text=display_text, media_type="text/plain")]
            if isinstance(parsed_answer, dict):
                parts.append(new_data_part({"json_data": parsed_answer}, media_type="application/json"))

            await updater.add_artifact(
                parts=parts,
                append=False,
                last_chunk=True,
            )

            if session_id:
                await persist_turn(
                    session_id,
                    user_message=question,
                    assistant_message=display_text,
                )
                await memory_service.persist_turn(
                    user,
                    session_id,
                    question,
                    display_text,
                )

            completion_parts = [new_text_part(text=display_text, media_type="text/plain")]
            if isinstance(parsed_answer, dict):
                completion_parts.append(new_data_part({"json_data": parsed_answer}, media_type="application/json"))

            await updater.update_status(
                state=TaskState.TASK_STATE_COMPLETED,
                message=new_message(parts=completion_parts),
            )
        except Exception as exc:
            logger.exception("A2A HR executor failed: %s", exc)
            if isinstance(exc, HRDataUnavailableError) and exc.service == "servicenow":
                error_text = "Service now api is not available"
            else:
                error_text = f"HR assistant error: {exc}"
            if updater is None:
                await event_queue.enqueue_event(task)
                updater = TaskUpdater(
                    event_queue=event_queue,
                    task_id=task.id,
                    context_id=task.context_id,
                )
            await updater.add_artifact(
                parts=[new_text_part(text=error_text, media_type="text/plain")],
                append=False,
                last_chunk=True,
            )
            await updater.update_status(
                state=TaskState.TASK_STATE_FAILED,
                message=new_text_message(error_text),
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Task cancellation is not supported for the HR orchestrator.")