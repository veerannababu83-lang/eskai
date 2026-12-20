import json
import re
from collections.abc import AsyncIterator

from app.agents.base import BaseAgent, format_user_context
from app.models.schemas import AgentType, MemoryContext, UserContext
from app.services.hr_data import hr_data
from app.services.language_context import reply_language_instruction
from app.services.holiday_actions import try_holiday_list
from app.services.leave_actions import (
    _combined_text,
    try_leave_apply_fallback,
    try_leave_balance_reply,
    try_submit_leave,
    leave_status_reply,
)
from app.services.conversation_context import last_assistant_message, looks_like_completed_task
from app.services.policy.rag_service import policy_rag_service
from app.services.hr_data import HRDataUnavailableError
from app.services.servicenow_service import get_servicenow_service, update_hr_case
from app.services.slt_actions import try_nominee_action
from app.services.memory_context import format_memory_context, merge_history
from app.services.sk_client import sk_client
from app.services.session_service import get_session_manager
from app.utils.date_context import build_date_context, resolve_date_range_from_text
from app.services.sap_service import get_sap_service


class AssistantAgent(BaseAgent):
    agent_type = AgentType.ASSISTANT
    prompt_file = "assistant"
    plugin_key = None

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return {}

    def build_user_message(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> str:
        parts = [format_user_context(user)]

        memory_text = format_memory_context(memory)
        if memory_text:
            parts.append(memory_text)

        recent_history = merge_history(history, memory)
        if recent_history:
            recent = recent_history[-6:]
            history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
            parts.append(f"Recent conversation:\n{history_text}")

        last_reply = last_assistant_message(history)
        if last_reply:
            parts.append(f"Previous assistant reply (context): {last_reply[:400]}")
            if looks_like_completed_task(last_reply):
                parts.append("The previous message was a completed HR action.")

        parts.append(reply_language_instruction(reply_language))
        parts.append(f"Question: {question}")
        return "\n\n".join(parts)


class LeaveAgent(BaseAgent):
    agent_type = AgentType.LEAVE
    prompt_file = "leave"
    plugin_key = "leave"

    def _leave_context(self, user: UserContext, text: str) -> dict:
        return {
            "date_context": build_date_context(text),
            "balance": hr_data.get_leave_balance(user.email, user.user_id, agent_id=self.agent_id),
            "requests": hr_data.get_leave_requests(user.user_id),
        }

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return self._leave_context(user, question)

    def build_user_message(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> str:
        combined = _combined_text(question, history)
        parts = [
            format_user_context(user),
            f"Relevant data:\n{json.dumps(self._leave_context(user, combined), indent=2)}",
        ]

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

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        
        # Telemetry: mark agent start for early-return flows
        try:
            self._track_event("agent_start", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-"})
        except Exception:
            pass

        confirmation = await try_submit_leave(user, question, history, reply_language)
        if confirmation:
            try:
                # report done with small latency/token estimates
                token_est = self._estimate_tokens(confirmation)
                self._track_event("agent_done", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-", "latency_ms": 0, "token_count_est": token_est})
            except Exception:
                pass
            yield confirmation
            return

        status_reply = await leave_status_reply(user, question, history, reply_language, agent_id=self.agent_id, session_id=session_id)
        if status_reply:
            try:
                token_est = self._estimate_tokens(status_reply)
                self._track_event("agent_done", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-", "latency_ms": 0, "token_count_est": token_est})
            except Exception:
                pass
            yield status_reply
            return

        balance_reply = try_leave_balance_reply(
            user,
            question,
            reply_language,
            agent_id=self.agent_id,
            session_id=session_id,
        )
        if balance_reply:
            try:
                token_est = self._estimate_tokens(balance_reply)
                self._track_event("agent_done", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-", "latency_ms": 0, "token_count_est": token_est})
            except Exception:
                pass
            yield balance_reply
            return

        apply_fallback = try_leave_apply_fallback(user, question, history, reply_language)
        if apply_fallback:
            try:
                token_est = self._estimate_tokens(apply_fallback)
                self._track_event("agent_done", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-", "latency_ms": 0, "token_count_est": token_est})
            except Exception:
                pass
            yield apply_fallback
            return

        async for token in super().stream(user, question, history, memory, reply_language):
            yield token


class HolidayAgent(BaseAgent):
    agent_type = AgentType.HOLIDAY
    prompt_file = "holiday"
    plugin_key = "holiday"
    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return {"holidays": hr_data.get_holidays(user.location, agent_id=self.agent_id)}

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        # Telemetry: start for simple/early holiday lookup
        try:
            self._track_event("agent_start", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": session_id or "-"})
        except Exception:
            pass

        listing = try_holiday_list(
            user,
            question,
            agent_id=self.agent_id,
            session_id=session_id,
        )
        if listing:
            try:
                token_est = self._estimate_tokens(listing)
                self._track_event("agent_done", {"agent": getattr(self.agent_type, 'value', str(self.agent_type)), "session_id": "-", "latency_ms": 0, "token_count_est": token_est})
            except Exception:
                pass
            yield listing
            return

        async for token in super().stream(user, question, history, memory, reply_language):
            yield token


class SLTAgent(BaseAgent):
    agent_type = AgentType.SLT
    prompt_file = "slt"
    plugin_key = "slt"

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return hr_data.get_slt_profile(user.user_id)

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
    ) -> AsyncIterator[str]:
        result = await try_nominee_action(user, question, history, reply_language)
        if result:
            yield result
            return

        async for token in super().stream(user, question, history, memory, reply_language):
            yield token


class ServiceNowAgent(BaseAgent):
    agent_type = AgentType.SERVICENOW
    prompt_file = "servicenow"
    plugin_key = "servicenow"
    MAX_DESCRIPTION_LENGTH = 500
    TEMPORARY_FAILURE_MESSAGE = "ServiceNow is temporarily unavailable. Please try again after some time."
    WORKFLOW_NAME = "servicenow_update"
    CREATE_WORKFLOW_NAME = "servicenow_create"
    CONFIRMATION_SIGNALS = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "please do", "go ahead", "proceed"}
    POLICY_TICKET_OFFER_SIGNALS = (
        "raise a servicenow ticket",
        "raise a service now ticket",
        "would you like me to raise a servicenow ticket",
        "would you like me to raise a service now ticket",
        "would you like me to raise a service now ticket for further assistance",
        "could not find that detail in policies available to the employee",
    )
    CREATE_SUBCATEGORY_OPTIONS = (
        "SF - 6eAdieu",
        "SF – Reports",
        "SF - Payroll",
        "SF - Access Rights",
        "SF - Time and Attendance",
        "SF - Compensation/Benefits",
        "SF INDIGROW",
        "SF - Employee Life Cycle",
        "SF R & R",
        "SF - Recruitment",
        "SF - Preboarding / Onboarding",
        "SF - Probation Confirmation",
        "SF - Engineering Training Conversion",
    )
    CREATE_SUBCATEGORY_KEYWORDS = (
        (
            "SF - 6eAdieu",
            ("6eadieu", "adieu", "exit", "separation", "offboarding", "fnf", "full and final"),
        ),
        (
            "SF – Reports",
            ("report", "reports", "dashboard", "analytics", "extract", "download report"),
        ),
        (
            "SF - Payroll",
            ("payroll", "salary", "payslip", "pay slip", "wage", "deduction", "tax", "net pay"),
        ),
        (
            "SF - Access Rights",
            ("access", "permission", "permissions", "right", "rights", "authorization", "authorisation", "role", "privilege", "login"),
        ),
        (
            "SF - Time and Attendance",
            ("time and attendance", "attendance", "timesheet", "time sheet", "clock", "punch", "shift", "roster", "working hours"),
        ),
        (
            "SF - Compensation/Benefits",
            ("compensation", "benefit", "benefits", "insurance", "allowance", "bonus", "increment", "reimbursement"),
        ),
        ("SF INDIGROW", ("indigrow",)),
        (
            "SF - Employee Life Cycle",
            ("employee life cycle", "life cycle", "promotion", "transfer", "termination", "resignation", "movement"),
        ),
        (
            "SF R & R",
            ("r & r", "recognition", "reward", "rewards", "appreciation"),
        ),
        (
            "SF - Recruitment",
            ("recruitment", "recruit", "candidate", "hiring", "job requisition", "interview", "offer letter"),
        ),
        (
            "SF - Preboarding / Onboarding",
            ("preboarding", "onboarding", "new hire", "joining", "induction"),
        ),
        (
            "SF - Probation Confirmation",
            ("probation", "confirm probation", "probation confirmation"),
        ),
        (
            "SF - Engineering Training Conversion",
            ("engineering training conversion", "training conversion", "conversion"),
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.session_manager = get_session_manager()

    TICKET_DRAFT_SYSTEM = """You draft ServiceNow HR ticket summaries from a prior employee policy question.
Return JSON only in this exact shape: {"short_description":"...","detailed_description":"..."}.
Rules:
1. short_description must be 120 characters or fewer.
2. detailed_description must be 500 characters or fewer.
3. Use plain HR language and include the policy topic and the employee's issue.
4. Do not add greetings, markdown, bullet points, references, or invented facts.
5. The detailed description should explain that the policy answer was not sufficient and the employee confirmed they want a ticket raised.
"""

    @staticmethod
    def _parse_ticket_draft(raw: str) -> dict[str, str] | None:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            data = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

        short_description = str(data.get("short_description", "")).strip()
        detailed_description = str(data.get("detailed_description", "")).strip()
        if not short_description or not detailed_description:
            return None

        return {
            "short_description": short_description[:120],
            "detailed_description": detailed_description[:ServiceNowAgent.MAX_DESCRIPTION_LENGTH],
        }

    @staticmethod
    def _fallback_ticket_draft(policy_question: str, assistant_reply: str, user_name: str) -> dict[str, str]:
        short_description = policy_question.strip()
        if len(short_description) > 120:
            short_description = short_description[:117].rstrip() + "..."

        detailed_description = (
            f"Employee {user_name} asked about a policy issue: {policy_question.strip()}. "
            f"The policy response was: {assistant_reply.strip()}. "
            "The employee confirmed they want this logged as a ServiceNow HR ticket for follow-up."
        )
        return {
            "short_description": short_description,
            "detailed_description": detailed_description[:ServiceNowAgent.MAX_DESCRIPTION_LENGTH],
        }

    def _is_confirmation(self, text: str) -> bool:
        normalized = text.strip().lower().strip("!.,?")
        return any(
            normalized == signal or normalized.startswith(f"{signal} ") or normalized.startswith(f"{signal},")
            for signal in self.CONFIRMATION_SIGNALS
        )

    def _looks_like_policy_ticket_offer(self, message: str | None) -> bool:
        if not message:
            return False
        lower = message.lower()
        return any(signal in lower for signal in self.POLICY_TICKET_OFFER_SIGNALS)

    def _extract_previous_user_message(self, history: list[dict[str, str]] | None) -> str | None:
        if not history:
            return None
        user_seen = False
        for entry in reversed(history):
            if entry.get("role") != "user":
                continue
            if not user_seen:
                user_seen = True
                continue
            return entry.get("content")
        return None

    def _extract_policy_ticket_context(self, question: str, history: list[dict[str, str]] | None) -> dict[str, str] | None:
        if not history or not self._is_confirmation(question):
            return None

        assistant_reply = last_assistant_message(history)
        if not self._looks_like_policy_ticket_offer(assistant_reply):
            return None

        policy_question = self._extract_previous_user_message(history)
        if not policy_question:
            return None

        return {
            "policy_question": policy_question,
            "assistant_reply": assistant_reply or "",
        }

    async def _draft_policy_ticket_description(
        self,
        user: UserContext,
        policy_question: str,
        assistant_reply: str,
        reply_language: str,
    ) -> dict[str, str]:
        prompt = (
            f"Employee: {format_user_context(user)}\n\n"
            f"Policy question: {policy_question}\n\n"
            f"Fallback reply: {assistant_reply}\n\n"
            f"Reply language: {reply_language}\n\n"
            "Write a short_description and detailed_description for a ServiceNow HR ticket. "
            "The ticket should capture the policy question and the fact that the employee wants a follow-up. "
            "Return only valid JSON."
        )
        raw = await sk_client.complete(
            self.TICKET_DRAFT_SYSTEM,
            prompt,
            temperature=1,
            max_completion_tokens=220,
            mock_fn="servicenow",
        )
        draft = self._parse_ticket_draft(raw)
        if draft:
            return draft
        return self._fallback_ticket_draft(policy_question, assistant_reply, user.name)

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        ticket_number = self._extract_ticket_number(question)
        if not ticket_number:
            return {"hint": "No ticket number found in the question; ask the user for the ticket ID."}

        result = get_servicenow_service().get_hr_case_details(ticket_number)
        return {"ticket": result}

    @staticmethod
    def _is_create_ticket_intent(question: str) -> bool:
        lower = question.lower()
        if ServiceNowAgent._is_ticket_detail_intent(question):
            return False
        if ServiceNowAgent._is_update_ticket_intent(question):
            return False
        create_patterns = (
            r"\braise\s+(?:an?\s+)?ticket\b",
            r"\bcreate\s+(?:an?\s+)?ticket\b",
            r"\bopen\s+(?:an?\s+)?ticket\b",
            r"\braise\s+(?:an?\s+)?hr\s+ticket\b",
            r"\bcreate\s+(?:an?\s+)?hr\s+ticket\b",
            r"\bopen\s+(?:an?\s+)?hr\s+ticket\b",
            r"\bticket\s+request\b",
            r"\bticket\s+creation\b",
            r"\bhr\s+ticket\b",
            r"\bservice\s*now\s+ticket\b",
            r"\bservicenow\s+ticket\b",
        )
        if any(re.search(pattern, lower) for pattern in create_patterns):
            return True
        return (
            "create ticket" in lower
            or "raise ticket" in lower
            or "open ticket" in lower
            or "service now ticket" in lower
            or "servicenow ticket" in lower
        )

    @staticmethod
    def _extract_ticket_number(text: str) -> str | None:
        match = re.search(r"\b([A-Za-z]{2,5}\d{4,})\b", text)
        ticket_number = match.group(1).upper() if match else None
        return ticket_number

    @staticmethod
    def _is_ticket_detail_intent(question: str) -> bool:
        lower = question.lower()
        return "ticket" in lower and any(
            phrase in lower for phrase in ("status", "detail", "details", "check", "track", "progress", "information", "info", "list", "show", "view", "closed tickets", "ticket number", "ticket id")
        )

    @staticmethod
    def _is_update_ticket_intent(question: str) -> bool:
        lower = question.lower()
        return any(
            phrase in lower
            for phrase in (
                "update hr case",
                "update ticket",
                "update case",
                "add comment",
                "add comments",
                "work note",
                "work notes",
                "add note",
                "add notes",
                "modify ticket",
                "change ticket",
                "edit ticket",
            )
        ) or ("ticket" in lower and any(phrase in lower for phrase in ("update", "modify", "change", "edit")))

    @staticmethod
    def _extract_update_text(question: str) -> str:
        text = question.strip()
        lowered = text.lower()
        patterns = [
            r"\b(?:update|add|modify|edit)\s+(?:the\s+)?(?:ticket\s+)?(?:details?|comments?|comment|work\s+notes?|notes?)\s*(?:with|to)?\s*[:\-]?\s*(.+)$",
            r"\b(?:comments?|comment|work\s+notes?|notes?)\s*[:\-]\s*(.+)$",
            r"\b(?:update|add|modify|edit)\s+(?:the\s+)?ticket\s*(?:with|to)?\s*[:\-]?\s*(.+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                value = match.group(1).strip(" :.-")
                return value

        markers = (
            "comments:",
            "comment:",
            "work notes:",
            "work note:",
            "notes:",
            "note:",
            "with comments:",
            "with comment:",
            "with work notes:",
            "with work note:",
        )
        for marker in markers:
            idx = lowered.find(marker)
            if idx >= 0:
                value = text[idx + len(marker) :].strip(" :.-")
                return value
        return ""

    @staticmethod
    def _extract_ticket_number_from_history(history: list[dict[str, str]] | None) -> str | None:
        if not history:
            return None
        for entry in reversed(history):
            ticket_number = ServiceNowAgent._extract_ticket_number(entry.get("content", ""))
            if ticket_number:
                return ticket_number
        return None

    @staticmethod
    def _normalize_text_for_match(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    @classmethod
    def _match_subcategory(cls, text: str) -> str | None:
        normalized_text = cls._normalize_text_for_match(text)
        if not normalized_text:
            return None

        for option in cls.CREATE_SUBCATEGORY_OPTIONS:
            if normalized_text == cls._normalize_text_for_match(option):
                return option

        for option, keywords in cls.CREATE_SUBCATEGORY_KEYWORDS:
            normalized_option = cls._normalize_text_for_match(option)
            if normalized_option in normalized_text or normalized_text in normalized_option:
                return option
            for keyword in keywords:
                normalized_keyword = cls._normalize_text_for_match(keyword)
                if normalized_keyword and normalized_keyword in normalized_text:
                    return option

        return None

    @classmethod
    def _extract_subcategory_choice(cls, text: str) -> str | None:
        normalized_text = cls._normalize_text_for_match(text)
        if not normalized_text:
            return None

        if normalized_text.isdigit():
            index = int(normalized_text) - 1
            if 0 <= index < len(cls.CREATE_SUBCATEGORY_OPTIONS):
                return cls.CREATE_SUBCATEGORY_OPTIONS[index]

        for option in cls.CREATE_SUBCATEGORY_OPTIONS:
            normalized_option = cls._normalize_text_for_match(option)
            if normalized_text == normalized_option or normalized_option in normalized_text:
                return option

        return cls._match_subcategory(text)

    @classmethod
    def _build_subcategory_prompt(cls, issue_description: str | None = None) -> str:
        options = "\n".join(f"{index}. {option}" for index, option in enumerate(cls.CREATE_SUBCATEGORY_OPTIONS, start=1))
        if issue_description:
            return (
                "I captured your issue description, but I could not map it to a subcategory yet. "
                "Please choose one of these subcategories before I create the ServiceNow ticket:\n"
                f"{options}\n\nIssue description: {issue_description}"
            )
        return (
            "I could not map your issue to a subcategory yet. Please choose one of these subcategories before I create the ServiceNow ticket:\n"
            f"{options}"
        )

    def _build_create_ticket_payload(
        self,
        user: UserContext,
        description: str,
        subcategory: str,
    ) -> dict[str, str]:
        return {
            "employee_email": user.email,
            "short_description": description[:120],
            "detailed_description": description,
            "subcategory": subcategory,
        }

    def _create_ticket(
        self,
        user: UserContext,
        description: str,
        subcategory: str,
    ) -> dict:
        sn_service = get_servicenow_service()
        payload = self._build_create_ticket_payload(user, description, subcategory)
        # If this flow is part of a session, callers should pass session_id; fallback to None
        # Attach agent_id for ServiceNow correlation
        return sn_service.create_hr_case(**payload, agent_id=getattr(self, "agent_id", None))

    def _set_update_state(self, session_id: str, state: dict[str, str]) -> None:
        self.session_manager.set_workflow_state(session_id, self.WORKFLOW_NAME, state)

    def _clear_update_state(self, session_id: str) -> None:
        self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)

    def _set_create_state(self, session_id: str, state: dict[str, str]) -> None:
        self.session_manager.set_workflow_state(session_id, self.CREATE_WORKFLOW_NAME, state)

    def _clear_create_state(self, session_id: str) -> None:
        self.session_manager.clear_workflow_state(session_id, self.CREATE_WORKFLOW_NAME)

    async def _handle_create_workflow(
        self,
        user: UserContext,
        session_id: str,
        question: str,
    ) -> str | None:
        workflow_state = self.session_manager.get_workflow_state(session_id, self.CREATE_WORKFLOW_NAME)
        if not workflow_state:
            return None

        step = workflow_state.get("step")
        if step not in {"await_description", "await_subcategory"}:
            return None

        if step == "await_subcategory":
            description = workflow_state.get("description", "").strip()
            if not description:
                self._clear_create_state(session_id)
                return "Please share a brief issue description so I can create your ServiceNow ticket."

            subcategory = self._extract_subcategory_choice(question)
            if not subcategory:
                return self._build_subcategory_prompt(description)

            result = self._create_ticket(user, description, subcategory)
            self._clear_create_state(session_id)
            if result.get("status") == "success":
                return f"Your ticket has been created successfully. Ticket number: {result.get('case_number', 'N/A')}"

            raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)

        description = question.strip()
        if not description:
            return "Please share a brief issue description so I can create your ServiceNow ticket."
        if len(description) > self.MAX_DESCRIPTION_LENGTH:
            return (
                f"Please keep the issue description to {self.MAX_DESCRIPTION_LENGTH} characters or fewer. "
                f"Current length: {len(description)} characters."
            )

        subcategory = self._extract_subcategory_choice(description)
        if not subcategory:
            self._set_create_state(
                session_id,
                {
                    "step": "await_subcategory",
                    "description": description,
                },
            )
            return self._build_subcategory_prompt(description)

        result = self._create_ticket(user, description, subcategory)
        self._clear_create_state(session_id)
        if result.get("status") == "success":
            return f"Your ticket has been created successfully. Ticket number: {result.get('case_number', 'N/A')}"

        raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)

    async def _handle_update_workflow(
        self,
        session_id: str,
        question: str,
        history: list[dict[str, str]] | None,
    ) -> str | None:
        workflow_state = self.session_manager.get_workflow_state(session_id, self.WORKFLOW_NAME)
        if not workflow_state:
            return None

        step = workflow_state.get("step")
        if step == "await_ticket":
            ticket_number = self._extract_ticket_number(question)
            if not ticket_number:
                return "Please share the ServiceNow ticket number you want to update."

            workflow_state["ticket_number"] = ticket_number
            workflow_state["step"] = "await_comment"
            self._set_update_state(session_id, workflow_state)
            return "Please share the comment or update text you want added to the ticket."

        if step == "await_comment":
            ticket_number = workflow_state.get("ticket_number") or self._extract_ticket_number(question)
            if not ticket_number:
                ticket_number = self._extract_ticket_number_from_history(history)
            if not ticket_number:
                self._clear_update_state(session_id)
                return "Please share the ticket number again so I can continue the update."

            update_text = self._extract_update_text(question) or question.strip()
            if not update_text:
                return "Please share the comment or update text you want added to the ticket."

            result = update_hr_case(ticket_number, {"comments": update_text}, agent_id=getattr(self, "agent_id", None), session_id=session_id)
            self._clear_update_state(session_id)
            if result.get("status") == "success":
                return f"Your ticket {ticket_number} was updated successfully."
            if self._is_invalid_ticket_number_error(result.get("message")):
                return "Please provide a valid ticket number."
            raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)

        self._clear_update_state(session_id)
        return None

    @staticmethod
    def _extract_issue_description(question: str) -> str:
        text = question.strip()
        lowered = text.lower()
        patterns = [
            r"\b(?:create|raise|open)\s+(?:an?\s+)?(?:hr\s+)?ticket\b(?:\s+(?:for|with|about|regarding))?\s*[:\-]?\s*(.+)$",
            r"\b(?:service\s*now|servicenow)\s+ticket\b(?:\s+(?:for|with|about|regarding))?\s*[:\-]?\s*(.+)$",
            r"\b(?:description|issue|problem|request|details)\s*[:\-]\s*(.+)$",
            r"\b(?:description|issue|problem|request|details)\s+(?:of|for|about)\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                value = match.group(1).strip(" :.-")
                return value

        fallback_markers = (
            "description:",
            "issue:",
            "problem:",
            "request:",
            "details:",
            "for:",
            "with description:",
            "with issue:",
            "with problem:",
            "for the description:",
            "for the issue:",
            "for the problem:",
        )
        for marker in fallback_markers:
            idx = lowered.find(marker)
            if idx >= 0:
                value = text[idx + len(marker) :].strip(" :.-")
                return value
        return ""

    @staticmethod
    def _is_servicenow_backend_failure(text: str) -> bool:
        lower = text.lower()
        signals = (
            "servicenow token request failed",
            "invalid url '/servicenow/tickets",
            "oauth_token.do",
            "401 client error",
            "unauthorized",
        )
        return any(signal in lower for signal in signals)

    @staticmethod
    def _is_invalid_ticket_number_error(message: str | None) -> bool:
        if not message:
            return False
        lower = message.lower()
        return (
            "404" in lower
            or "not found" in lower
            or "no data returned for ticket" in lower
            or "please provide a valid ticket number" in lower
        )

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        sn_service = get_servicenow_service()

        if session_id:
            workflow_reply = await self._handle_create_workflow(user, session_id, question)
            if workflow_reply:
                yield workflow_reply
                return

        if session_id:
            workflow_reply = await self._handle_update_workflow(session_id, question, history)
            if workflow_reply:
                yield workflow_reply
                return

        policy_ticket_context = self._extract_policy_ticket_context(question, history)
        if policy_ticket_context:
            draft = await self._draft_policy_ticket_description(
                user=user,
                policy_question=policy_ticket_context["policy_question"],
                assistant_reply=policy_ticket_context["assistant_reply"],
                reply_language=reply_language,
            )
            subcategory = self._match_subcategory(policy_ticket_context["policy_question"])
            if not subcategory:
                if session_id:
                    self._set_create_state(
                        session_id,
                        {
                            "step": "await_subcategory",
                            "description": draft["detailed_description"],
                        },
                    )
                yield self._build_subcategory_prompt(policy_ticket_context["policy_question"])
                return

            result = self._create_ticket(user, draft["detailed_description"], subcategory)
            if result.get("status") == "success":
                yield f"Your ticket has been created successfully. Ticket number: {result.get('case_number', 'N/A')}"
            else:
                raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)
            return

        if self._is_create_ticket_intent(question):
            description = self._extract_issue_description(question)
            if not description:
                if session_id:
                    self._set_create_state(session_id, {"step": "await_description"})
                yield "Please share a brief issue description so I can create your ServiceNow ticket."
                return
            if len(description) > self.MAX_DESCRIPTION_LENGTH:
                yield (
                    f"Please keep the issue description to {self.MAX_DESCRIPTION_LENGTH} characters or fewer. "
                    f"Current length: {len(description)} characters."
                )
                return
            subcategory = self._extract_subcategory_choice(description)
            if not subcategory:
                if session_id:
                    self._set_create_state(
                        session_id,
                        {
                            "step": "await_subcategory",
                            "description": description,
                        },
                    )
                yield self._build_subcategory_prompt(description)
                return
            result = self._create_ticket(user, description, subcategory)
            if result.get("status") == "success":
                yield f"Your ticket has been created successfully. Ticket number: {result.get('case_number', 'N/A')}"
            else:
                raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)
            return

        if self._is_update_ticket_intent(question):
            ticket_number = self._extract_ticket_number(question)
            update_text = self._extract_update_text(question)
            if session_id:
                if ticket_number and update_text:
                    result = update_hr_case(ticket_number, {"comments": update_text}, agent_id=getattr(self, "agent_id", None), session_id=session_id)
                    if result.get("status") == "success":
                        yield f"Your ticket {ticket_number} was updated successfully."
                    elif self._is_invalid_ticket_number_error(result.get("message")):
                        yield "Please provide a valid ticket number."
                    else:
                        raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)
                    return

                if ticket_number:
                    self._set_update_state(session_id, {"step": "await_comment", "ticket_number": ticket_number})
                    yield "Please share the comment or update text you want added to the ticket."
                    return

                self._set_update_state(session_id, {"step": "await_ticket"})
                yield "Please share the ServiceNow ticket number you want to update."
                return

            if not ticket_number:
                yield "Please share the ticket ID to update the case details."
                return

            if not update_text:
                yield "Please share the update details or comment text you want added to the case."
                return

            result = update_hr_case(ticket_number, {"comments": update_text}, agent_id=getattr(self, "agent_id", None), session_id=None)
            if result.get("status") == "success":
                yield f"Your ticket {ticket_number} was updated successfully."
            elif self._is_invalid_ticket_number_error(result.get("message")):
                yield "Please provide a valid ticket number."
            else:
                raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)
            return

        if self._is_ticket_detail_intent(question):
            ticket_number = self._extract_ticket_number(question)
            if not ticket_number:
                yield "Please share the ticket ID to fetch the details."
                return

            result = sn_service.get_hr_case_details(ticket_number)
            if result.get("status") == "success":
                yield (
                    f"Ticket {result.get('ticket_number', ticket_number)} details:\n"
                    f"- Status: {result.get('current_status', 'Unknown')}\n"
                    f"- Assigned Group: {result.get('assigned_group', '—')}\n"
                    f"- Assigned Agent: {result.get('assigned_agent', '—')}\n"
                    f"- Last Updated: {result.get('last_updated', '—')}"
                )
            elif self._is_invalid_ticket_number_error(result.get("message")):
                yield "Please provide a valid ticket number."
            else:
                raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)
            return

        tokens: list[str] = []
        async for token in super().stream(user, question, history, memory, reply_language):
            tokens.append(token)

        full_text = "".join(tokens).strip()
        if self._is_servicenow_backend_failure(full_text):
            raise HRDataUnavailableError("servicenow", self.TEMPORARY_FAILURE_MESSAGE)

        if full_text:
            yield full_text


class PolicyAgent(BaseAgent):
    agent_type = AgentType.POLICY
    prompt_file = "policy"
    plugin_key = "policy"

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        from app.services.policy.rbac import get_eligible_rules

        return {
            "eligible_policies": [
                {"policy_id": r.policy_id, "policy_title": r.policy_title}
                for r in get_eligible_rules(user)
            ]
        }

    async def stream(
        self,
        user: UserContext,
        question: str,
        history: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        search_question: str | None = None,
    ) -> AsyncIterator[str]:
        async for token in policy_rag_service.stream(
            user,
            question,
            reply_language,
            search_query=search_question,
            agent_id=getattr(self, "agent_id", None),
        ):
            yield token


class ClarificationAgent(BaseAgent):
    agent_type = AgentType.CLARIFICATION
    prompt_file = "clarification"
    plugin_key = None

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return {"original_question": question}

class OTAgent(BaseAgent):
    agent_type = AgentType.OT
    prompt_file = "ot"
    plugin_key = None

    OT_DATA_DEPARTMENTS = {
        "Engineering (50025676)",
        "Airport Operations & Customer Services (50025664)",
        "Operation Control Center (50025674)",
        "Cargo (50025669)",
    }

    def fetch_context_data(self, user: UserContext, question: str) -> dict:
        return {}

    def _is_ot_eligible(self, user: UserContext) -> bool:
        return user.department in self.OT_DATA_DEPARTMENTS

    @staticmethod
    def _combined_text(question: str, history: list[dict[str, str]] | None) -> str:
        parts: list[str] = []
        if history:
             parts.extend(message["content"] for message in reversed(history[-10:]) if message.get("content"))
       
        if question:
            parts.append(question)
        
        parts = reversed(parts)
        return "\n".join(parts)

    async def _build_ot_context(
        self,
        user: UserContext,
        question: str,
        start_date: str,
        end_date: str,
        session_id: str | None = None,
    ) -> dict:
        sap_service = get_sap_service()
        # pass agent/session correlation for telemetry
        result = await sap_service.get_ot_data(user.user_id, start_date, end_date, agent_id=self.agent_id, session_id=session_id)
        return {
            "requested_date_range": {"start_date": start_date, "end_date": end_date},
            **result,
        }

    async def stream(
        self,
        user: UserContext,
        quesion: str,
        hisotry: list[dict[str, str]] | None = None,
        memory: MemoryContext | None = None,
        reply_language: str = "en-IN",
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        if not self._is_ot_eligible(user):
            yield f"You are not eligible for OT. I am unable to find this information in my knowledge base. You can raise a ticket on https://goindigo.service-now.com/sp?id=sc_cat_item or email 6epeople@goindigo.in for further assistance on this."
            return

        combined_text = self._combined_text(quesion, hisotry)
        date_range = resolve_date_range_from_text(combined_text)
        if not date_range:
            yield (
                "Please provide the OT start date and end date so that I can review your overtime details."
                "Example: From 2026-02-23 to 2026-02-25."
            )
            return

        context_data = await self._build_ot_context(
            user,
            quesion,
            date_range["start_date"],
            date_range["end_date"],
            session_id=session_id,
        )
        
        parts = [
            format_user_context(user),
            f"Relevant data:\n{json.dumps(context_data, indent=2)}",
        ]
        
        memory_text = format_memory_context(memory)
        if memory_text:
            parts.append(memory_text)
            
        recent_history = merge_history(hisotry, memory)
        if recent_history:
            recent = recent_history[-6:]
            history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
            parts.append(f"Recent conversation:\n{history_text}")
            
        parts.append(reply_language_instruction(reply_language))
        parts.append(f"Question: {quesion}")
        
        message = "\n\n".join(parts)
        async for token in sk_client.stream(
            self._system_prompt,
            message,
            plugin_key=self.plugin_key,
        ):
            yield token
            
    
    