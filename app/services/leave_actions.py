import asyncio
import json
import re
from datetime import datetime,timedelta

from app.models.schemas import UserContext
from app.services.leave_application_service import get_leave_application_service
from app.services.hr_data import hr_data
from app.services.conversation_context import last_assistant_message, looks_like_completed_task
from app.services.intent_keywords import APPLY_KEYWORDS, LEAVE_KEYWORDS, SICK_KEYWORDS
from app.services.language_context import contains_any, reply_language_instruction, resolve_reply_language
from app.services.sk_client import sk_client
from app.utils.date_context import resolve_dates_from_text

LEAVE_CONFIRM_SYSTEM = """You confirm a leave request submission for an employee.
Use ONLY the facts provided — never invent IDs or balances.
Include: request ID, leave type, date(s), pending status, reason if any.
Do NOT list the leave balance — it is appended separately as a table.
Be concise, friendly, use light markdown. One unified message."""

LEAVE_TYPES = "annual, sick, casual, comp_off, paternity, maternity"

LEAVE_STATUS_SYSTEM = f"""
You are responsible for extracting leave status search parameters from a user's query.
Return ONLY valid JSON with the following keys:
{{
  "leave_type": "annual | sick | casual | comp_off | paternity | maternity | null",
  "start_date": "YYYY-MM-DD | null",
  "end_date": "YYYY-MM-DD | null",
  "remarks": "string | null"
}}
Rules:
1. Leave Type
   - Extract the leave type if explicitly mentioned.
    - Allowed values: {LEAVE_TYPES}.
   - If not specified, set leave_type to null.
2. Date Resolution
   - Always resolve relative dates into concrete dates in YYYY-MM-DD format.
   - Use the current date as the reference date.
   - Use chat history if it helps clarify the request.
    - Infer the dates yourself from the conversation; do not ask the user to restate them if the meaning is clear.
3. Single Date
   - If the user provides a single date, set both start_date and end_date to that date.
4. Relative Date Expressions
   - Resolve expressions such as:
     - today
     - tomorrow
     - this week
     - next week
     - this month
     - next month
     - next Friday
     - second week of next month
     - last week
     - last month
   - Return the corresponding start_date and end_date in YYYY-MM-DD format.
5. Month or Year References
   - If the user mentions only a month (e.g., "January", "March 2027"):
     - start_date = first day of that month
     - end_date = last day of that month
   - If the user mentions only a year:
     - start_date = first day of the year
     - end_date = last day of the year
   - If a month and day are mentioned without a year, assume the current year.
6. Date Ranges
   - If the user provides a date range, extract the start and end dates exactly as specified.
   - If the range is partially specified, infer missing values when possible.
7. Remarks
   - Extract any additional relevant text as remarks.
   - If no remarks are present, set remarks to null.
8. Missing Information
   - If a field cannot be determined, set it to null.
Output Requirements:
- Return only valid JSON.
- Do not include markdown, explanations, code fences, or additional text.
- All dates must be returned in YYYY-MM-DD format.
"""
LEAVE_STATUS_REMARKS_SYSTEM = """You write one short, well-formatted sentence for a leave status remarks field.
Use a polite, clear sentence that tells the user exactly what is missing.
Return only the sentence, with no markdown, bullets, or quotes.
Keep it concise.
"""

_LEAVE_STATUS_TYPE_LABELS = (
    ("annual", "Privilege Leave - Regular"),
    ("casual/sick", "Casual/Sick Leave"),
    ("comp_off", "Comp Off Leave"),
    # ("paternity", "Paternity Leave"),
    # ("maternity", "Maternity Leave"),
)

MONTH_INDEX = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    # Common abbreviations
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

CONFIRM_STARTS = (
    "yes",
    "ok",
    "okay",
    "proceed",
    "confirm",
    "go ahead",
    "please do",
    "submit it",
    "haan",
    "han",
    "हाँ",
    "ठीक",
)


def _combined_text(question: str, history: list[dict[str, str]] | None) -> str:
    parts: list[str] = []
    if history:
        parts.extend(m["content"] for m in history[-8:])
    parts.append(question)
    return "\n".join(parts)


def _is_confirmation(text: str) -> bool:
    lower = text.lower().strip()
    return any(lower.startswith(word) for word in CONFIRM_STARTS)


def _extract_leave_type(text: str) -> str | None:
    if contains_any(text, SICK_KEYWORDS):
        return "sick"
    lower = text.lower()
    if "casual" in lower:
        return "casual"
    if any(word in lower for word in ("annual", "vacation", "pto", "earned", "privilege", "pl")):
        return "annual"
    return None

def _leave_status_type_table() -> str:
    lines = [
        "Supported leave types:",
        "| Leave Type |",
        "|-----------|",
    ]
    for _, label in _LEAVE_STATUS_TYPE_LABELS:
        lines.append(f"| {label} |")
    return "\n".join(lines)


def _extract_reason(text: str) -> str:
    for_match = re.search(r"\bfor\s+(.+?)(?:\.|$)", text, re.IGNORECASE)
    if for_match:
        reason = for_match.group(1).strip()
        if reason and len(reason) <= 120:
            return reason

    if contains_any(text, SICK_KEYWORDS):
        return "Fever"
    if "medical" in text.lower():
        return "Medical"
    if "family" in text.lower():
        return "Family personal work"
    if "vacation" in text.lower() or "holiday" in text.lower():
        return "Vacation"
    return ""


def _parse_explicit_date(text: str, reference: datetime) -> str | None:
    iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso:
        return iso.group(1)

    # Longest names first so "sept"/"september" match before "sep".
    month_names = "|".join(sorted(MONTH_INDEX.keys(), key=len, reverse=True))
    # Optional ordinal suffix on the day number (1st, 2nd, 3rd, 4th ...).
    ordinal = r"(?:st|nd|rd|th)?"

    month_day = re.search(
        rf"\b({month_names})\.?\s+(\d{{1,2}}){ordinal}(?:,?\s*(20\d{{2}}))?\b",
        text,
        re.IGNORECASE,
    )
    if month_day:
        month = MONTH_INDEX[month_day.group(1).lower()]
        day = int(month_day.group(2))
        year = int(month_day.group(3)) if month_day.group(3) else reference.year
        return datetime(year, month, day).strftime("%Y-%m-%d")

    day_month = re.search(
        rf"\b(\d{{1,2}}){ordinal}\s+(?:of\s+)?({month_names})\.?(?:,?\s*(20\d{{2}}))?\b",
        text,
        re.IGNORECASE,
    )
    if day_month:
        day = int(day_month.group(1))
        month = MONTH_INDEX[day_month.group(2).lower()]
        year = int(day_month.group(3)) if day_month.group(3) else reference.year
        return datetime(year, month, day).strftime("%Y-%m-%d")
    return None


def _resolve_leave_date(text: str, reference: datetime) -> str | None:
    explicit = _parse_explicit_date(text, reference)
    if explicit:
        return explicit

    resolved = resolve_dates_from_text(text, reference)
    lower = text.lower()
    for phrase, iso_date in sorted(resolved.items(), key=lambda item: len(item[0]), reverse=True):
        if phrase in lower:
            return iso_date
    return None


def _is_balance_query(question: str) -> bool:
    lower = question.lower().strip()
    if contains_any(lower, APPLY_KEYWORDS):
        return False
    if "balance" in lower:
        return True
    balance_phrases = (
        "how many leave",
        "how many days",
        "days left",
        "days remaining",
        "remaining leave",
        "leave left",
    )
    return any(phrase in lower for phrase in balance_phrases)


_LEAVE_BALANCE_LABELS = (
    ("annual", "Privilege Leave - Regular"),
    ("sick", "Sick Leave"),
    ("casual", "Casual Leave"),
    ("comp_off", "Comp Off Leave"),
)


def _leave_balance_texts(reply_language: str) -> tuple[str, dict[str, str], str]:
    if reply_language == "hi-IN":
        return (
            "आपका वर्तमान leave balance यह है:\n",
            {
                "annual": "प्रिविलेज लीव - नियमित",
                "sick": "बीमार अवकाश",
                "casual": "आकस्मिक अवकाश",
                "comp_off": "कम्प ऑफ़ अवकाश",
            },
            "\nयदि आपको leave policy की जानकारी चाहिए या छुट्टी के लिए apply करना है, तो बताइए.",
        )
    return (
        "Your current leave balances are:\n",
        {
            "annual": "Privilege Leave - Regular",
            "sick": "Sick Leave",
            "casual": "Casual Leave",
            "comp_off": "Comp Off Leave",
        },
        "\n",
    )


def format_leave_balance_reply(user: UserContext, balance: dict, reply_language: str = "en-IN") -> str:
    header, label_map, footer = _leave_balance_texts(reply_language)
    lines = [header, "| Leave Type | Leave Balance |", "|-----------|---------------|"]
    for key, label in _LEAVE_BALANCE_LABELS:
        days = int(balance.get(key, 0))
        unit = "day" if days == 1 else "days"
        lines.append(f"| {label_map.get(key, label)} | {days} {unit} |")
    lines.append(footer)
    return "\n".join(lines)


def try_leave_balance_reply(
    user: UserContext,
    question: str,
    reply_language: str = "en-IN",
    agent_id: str | None = None,
    session_id: str | None = None,
) -> str | None:
    """Fast path for read-only leave balance — no memory load or LLM."""
    if not _is_balance_query(question):
        return None
    balance = hr_data.get_leave_balance(
        user_email=user.email,
        user_id=user.user_id,
        agent_id=agent_id,
        session_id=session_id,
    )
    if not balance:
        return None
    return format_leave_balance_reply(user, balance, reply_language)


def _is_leave_query(question: str) -> bool:
    """Read-only questions about leave must not trigger a new submission."""
    lower = question.lower().strip()
    if not lower:
        return False

    query_starts = (
        "what ",
        "why ",
        "when ",
        "where ",
        "how ",
        "who ",
        "which ",
        "was ",
        "were ",
        "is ",
        "are ",
        "did ",
        "tell me",
        "show me",
        "list ",
        "give me",
    )
    if any(lower.startswith(prefix) for prefix in query_starts):
        return True

    query_phrases = (
        "reason for",
        "reason of",
        "what was",
        "what is",
        "status of",
        "details of",
        "information about",
        "how many days",
        "leave history",
        "my requests",
        "my request",
        "pending leave",
        "approved leave",
    )
    return any(phrase in lower for phrase in query_phrases)


def _pending_leave_confirmation(history: list[dict[str, str]] | None) -> bool:
    last = last_assistant_message(history)
    if not last or looks_like_completed_task(last):
        return False
    lower = last.lower()
    pending_phrases = (
        "should i submit",
        "shall i submit",
        "would you like me to submit",
        "confirm this leave",
        "proceed with this leave",
        "go ahead and submit",
    )
    return any(phrase in lower for phrase in pending_phrases)


def _assistant_asked_for_leave_reason(history: list[dict[str, str]] | None) -> bool:
    last = last_assistant_message(history)
    if not last or looks_like_completed_task(last):
        return False
    lower = last.lower()
    reason_phrases = (
        "provide a reason",
        "reason for your leave",
        "reason is required",
        "give a reason",
        "share a reason",
        "share the reason",
        "what is the reason",
        "tell me the reason",
        "why do you need",
    )
    return any(phrase in lower for phrase in reason_phrases)


def _is_leave_reason_reply(question: str, history: list[dict[str, str]] | None) -> bool:
    if not _assistant_asked_for_leave_reason(history):
        return False
    text = question.strip()
    if not text or len(text) > 300:
            return False
    if _is_leave_query(question):
        return False
    if contains_any(question, APPLY_KEYWORDS):
        return False
    return True


def _is_new_leave_application_request(question: str) -> bool:
    """User wants to start applying — not providing a reason or confirming a prior turn."""
    lower = question.lower().strip()
    if not contains_any(question, APPLY_KEYWORDS) and not contains_any(question, LEAVE_KEYWORDS):
        return False

    restart_markers = (
        "new leave",
        "another leave",
        "apply again",
        "fresh leave",
        "different leave",
        "one more leave",
    )
    if any(marker in lower for marker in restart_markers):
        return True

    reference = datetime.now()
    has_type = _extract_leave_type(question) is not None
    has_date = _resolve_leave_date(question, reference) is not None

    if contains_any(question, APPLY_KEYWORDS) and not has_type and not has_date:
        return True

    if has_type and not has_date:
        return True

    if leave_type := _extract_leave_type(question):
        if leave_type == "annual" and not _extract_reason(question):
            return True

    return False


def _assistant_is_collecting_leave_application(history: list[dict[str, str]] | None) -> bool:
    last = last_assistant_message(history)
    if not last or looks_like_completed_task(last):
        return False

    lower = last.lower()
    collection_phrases = (
        "what type of leave",
        "which date",
        "what date",
        "please enter your leave dates",
        "please select your leave type",
        "choose a leave type",
        "leave type would you like",
        "what type of leave would you like to apply",
    )
    return any(phrase in lower for phrase in collection_phrases)


def _context_text_for_active_flow(
    question: str,
    history: list[dict[str, str]] | None,
) -> str:
    """History + question for an in-progress apply flow (reason or confirm step only)."""
    return _combined_text(question, history)
def _user_text_for_reason(question: str, history: list[dict[str, str]] | None) -> str:
    parts = [question]
    if history:
        for entry in reversed(history[-6:]):
            if entry.get("role") == "user":
                parts.append(entry["content"])
    return "\n".join(parts)

def _leave_type_from_text(text: str | None) -> str | None:
    if not text:
        return None

    normalized = text.strip().lower()
    if not normalized:
        return None
    if normalized in {"annual", "annual_leave", "pl", "pl_p", "privilege", "privilege_leave"}:
        return "annual"
    if normalized in {"sick", "sick_leave", "sl", "slcl", "medical"}:
        return "sick"
    if normalized in {"casual", "casual_leave", "cl"}:
        return "casual"
    if normalized in {"comp_off", "comp", "comp off", "co", "comp_off_leave"}:
        return "comp_off"
    if normalized in {"paternity", "paternity_leave", "paternity leave", "pat"}:
        return "paternity"
    if normalized in {"maternity", "maternity_leave", "maternity leave", "mat"}:
        return "maternity"

    if "sick" in normalized:
        return "sick"
    if "casual" in normalized:
        return "casual"
    if any(word in normalized for word in ("annual", "vacation", "earned", "privilege", "pto")):
        return "annual"
    if "comp" in normalized and "off" in normalized:
        return "comp_off"
    if "paternity" in normalized:
        return "paternity"
    if "maternity" in normalized:
        return "maternity"
    return None


def _leave_type_code_from_label(leave_type: str | None) -> str | None:
    if leave_type == "annual":
        return "PL_P"
    if leave_type == "sick":
        return "CSL"
    if leave_type == "casual":
        return "CSL"
    if leave_type == "comp_off":
        return "CO"
    if leave_type == "paternity":
        return "PTL"
    if leave_type == "maternity":
        return "MAT"
    return None

 
def _build_leave_status_missing_fields(
    leave_type: str | None,
    start_date: str | None,
    end_date: str | None,
) -> list[str]:
    missing: list[str] = []
    if not leave_type:
        missing.append("leave type")
    if not (start_date or end_date):
        missing.append("date")
    return missing


async def _generate_leave_status_remarks(missing_fields: list[str]) -> str | None:
    if not missing_fields:
        return None

    if missing_fields == ["leave type", "date"]:
        detail = "the leave type and date"
    elif missing_fields == ["leave type"]:
        detail = "the leave type"
    else:
        detail = "the leave date"

    prompt = (
        f"Missing details: {detail}.\n"
        "Write one polite sentence asking the user for the missing details."
    )
    try:
        remarks = await sk_client.complete(LEAVE_STATUS_REMARKS_SYSTEM, prompt, temperature=0.2)
        cleaned = remarks.strip().strip('"').strip("'")
        return cleaned or None
    except Exception:
        if missing_fields == ["leave type", "date"]:
            return "Please provide the leave type and date."
        if missing_fields == ["leave type"]:
            return "Please provide the leave type."
        return "Please provide the leave date."


def _extract_json_object(text: str) -> dict[str, str | None]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    candidate = match.group(0) if match else cleaned
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {}

    if not isinstance(parsed, dict):
        return {}
    return {
        "leave_type": parsed.get("leave_type"),
        "start_date": parsed.get("start_date"),
        "end_date": parsed.get("end_date"),
        "remarks": parsed.get("remarks"),
    }


def _is_iso_date(value: str | None) -> bool:
    if not value:
        return False
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()))


async def _extract_leave_status_payload(
    question: str,
    history: list[dict[str, str]] | None,
) -> dict[str, str | None]:
    combined = _combined_text(question, history)
    user_prompt = (
        f"Current date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"Conversation:\n{combined}\n\n"
        "Extract leave status search fields now."
    )

    payload: dict[str, str | None] = {}
    try:
        response = await sk_client.complete(LEAVE_STATUS_SYSTEM, user_prompt)
        payload = _extract_json_object(response)
    except Exception:
        payload = {}

    leave_type = _leave_type_from_text(payload.get("leave_type"))
    start_date = payload.get("start_date") if _is_iso_date(payload.get("start_date")) else None
    end_date = payload.get("end_date") if _is_iso_date(payload.get("end_date")) else None

    if start_date and not end_date:
        end_date = start_date
    if end_date and not start_date:
        start_date = end_date

    if start_date and end_date and end_date < start_date:
        start_date, end_date = end_date, start_date

    missing_fields = _build_leave_status_missing_fields(leave_type, start_date, end_date)
    remarks = await _generate_leave_status_remarks(missing_fields)

    return {
        "leave_type": leave_type,
        "leave_type_code": _leave_type_code_from_label(leave_type),
        "start_date": start_date,
        "end_date": end_date,
        "remarks": remarks,
    }



async def _format_confirmation_llm(
    user: UserContext,
    *,
    leave_type: str,
    leave_date: str,
    days: int,
    reason: str,
    balance: dict,
    reply_language: str,
    user_message: str,
) -> str:
    lang = resolve_reply_language(user_message, reply_language)
    facts = {
        "employee_name": user.name,
        "leave_type": leave_type,
        "status": "pending",
        "date": leave_date,
        "message": "Your leave request has been submitted successfully.",
    }
    user_prompt = (
        f"{reply_language_instruction(lang)}\n\n"
        f"Leave submission facts:\n{json.dumps(facts, indent=2)}"
    )
    from app.services.sk_client import sk_client

    summary = await sk_client.complete(LEAVE_CONFIRM_SYSTEM, user_prompt, temperature=0.2)
    balance_table = format_leave_balance_reply(user, balance, lang)
    return f"{summary}\n\n{balance_table}"


def format_leave_submission_reply(
    user: UserContext,
    *,
    leave_type: str,
    leave_date: str,
    days: int,
    reason: str,
    balance: dict,
) -> str:
    type_label = leave_type.capitalize()
    lines = [
        f"Your {type_label} leave request has been submitted.",
        f"- **Date:** {leave_date}" + (f" ({days} day{'s' if days != 1 else ''})" if days else ""),
        "- **Status:** Pending approval",
        "",
        format_leave_balance_reply(user, balance),
    ]
    return "\n".join(lines)


async def _refresh_leave_balance_after_submit(
    user: UserContext,
    previous_balance: dict,
    *,
    attempts: int = 4,
    delay_seconds: float = 1.5,
) -> dict:
    latest_balance = hr_data.get_leave_balance(user_email=user.email, user_id=user.user_id)
    if latest_balance and latest_balance != previous_balance:
        return latest_balance

    for _ in range(max(attempts - 1, 0)):
        await asyncio.sleep(delay_seconds)
        latest_balance = hr_data.get_leave_balance(user_email=user.email, user_id=user.user_id)
        if latest_balance and latest_balance != previous_balance:
            return latest_balance

    return latest_balance or previous_balance


async def _submit_and_confirm(
    user: UserContext,
    *,
    leave_type: str,
    leave_date: str,
    days: int,
    reason: str,
    reply_language: str,
    user_message: str,
) -> str:
    
    leave_application_service = get_leave_application_service()
    previous_balance = hr_data.get_leave_balance(user_email=user.email, user_id=user.user_id)

    leave_type_map = {
        "annual": {"code": "PL_P", "name": "Privilege Leave - Regular"},
        "sick": {"code": "SLCL", "name": "Sick Leave"},
        "casual": {"code": "CL", "name": "Casual Leave"},
        "comp_off": {"code": "CO", "name": "Comp Off Leave"},
    }
    selected_leave_type = leave_type_map.get(leave_type, {"code": leave_type, "name": leave_type})

    submission_result = await leave_application_service._submit_leave_application(
        user_context=user.model_dump(),
        leave_type=selected_leave_type,
        start_date=datetime.strptime(leave_date, "%Y-%m-%d"),
        end_date=datetime.strptime(leave_date, "%Y-%m-%d"),
        session_detail="FullDay",
    )

    request_data = submission_result.get("data", {}) if isinstance(submission_result, dict) else {}

    if submission_result.get("status") != "success":
        return submission_result.get("message", "I couldn't complete your leave application right now. Please try again later.")

    balance = await _refresh_leave_balance_after_submit(user, previous_balance)
    status_code = request_data.get("statusCode")
    status_code_str = str(status_code) if status_code is not None else ""
    if status_code_str != "200":
        error_message = (
            request_data.get("messageText")
            or request_data.get("Message")
            or submission_result.get("message")
            or "I couldn't complete your leave application right now. Please try again later."
        )
        return f"{error_message}:\n\n{format_leave_balance_reply(user, balance, reply_language)}"
   
    try:
        return await _format_confirmation_llm(
            user,
            leave_type=leave_type,
            leave_date=leave_date,
            days=days,
            reason=reason,
            balance=balance,
            reply_language=reply_language,
            user_message=user_message,
        )
    except Exception:
        return format_leave_submission_reply(
            user,
            leave_type=leave_type,
            leave_date=leave_date,
            days=days,
            reason=reason,
            balance=balance,
        )


async def try_submit_leave(
    user: UserContext,
    question: str,
    history: list[dict[str, str]] | None = None,
    reply_language: str = "en-IN",
) -> str | None:
    """
    Submit leave in code (Azure v1 has no tool calling), then let LLM format the confirmation
    in the user's language.
    """
    if _is_leave_query(question):
        return None

    reference = datetime.now()
    flow_text = _context_text_for_active_flow(question, history)
    flow_leave_type = _extract_leave_type(flow_text)
    flow_leave_date = _resolve_leave_date(flow_text, reference)

    if _is_leave_reason_reply(question, history):
        if flow_leave_type and flow_leave_date:
            return await _submit_and_confirm(
                user,
                leave_type=flow_leave_type,
                leave_date=flow_leave_date,
                days=1,
                reason=question.strip(),
                reply_language=reply_language,
                user_message=question,
            )
        return None

    if _is_confirmation(question) and _pending_leave_confirmation(history):
        if flow_leave_type and flow_leave_date:
            reason = _extract_reason(_user_text_for_reason(question, history))
            return await _submit_and_confirm(
                user,
                leave_type=flow_leave_type,
                leave_date=flow_leave_date,
                days=1,
                reason=reason,
                reply_language=reply_language,
                user_message=question,
            )
        return None

    if _assistant_is_collecting_leave_application(history):
        if flow_leave_type and flow_leave_date:
            reason = _extract_reason(_user_text_for_reason(question, history))
            if flow_leave_type != "annual" or reason:
                return await _submit_and_confirm(
                    user,
                    leave_type=flow_leave_type,
                    leave_date=flow_leave_date,
                    days=1,
                    reason=reason,
                    reply_language=reply_language,
                    user_message=question,
                )
        return None

    if _is_new_leave_application_request(question):
        return None

    if not contains_any(question, APPLY_KEYWORDS):
        return None

    leave_type = _extract_leave_type(question)
    leave_date = _resolve_leave_date(question, reference)
    if not leave_type or not leave_date:
        return None

    reason = _extract_reason(question)
    if leave_type == "annual" and not reason:
        return None
    return await _submit_and_confirm(
        user,
        leave_type=leave_type,
        leave_date=leave_date,
        days=1,
        reason=reason or question.strip(),
        reply_language=reply_language,
        user_message=question,
    )


def _is_leave_apply_intent(question: str, history: list[dict[str, str]] | None) -> bool:
    """True when the user is trying to apply for leave (new request or in-progress flow)."""
    if _is_new_leave_application_request(question):
        return True
    if _assistant_is_collecting_leave_application(history):
        return True
    if _is_leave_reason_reply(question, history):
        return True
    if _is_confirmation(question) and _pending_leave_confirmation(history):
        return True
    if contains_any(question, APPLY_KEYWORDS) and (
        contains_any(question, LEAVE_KEYWORDS) or _extract_leave_type(question) is not None
    ):
        return True
    return False


def _leave_apply_fallback_text(missing: list[str], reply_language: str) -> str:
    """Deterministic guidance message listing the details still required to apply leave."""
    if reply_language == "hi-IN":
        labels = {
            "type": "leave का प्रकार (जैसे privilege, sick, casual)",
            "date": "किस तारीख के लिए (dates)",
            "reason": "leave का कारण",
        }
        needed = ", ".join(labels[item] for item in missing)
        return (
            "मैं आपका leave apply करने में मदद कर सकता/सकती हूँ, लेकिन अभी यह submit नहीं हुआ है। "
            f"कृपया यह जानकारी दें: {needed}. "
            "इसके बाद मैं आपका leave request submit कर दूँगा/दूँगी।"
        )
    labels = {
        "type": "the leave type (e.g. privilege, sick, casual)",
        "date": "the date(s) you need off",
        "reason": "the reason for the leave",
    }
    needed = ", ".join(labels[item] for item in missing)
    return (
        "We can only show leave details, we are not able to apply leave."
    )


def try_leave_apply_fallback(
    user: UserContext,
    question: str,
    history: list[dict[str, str]] | None = None,
    reply_language: str = "en-IN",
) -> str | None:
    """
    Deterministic fallback for an apply-leave intent that was NOT submitted.

    Called only after ``try_submit_leave`` returned ``None``. Prevents the LLM from
    hallucinating a fake confirmation by returning a clear message that names the
    details still required to complete the leave application.
    """
    if _is_leave_query(question):
        return None
    if not _is_leave_apply_intent(question, history):
        return None

    reference = datetime.now()
    flow_text = _context_text_for_active_flow(question, history)
    leave_type = _extract_leave_type(flow_text)
    leave_date = _resolve_leave_date(flow_text, reference)
    reason = _extract_reason(_user_text_for_reason(question, history))

    missing: list[str] = []
    if not leave_type:
        missing.append("type")
    if not leave_date:
        missing.append("date")
    if leave_type == "annual" and not reason:
        missing.append("reason")

    if not missing:
        return None

    lang = resolve_reply_language(question, reply_language)
    return _leave_apply_fallback_text(missing, lang)

def _is_leave_status_query(question: str) -> bool:
    """True when the user is asking about leave status (not applying)."""
    lower = question.lower().strip()
    if not lower:
        return False

    status_phrases = (
        "leave status",
        "leave application status",
        "status of my leave",
        "my leave request",
        "my leave requests",
        "pending leave",
        "approved leave",
        "rejected leave",
        "leave history",
        "leave details",
    )
    return any(phrase in lower for phrase in status_phrases)

async def leave_status_reply(
    user: UserContext,
    question: str,
    history: list[dict[str, str]] | None = None,
    reply_language: str = "en-IN",
    agent_id: str | None = None,
    session_id: str | None = None,
) -> str | None:
    """Check leave status in code (Azure v1 has no tool calling)."""
    if not _is_leave_status_query(question):
        return None
 
    parsed_payload = await _extract_leave_status_payload(question, history)
    remarks = parsed_payload.get("remarks")
    if not parsed_payload.get("leave_type"):
        table = _leave_status_type_table()
        if remarks:
            return f"{remarks}\n\n{table}"
        return table
    if remarks:
        return remarks
 
    leave_application_service = get_leave_application_service()
    status_reply = await leave_application_service.get_leave_status(user, parsed_payload, agent_id=agent_id, session_id=session_id)
    if not status_reply:
        return None
    return status_reply
