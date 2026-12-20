import re
from datetime import datetime

from app.config import settings
from app.models.schemas import UserContext
from app.services.hr_data import hr_data

TABLE_HEADERS = ["Date", "Holiday"]

LIST_PHRASES = (
    "upcoming holiday",
    "company holiday",
    "holiday calendar",
    "holiday list",
    "list holiday",
    "show holiday",
    "holidays in",
    "holidays for",
    "this month",
    "this year",
)

MONTH_PATTERNS: list[tuple[str, int]] = [
    (r"\bjan(?:uary)?\b", 1),
    (r"\bfeb(?:ruary)?\b", 2),
    (r"\bmar(?:ch)?\b", 3),
    (r"\bapr(?:il)?\b", 4),
    (r"\bmay\b", 5),
    (r"\bjun(?:e)?\b", 6),
    (r"\bjul(?:y)?\b", 7),
    (r"\baug(?:ust)?\b", 8),
    (r"\bsep(?:t(?:ember)?)?\b", 9),
    (r"\boct(?:o+)?ber\b", 10),
    (r"\bnov(?:ember)?\b", 11),
    (r"\bdec(?:ember)?\b", 12),
]


def _format_date(iso_date: str) -> str:
    return datetime.strptime(iso_date, "%Y-%m-%d").strftime("%d %B %Y")


def _extract_year(question: str, reference: datetime) -> int:
    match = re.search(r"\b(20\d{2})\b", question)
    if match:
        return int(match.group(1))
    return reference.year


def _extract_month_filter(question: str, reference: datetime | None = None) -> tuple[int, int] | None:
    ref = reference or datetime.now()
    lower = question.lower()

    if "this month" in lower:
        return (_extract_year(question, ref), ref.month)

    for pattern, month_num in MONTH_PATTERNS:
        if re.search(pattern, lower):
            return (_extract_year(question, ref), month_num)

    return None


def _filter_holidays_by_month(holidays: list[dict], year: int, month: int) -> list[dict]:
    prefix = f"{year}-{month:02d}"
    return [h for h in holidays if h.get("date", "").startswith(prefix)]


def _filter_upcoming_holidays(
    holidays: list[dict],
    reference: datetime | None = None,
) -> list[dict]:
    today = (reference or datetime.now()).strftime("%Y-%m-%d")
    return [h for h in holidays if h.get("date", "") >= today]


def _type_label(holiday: dict, employee_location: str) -> str:
    holiday_type = holiday.get("type", "").lower()
    location = holiday.get("location", "All")

    if holiday_type == "mandatory":
        return "Mandatory"
    if holiday_type == "optional":
        return "Optional"
    if holiday_type == "regional":
        if location != "All":
            return f"Regional ({location})"
        return f"Regional ({employee_location})"
    return holiday_type.capitalize() or "—"


def _location_label(location: str) -> str:
    return "All locations" if location == "All" else location


def _holiday_row(holiday: dict, employee_location: str) -> str:
    return (
        "| "
        + " | ".join(
            [
                _format_date(holiday["date"]),
                holiday.get("name", ""),
                _location_label(holiday.get("location", "All")),
                _type_label(holiday, employee_location),
            ]
        )
        + " |"
    )


def format_holidays_table(
    holidays: list[dict],
    location: str,
    employee_name: str,
    *,
    period_label: str | None = None,
) -> str:
    first_name = employee_name.split()[0]
    sorted_holidays = sorted(holidays, key=lambda h: h.get("date", ""))

    if period_label:
        scope = f"**{period_label}** for **{location}** employees"
    else:
        scope = f"upcoming holidays for **{location}** employees"

    if not sorted_holidays:
        return (
            f"Hi {first_name},\n\n"
            f"No holidays were found for {scope}."
        )

    lines = [
        f"Hi {first_name},",
        "",
        f"Here are the company holidays for {scope}:",
        "",
        "| " + " | ".join(TABLE_HEADERS) + " |",
        "| " + " | ".join(["---"] * len(TABLE_HEADERS)) + " |",
    ]
    for holiday in sorted_holidays:
        lines.append(_holiday_row(holiday, location))

    optional = [h for h in sorted_holidays if h.get("type", "").lower() == "optional"]
    if optional:
        names = ", ".join(h["name"] for h in optional)
        verb = "are" if len(optional) > 1 else "is"
        lines.extend(
            [
                "",
                f"**Note:** {names} {verb} optional — you may take the day off but it is not mandatory.",
            ]
        )

    return "\n".join(lines)


def _is_holiday_list_query(question: str) -> bool:
    lower = question.lower()
    if "policy" in lower and not any(p in lower for p in ("holiday", "holidays", "floating", "optional")):
        return False
    if any(phrase in lower for phrase in LIST_PHRASES):
        return True
    return "holiday" in lower or "holidays" in lower


def try_holiday_list(
    user: UserContext,
    question: str,
    agent_id: str | None = None,
    session_id: str | None = None,
) -> str | None:
    if not _is_holiday_list_query(question):
        return None

    reference = datetime.now().replace(year=settings.sap_holiday_year)
    holidays = hr_data.get_holidays(user.location, agent_id=agent_id, session_id=session_id)
    month_filter = _extract_month_filter(question, reference)

    if month_filter:
        year, month = month_filter
        holidays = _filter_holidays_by_month(holidays, year, month)
        period_label = datetime(year, month, 1).strftime("%B %Y")
        return format_holidays_table(
            holidays,
            user.location,
            user.name,
            period_label=period_label,
        )

    holidays = _filter_upcoming_holidays(holidays, reference)
    return format_holidays_table(holidays, user.location, user.name)
