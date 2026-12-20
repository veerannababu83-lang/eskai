"""Shared conversation history helpers — no reply templates."""

COMPLETION_SIGNALS = (
    "submitted",
    "request id",
    "approved",
    "updated balance",
    "you will be notified",
    "done,",
    "has been submitted",
)


def last_assistant_message(history: list[dict[str, str]] | None) -> str | None:
    if not history:
        return None
    for entry in reversed(history):
        if entry.get("role") == "assistant":
            
            return entry.get("content")
    return None


def looks_like_completed_task(assistant_message: str) -> bool:
    lower = assistant_message.lower()
    return any(signal in lower for signal in COMPLETION_SIGNALS)
