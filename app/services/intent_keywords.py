"""Keywords for routing/actions only — not translations. LLM handles all reply wording."""

LEAVE_KEYWORDS = (
    "leave",
    "लीव",
    "liv",
    "छुट्टी",
    "chutti",
    "chuti",
    "अवकाश",
    "avakash",
)
APPLY_KEYWORDS = (
    "apply",
    "appli",
    "aplai",
    "अप्लाई",
    "aplai",
    "करनी",
    "karni",
    "चाहिए",
    "chahiye",
    "chahte",
    "chahti",
    "submit",
    "book",
)
SICK_KEYWORDS = ("sick", "बीमार", "bimar", "fever", "बुखार", "bukhar")

# --- Assistant agent routing (greeting / profile / ack) — replies come from prompts/assistant.txt ---

GREETING_PHRASES = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hiya",
        "howdy",
        "greetings",
        "good morning",
        "good afternoon",
        "good evening",
        "good day",
        "namaste",
        "hello there",
        "hi there",
        "hey there",
    }
)

SHORT_ACK_PHRASES = frozenset(
    {
        "fine",
        "ok",
        "okay",
        "k",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "yes",
        "yep",
        "yeah",
        "sure",
        "good",
        "great",
        "done",
        "noted",
        "cool",
        "perfect",
    }
)

PROFILE_PHRASES = (
    "what is my name",
    "what's my name",
    "whats my name",
    "tell me my name",
    "who am i",
    "my profile",
    "my details",
    "my information",
    "my basic details",
    "employee details",
    "about me",
    "what is my email",
    "what's my email",
    "what is my band",
    "what's my band",
    "what is my location",
    "what is my department",
    "where am i based",
    "mera naam",
    "naam kya hai",
    "mera profile",
    "main kaun hoon",
)


def _normalize_intent_text(text: str) -> str:
    return text.lower().strip().strip("!.,?")


def _strip_leading_ack(text: str) -> str:
    normalized = _normalize_intent_text(text)
    for prefix in ("ok", "okay", "k", "sure", "yes", "yeah", "yep"):
        if normalized.startswith(f"{prefix} "):
            return normalized[len(prefix) :].strip(" ,.")
        if normalized.startswith(f"{prefix},"):
            return normalized[len(prefix) + 1 :].strip(" ,.")
    return normalized


def is_assistant_intent(message: str) -> bool:
    """True when the message should route to the assistant agent (prompt-driven replies)."""
    raw = message.strip()
    if not raw:
        return False

    normalized = _strip_leading_ack(raw)
    if not normalized:
        return False

    if "?" not in raw:
        if normalized in GREETING_PHRASES:
            return True
        words = normalized.split()
        if len(words) <= 3 and words and words[0] in {"hi", "hello", "hey", "hiya"}:
            return True
        if normalized in SHORT_ACK_PHRASES or normalized.startswith("thank"):
            return True
        if len(words) <= 2 and normalized in SHORT_ACK_PHRASES:
            return True
        if len(words) <= 4 and any("\u0900" <= c <= "\u097f" for c in raw):
            return True

    if any(phrase in normalized for phrase in PROFILE_PHRASES):
        return True

    return False
