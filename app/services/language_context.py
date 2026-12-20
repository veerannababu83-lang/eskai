"""Language detection and LLM reply-language instructions — no hardcoded translations."""

LANGUAGE_NAMES: dict[str, str] = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
    "pa-IN": "Punjabi",
}

# Azure Neural voices for Voice Live TTS (Indian locales).
AZURE_VOICES: dict[str, str] = {
    "en-IN": "en-IN-NeerjaNeural",
    "hi-IN": "hi-IN-SwaraNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "te-IN": "te-IN-ShrutiNeural",
    "kn-IN": "kn-IN-SapnaNeural",
    "ml-IN": "ml-IN-SobhanaNeural",
    "mr-IN": "mr-IN-AarohiNeural",
    "bn-IN": "bn-IN-TanishaaNeural",
    "gu-IN": "gu-IN-DhwaniNeural",
    "pa-IN": "pa-IN-VaaniNeural",
}

SCRIPT_RANGES: list[tuple[str, tuple[int, int]]] = [
    ("hi-IN", (0x0900, 0x097F)),
    ("bn-IN", (0x0980, 0x09FF)),
    ("pa-IN", (0x0A00, 0x0A7F)),
    ("gu-IN", (0x0A80, 0x0AFF)),
    ("ta-IN", (0x0B80, 0x0BFF)),
    ("te-IN", (0x0C00, 0x0C7F)),
    ("kn-IN", (0x0C80, 0x0CFF)),
    ("ml-IN", (0x0D00, 0x0D7F)),
]

# Spoken/written requests for a specific reply language (English + native keywords).
EXPLICIT_LANGUAGE_REQUESTS: dict[str, tuple[str, ...]] = {
    "hi-IN": (
        "in hindi",
        "hindi language",
        "hindi me",
        "hindi mein",
        "in hind",
        "हिंदी",
        "हिन्दी",
    ),
    "ta-IN": ("in tamil", "tamil language", "tamil la", "தமிழ்", "tamilil"),
    "te-IN": ("in telugu", "telugu language", "telugu lo", "తెలుగు"),
    "kn-IN": ("in kannada", "kannada language", "kannadadalli", "ಕನ್ನಡ"),
    "ml-IN": ("in malayalam", "malayalam language", "malayalamil", "മലയാളം"),
    "mr-IN": ("in marathi", "marathi language", "marathit", "मराठी"),
    "bn-IN": ("in bengali", "bengali language", "bangla", "banglay", "বাংলা"),
    "gu-IN": ("in gujarati", "gujarati language", "gujaratima", "ગુજરાતી"),
    "pa-IN": ("in punjabi", "punjabi language", "punjab vich", "ਪੰਜਾਬੀ"),
    "en-IN": ("in english", "english language", "english me", "english mein"),
}


def detect_script_language(text: str) -> str | None:
    for char in text:
        code = ord(char)
        for lang_code, (start, end) in SCRIPT_RANGES:
            if start <= code <= end:
                return lang_code
    return None


def detect_explicit_language_request(text: str) -> str | None:
    """Detect when the user asks for an answer in a specific language."""
    lower = text.lower()
    for lang_code, patterns in EXPLICIT_LANGUAGE_REQUESTS.items():
        if any(pattern in lower or pattern in text for pattern in patterns):
            return lang_code
    return None


def resolve_reply_language(message: str, hint: str | None = None) -> str:
    """
    Resolve the language the assistant should reply in.

    Priority: native script in message → explicit language request → UI/voice hint → English.
    """
    detected = detect_script_language(message)
    if detected:
        return detected

    explicit = detect_explicit_language_request(message)
    if explicit:
        return explicit

    if hint and hint in LANGUAGE_NAMES:
        return hint

    return "en-IN"


def azure_voice_for_language(lang_code: str, default: str = "en-IN-NeerjaNeural") -> str:
    return AZURE_VOICES.get(lang_code, default)


def reply_language_instruction(lang_code: str) -> str:
    language = LANGUAGE_NAMES.get(lang_code, "English")
    return (
        f"Reply language: {language} ({lang_code}).\n"
        f"You MUST respond entirely in {language}. "
        f"Translate specialist answers and policy content into {language} as needed. "
        f"Never refuse to answer in {language} or say you can only respond in another language."
    )


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(keyword in lower or keyword in text for keyword in keywords)
