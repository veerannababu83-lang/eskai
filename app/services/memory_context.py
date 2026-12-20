from app.models.schemas import MemoryContext


def format_memory_context(memory: MemoryContext | None) -> str:
    if not memory:
        return ""

    parts: list[str] = []
    if memory.semantic_facts:
        facts = "\n".join(f"- {fact}" for fact in memory.semantic_facts)
        parts.append(f"Known facts about this employee:\n{facts}")

    if memory.episodic_events:
        events = "\n".join(f"- {event}" for event in memory.episodic_events)
        parts.append(f"Relevant past interactions:\n{events}")

    return "\n\n".join(parts)


def merge_history(
    short_term: list[dict[str, str]] | None,
    memory: MemoryContext | None,
) -> list[dict[str, str]]:
    """Prefer explicit short-term history from memory context when present."""
    if memory and memory.short_term:
        return memory.short_term
    return short_term or []
