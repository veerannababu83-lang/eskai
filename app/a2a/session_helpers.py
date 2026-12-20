"""Session and user helpers for the A2A server (mirrors main.py logic without importing it)."""

from collections import defaultdict

from app.config import settings
from app.models.schemas import Session, UserContext
from app.services.chat_store import chat_store
from app.services.session_cache import session_cache
from app.services.user_service import user_service


# Per-user mapping: iga -> {context_id -> session_id}
_A2A_CONTEXT_TO_SESSION: dict[str, dict[str, str]] = defaultdict(dict)
# Global ownership: context_id -> iga (prevents cross-user context reuse)
_A2A_CONTEXT_OWNER: dict[str, str] = {}


def resolve_user(iga: str) -> UserContext:
    user = user_service.get_user_by_iga(iga)
    if not user:
        raise ValueError(f"User not found for iga={iga}")
    return user


def history_from_session(session: Session) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in session.messages]


async def load_chat_session(user: UserContext, session_id: str | None) -> Session | None:
    if session_id:
        cached = session_cache.get(session_id)
        if cached:
            if cached.user.iga != user.iga:
                raise PermissionError("Session does not belong to this user")
            if cached.status != "closed":
                return cached

        session = await chat_store.get_session(
            session_id,
            message_limit=settings.memory_short_term_limit,
        )
        if session:
            if session.user.iga != user.iga:
                raise PermissionError("Session does not belong to this user")
            session_cache.put(session)
        return session

    session = await chat_store.get_or_create_session_by_iga(user)
    if not session.messages:
        loaded = await chat_store.get_session(
            session.session_id,
            message_limit=settings.memory_short_term_limit,
        )
        if loaded:
            session = loaded
    session_cache.put(session)
    return session


async def persist_turn(
    session_id: str,
    *,
    user_message: str,
    assistant_message: str,
    agent: str = "assistant",
) -> None:
    session_cache.append_message(session_id, "user", user_message)
    session_cache.append_message(session_id, "assistant", assistant_message, agent=agent)
    await chat_store.add_message(session_id, "user", user_message)
    await chat_store.add_message(session_id, "assistant", assistant_message, agent=agent)


def assert_a2a_context_owner(iga: str, context_id: str | None) -> None:
    """Reject context IDs already bound to a different authenticated user."""
    if not iga or not context_id:
        return
    owner = _A2A_CONTEXT_OWNER.get(context_id)
    if owner and owner != iga:
        raise PermissionError("A2A context does not belong to the authenticated user.")


def map_a2a_context_to_session(iga: str, context_id: str, session_id: str) -> None:
    if not iga or not context_id or not session_id:
        return
    assert_a2a_context_owner(iga, context_id)
    _A2A_CONTEXT_OWNER[context_id] = iga
    _A2A_CONTEXT_TO_SESSION[iga][context_id] = session_id


def resolve_session_id_from_a2a_context(iga: str, context_id: str | None) -> str | None:
    if not iga or not context_id:
        return None
    assert_a2a_context_owner(iga, context_id)
    return _A2A_CONTEXT_TO_SESSION.get(iga, {}).get(context_id)