from typing import Protocol

from app.config import settings
from app.models.schemas import ChatMessage, Session, UserContext
from app.services.session_store import SessionStore, session_store as sqlite_session_store


class ChatStoreProtocol(Protocol):
    async def init(self) -> None: ...
    async def get_or_create_session_by_iga(self, user: UserContext) -> Session: ...
    async def create_session(self, user: UserContext) -> Session: ...
    async def get_session(
        self,
        session_id: str,
        *,
        load_messages: bool = True,
        message_limit: int | None = None,
    ) -> Session | None: ...
    async def close_session(self, session_id: str, iga: str) -> Session | None: ...
    async def save_feedback(self, session_id: str, iga: str, helpful: bool) -> Session | None: ...
    async def add_message(
        self, session_id: str, role: str, content: str, agent: str | None = None
    ) -> ChatMessage: ...
    async def get_recent_messages(self, session_id: str, limit: int = 20) -> list[ChatMessage]: ...


class ChatStoreFacade:
    """Routes chat persistence to Cosmos DB when configured, otherwise SQLite."""

    def __init__(self) -> None:
        self._backend: ChatStoreProtocol | None = None

    @property
    def backend_name(self) -> str:
        return "cosmos" if settings.use_cosmos else "sqlite"

    async def init(self) -> None:
        if settings.use_cosmos:
            from app.services.cosmos_store import CosmosStore

            self._backend = CosmosStore()
        else:
            self._backend = sqlite_session_store
        await self._backend.init()

    def _require_backend(self) -> ChatStoreProtocol:
        if self._backend is None:
            raise RuntimeError("Chat store not initialized")
        return self._backend

    async def get_or_create_session_by_iga(self, user: UserContext) -> Session:
        return await self._require_backend().get_or_create_session_by_iga(user)

    async def create_session(self, user: UserContext) -> Session:
        return await self._require_backend().create_session(user)

    async def get_session(
        self,
        session_id: str,
        *,
        load_messages: bool = True,
        message_limit: int | None = None,
    ) -> Session | None:
        return await self._require_backend().get_session(
            session_id,
            load_messages=load_messages,
            message_limit=message_limit,
        )

    async def close_session(self, session_id: str, iga: str) -> Session | None:
        return await self._require_backend().close_session(session_id, iga)

    async def save_feedback(self, session_id: str, iga: str, helpful: bool) -> Session | None:
        return await self._require_backend().save_feedback(session_id, iga, helpful)

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        agent: str | None = None,
    ) -> ChatMessage:
        return await self._require_backend().add_message(session_id, role, content, agent)

    async def get_recent_messages(self, session_id: str, limit: int = 20) -> list[ChatMessage]:
        return await self._require_backend().get_recent_messages(session_id, limit)


chat_store = ChatStoreFacade()

# Backward-compatible alias used by existing imports
session_store: SessionStore | ChatStoreFacade = chat_store
