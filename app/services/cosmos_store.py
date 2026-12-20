import logging
import uuid
from datetime import datetime

from pydantic import ValidationError

from app.config import settings
from app.models.schemas import ChatMessage, Session, UserContext
from app.services.cosmos.client import (
    DOC_MESSAGE,
    DOC_SESSION,
    cosmos_client,
    iga_from_session_id,
)

logger = logging.getLogger(__name__)


class CosmosStore:
    """Chat sessions and messages in a single Cosmos container (free-tier friendly)."""

    @staticmethod
    def _is_placeholder_user(user: UserContext | dict | None) -> bool:
        """True when stored profile looks synthetic / incomplete (not a real SAP snapshot)."""
        if user is None:
            return True
        if isinstance(user, UserContext):
            data = user.model_dump()
        elif isinstance(user, dict):
            data = user
        else:
            return True

        iga = str(data.get("iga") or "").strip()
        name = str(data.get("name") or "").strip()
        email = str(data.get("email") or "").strip().lower()
        band = str(data.get("band") or "").strip()
        location = str(data.get("location") or "").strip()

        if not name or not email:
            return True
        if name in {"Unknown User", "unknown"}:
            return True
        if iga and name.lower() in {f"employee {iga}".lower(), f"user {iga}".lower()}:
            return True
        if name.lower().startswith("employee ") and (not band or not location):
            return True
        if email.endswith("@example.com") or email == "unknown@example.com":
            return True
        if iga and email == f"{iga.lower()}@example.com":
            return True
        return False

    @staticmethod
    def _resolve_live_user(iga: str) -> UserContext | None:
        if not iga:
            return None
        try:
            from app.services.user_service import user_service

            return user_service.get_user_by_iga(iga)
        except Exception as exc:
            logger.warning("Live user resolve failed for iga=%s: %s", iga, exc)
            return None

    @classmethod
    def _coerce_user_context(cls, row: dict) -> UserContext:
        """Build a valid UserContext; rehydrate placeholder/legacy rows from SAP when possible."""
        raw_user = row.get("user") if isinstance(row.get("user"), dict) else {}
        iga = str(raw_user.get("iga") or row.get("iga") or "").strip()

        payload = {
            **raw_user,
            "iga": iga,
            "user_id": str(
                raw_user.get("user_id") or raw_user.get("userId") or row.get("iga") or iga or ""
            ),
            "name": str(raw_user.get("name") or row.get("name") or ""),
            "email": str(raw_user.get("email") or row.get("email") or ""),
            "band": str(raw_user.get("band") or row.get("band") or ""),
            "location": str(raw_user.get("location") or row.get("location") or ""),
            "department": str(
                raw_user.get("department") or row.get("department") or "Engineering"
            ),
        }

        # Prefer live SAP profile whenever stored snapshot is missing or placeholder.
        if cls._is_placeholder_user(payload):
            resolved = cls._resolve_live_user(iga)
            if resolved and not cls._is_placeholder_user(resolved):
                return resolved

        try:
            user = UserContext.model_validate(payload)
            if not cls._is_placeholder_user(user):
                return user
            # Valid but still placeholder → try SAP once more (covers empty optional fields cases).
            resolved = cls._resolve_live_user(iga)
            if resolved and not cls._is_placeholder_user(resolved):
                return resolved
            return user
        except ValidationError:
            resolved = cls._resolve_live_user(iga)
            if resolved:
                return resolved
            # Last-resort minimal safe context to avoid hard 500 on legacy rows.
            return UserContext.model_validate(
                {
                    "iga": iga or "unknown",
                    "user_id": payload.get("user_id") or iga or "unknown",
                    "name": payload.get("name") or "Unknown User",
                    "email": payload.get("email") or "unknown@example.com",
                    "band": payload.get("band") or "",
                    "location": payload.get("location") or "",
                    "department": payload.get("department") or "Engineering",
                }
            )

    async def _persist_session_user(self, session: Session, user: UserContext) -> Session:
        """Overwrite the session document user snapshot with a fresh profile."""
        now = datetime.utcnow().isoformat()
        document = {
            "id": session.session_id,
            "iga": user.iga,
            "doc_type": DOC_SESSION,
            "user": user.model_dump(),
            "status": session.status,
            "feedback": session.feedback,
            "created_at": session.created_at.isoformat(),
            "updated_at": now,
            "closed_at": session.closed_at.isoformat() if session.closed_at else None,
        }
        await cosmos_client.upsert(document)
        session.user = user
        session.updated_at = datetime.fromisoformat(now)
        return session

    async def init(self) -> None:
        await cosmos_client.init()

    async def get_or_create_session_by_iga(self, user: UserContext) -> Session:
        primary_id = f"iga-{user.iga}"
        existing = await self.get_session(primary_id, load_messages=False)
        if existing and existing.status == "active":
            # Always refresh stale/dummy Cosmos snapshots when caller has a real profile.
            if user and not self._is_placeholder_user(user) and (
                self._is_placeholder_user(existing.user)
                or existing.user.model_dump() != user.model_dump()
            ):
                try:
                    existing = await self._persist_session_user(existing, user)
                except Exception as exc:
                    logger.warning(
                        "Failed to refresh session user for iga=%s: %s", user.iga, exc
                    )
                    existing.user = user
            elif self._is_placeholder_user(existing.user):
                # Existing snapshot is dummy and caller also incomplete — try SAP directly.
                resolved = self._resolve_live_user(user.iga)
                if resolved and not self._is_placeholder_user(resolved):
                    try:
                        existing = await self._persist_session_user(existing, resolved)
                    except Exception as exc:
                        logger.warning(
                            "Failed to hydrate session user for iga=%s: %s", user.iga, exc
                        )
                        existing.user = resolved
            return existing

        if existing and existing.status == "closed":
            session_id = f"iga-{user.iga}-{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        else:
            session_id = primary_id

        now = datetime.utcnow().isoformat()
        document = {
            "id": session_id,
            "iga": user.iga,
            "doc_type": DOC_SESSION,
            "user": user.model_dump(),
            "status": "active",
            "feedback": None,
            "created_at": now,
            "updated_at": now,
            "closed_at": None,
        }
        await cosmos_client.upsert(document)
        return Session(session_id=session_id, user=user)

    async def create_session(self, user: UserContext) -> Session:
        if user.iga:
            return await self.get_or_create_session_by_iga(user)

        session_id = f"{user.user_id}-{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        now = datetime.utcnow().isoformat()
        document = {
            "id": session_id,
            "iga": user.iga,
            "doc_type": DOC_SESSION,
            "user": user.model_dump(),
            "status": "active",
            "feedback": None,
            "created_at": now,
            "updated_at": now,
            "closed_at": None,
        }
        await cosmos_client.upsert(document)
        return Session(session_id=session_id, user=user)

    async def get_session(
        self,
        session_id: str,
        *,
        load_messages: bool = True,
        message_limit: int | None = None,
    ) -> Session | None:
        iga = iga_from_session_id(session_id)
        row: dict | None = None
        if iga:
            row = await cosmos_client.read(session_id, iga)
            if row and row.get("doc_type") != DOC_SESSION:
                row = None

        if row is None:
            rows = await cosmos_client.query(
                "SELECT * FROM c WHERE c.doc_type = @doc_type AND c.id = @session_id",
                [
                    {"name": "@doc_type", "value": DOC_SESSION},
                    {"name": "@session_id", "value": session_id},
                ],
                partition_key=iga,
            )
            if not rows:
                return None
            row = rows[0]

        limit = message_limit if message_limit is not None else settings.memory_short_term_limit
        messages = (
            await self._load_messages(session_id, row["iga"], limit)
            if load_messages
            else []
        )
        user = self._coerce_user_context(row)
        closed_at = datetime.fromisoformat(row["closed_at"]) if row.get("closed_at") else None
        session = Session(
            session_id=row["id"],
            user=user,
            messages=messages,
            status=row.get("status") or "active",
            feedback=row.get("feedback"),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            closed_at=closed_at,
        )
        # Heal dummy snapshots written by older code so later reads skip SAP re-fetch.
        if self._is_placeholder_user(row.get("user")) and not self._is_placeholder_user(user):
            try:
                session = await self._persist_session_user(session, user)
            except Exception as exc:
                logger.warning(
                    "Failed to persist healed user for session=%s: %s",
                    session_id,
                    exc,
                )
        return session

    async def close_session(self, session_id: str, iga: str) -> Session | None:
        session = await self.get_session(session_id)
        if not session or session.user.iga != iga:
            return None

        now = datetime.utcnow().isoformat()
        document = {
            "id": session_id,
            "iga": iga,
            "doc_type": DOC_SESSION,
            "user": session.user.model_dump(),
            "status": "closed",
            "feedback": session.feedback,
            "created_at": session.created_at.isoformat(),
            "updated_at": now,
            "closed_at": now,
        }
        await cosmos_client.upsert(document)
        return await self.get_session(session_id)

    async def save_feedback(self, session_id: str, iga: str, helpful: bool) -> Session | None:
        session = await self.get_session(session_id)
        if not session or session.user.iga != iga:
            return None

        feedback = "yes" if helpful else "no"
        now = datetime.utcnow().isoformat()
        document = {
            "id": session_id,
            "iga": iga,
            "doc_type": DOC_SESSION,
            "user": session.user.model_dump(),
            "status": session.status,
            "feedback": feedback,
            "created_at": session.created_at.isoformat(),
            "updated_at": now,
            "closed_at": session.closed_at.isoformat() if session.closed_at else None,
        }
        await cosmos_client.upsert(document)
        return await self.get_session(session_id)

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        agent: str | None = None,
    ) -> ChatMessage:
        message = ChatMessage(role=role, content=content, agent=agent)
        now = message.created_at.isoformat()

        session = await self.get_session(session_id)
        iga = session.user.iga if session else iga_from_session_id(session_id) or "unknown"

        document = {
            "id": f"msg-{uuid.uuid4()}",
            "iga": iga,
            "doc_type": DOC_MESSAGE,
            "session_id": session_id,
            "role": role,
            "content": content,
            "agent": agent,
            "created_at": now,
        }
        await cosmos_client.upsert(document)

        if session:
            session_doc = {
                "id": session_id,
                "iga": iga,
                "doc_type": DOC_SESSION,
                "user": session.user.model_dump(),
                "status": session.status,
                "feedback": session.feedback,
                "created_at": session.created_at.isoformat(),
                "updated_at": now,
                "closed_at": session.closed_at.isoformat() if session.closed_at else None,
            }
            await cosmos_client.upsert(session_doc)

        return message

    async def get_recent_messages(self, session_id: str, limit: int = 20) -> list[ChatMessage]:
        iga = iga_from_session_id(session_id)
        return await self._load_messages(session_id, iga, limit)

    async def _load_messages(
        self,
        session_id: str,
        iga: str | None = None,
        limit: int = 100,
    ) -> list[ChatMessage]:
        resolved_iga = iga or iga_from_session_id(session_id)
        rows = await cosmos_client.query(
            """
            SELECT c.role, c.content, c.agent, c.created_at
            FROM c
            WHERE c.doc_type = @doc_type AND c.session_id = @session_id
            ORDER BY c.created_at DESC
            OFFSET 0 LIMIT @limit
            """,
            [
                {"name": "@doc_type", "value": DOC_MESSAGE},
                {"name": "@session_id", "value": session_id},
                {"name": "@limit", "value": limit},
            ],
            partition_key=resolved_iga,
        )
        messages = [
            ChatMessage(
                role=row["role"],
                content=row["content"],
                agent=row.get("agent"),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in reversed(rows)
        ]
        return messages
