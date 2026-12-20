import uuid
from datetime import datetime
from typing import Any

from app.config import settings
from app.services.cosmos.client import DOC_ANALYTICS, cosmos_client


class AnalyticsService:
    """Logs chat and session events to the shared Cosmos container."""

    async def init(self) -> None:
        if settings.use_cosmos:
            await cosmos_client.init()

    async def log_event(
        self,
        *,
        iga: str,
        event_type: str,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not settings.use_cosmos:
            return

        await cosmos_client.upsert(
            {
                "id": f"evt-{uuid.uuid4()}",
                "iga": iga,
                "doc_type": DOC_ANALYTICS,
                "event_type": event_type,
                "session_id": session_id,
                "metadata": metadata or {},
                "created_at": datetime.utcnow().isoformat(),
            }
        )

    async def get_summary(self, iga: str, limit: int = 50) -> dict[str, Any]:
        if not settings.use_cosmos:
            return {"iga": iga, "events": [], "totals": {}}

        rows = await cosmos_client.query(
            """
            SELECT c.event_type, c.metadata, c.created_at, c.session_id
            FROM c
            WHERE c.doc_type = @doc_type AND c.iga = @iga
            ORDER BY c.created_at DESC
            OFFSET 0 LIMIT @limit
            """,
            [
                {"name": "@doc_type", "value": DOC_ANALYTICS},
                {"name": "@iga", "value": iga},
                {"name": "@limit", "value": limit},
            ],
            partition_key=iga,
        )

        totals: dict[str, int] = {}
        for row in rows:
            event_type = row.get("event_type", "unknown")
            totals[event_type] = totals.get(event_type, 0) + 1

        return {"iga": iga, "events": rows, "totals": totals}


analytics_service = AnalyticsService()
