import asyncio
import json
import uuid
from datetime import datetime

from app.config import settings
from app.models.schemas import MemoryContext, UserContext
from app.services.cosmos.client import DOC_EPISODIC, DOC_SEMANTIC, cosmos_client
from app.services.embedding_service import cosine_similarity, embedding_service
from app.services.policy.flow_timing import orchestrator_step
from app.services.sk_client import sk_client

MEMORY_EXTRACTOR_PROMPT = """You extract durable employee memory from HR chat turns.
Return ONLY valid JSON with this shape:
{
  "semantic_facts": ["short factual statements about the employee worth remembering long-term"],
  "episodic_summary": "one sentence summary of what happened in this interaction"
}

Rules:
- semantic_facts: 0-3 items max. Only stable facts (leave balance, preferences, submitted requests, manager name, etc.)
- Skip greetings, confirmations, and transient status updates
- episodic_summary: capture the event (what the user asked/did and the outcome)
- If nothing worth remembering, return empty semantic_facts and empty episodic_summary
"""


class MemoryService:
    """Short-term, semantic, and episodic memory backed by Cosmos DB."""

    async def init(self) -> None:
        if settings.use_cosmos:
            await cosmos_client.init()

    async def build_context(
        self,
        user: UserContext,
        message: str,
        short_term_history: list[dict[str, str]] | None = None,
    ) -> MemoryContext:
        short_term = (short_term_history or [])[-settings.memory_short_term_limit :]
        if not settings.use_cosmos:
            return MemoryContext(short_term=short_term)

        with orchestrator_step("memory_embed"):
            query_vector = await embedding_service.embed(message)

        with orchestrator_step("memory_cosmos_search"):
            semantic_facts, episodic_events = await asyncio.gather(
                self._search_semantic(user.iga, query_vector),
                self._search_episodic(user.iga, query_vector),
            )

        return MemoryContext(
            short_term=short_term,
            semantic_facts=semantic_facts,
            episodic_events=episodic_events,
        )

    async def persist_turn(
        self,
        user: UserContext,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if not settings.use_cosmos or not assistant_message.strip():
            return

        extracted = await self._extract_memories(user, user_message, assistant_message)
        now = datetime.utcnow().isoformat()

        for fact in extracted.get("semantic_facts", []):
            if not fact:
                continue
            embedding = await embedding_service.embed(fact)
            await cosmos_client.upsert(
                {
                    "id": f"sem-{uuid.uuid4()}",
                    "iga": user.iga,
                    "doc_type": DOC_SEMANTIC,
                    "fact": fact,
                    "category": "general",
                    "source_session_id": session_id,
                    "embedding": embedding,
                    "created_at": now,
                    "updated_at": now,
                }
            )

        summary = extracted.get("episodic_summary", "").strip()
        if summary:
            episode_text = f"{user_message}\n{assistant_message}"
            embedding = await embedding_service.embed(episode_text)
            await cosmos_client.upsert(
                {
                    "id": f"epi-{uuid.uuid4()}",
                    "iga": user.iga,
                    "doc_type": DOC_EPISODIC,
                    "summary": summary,
                    "session_id": session_id,
                    "user_message": user_message[:500],
                    "assistant_message": assistant_message[:1000],
                    "embedding": embedding,
                    "created_at": now,
                }
            )

    async def _extract_memories(
        self,
        user: UserContext,
        user_message: str,
        assistant_message: str,
    ) -> dict:
        payload = (
            f"Employee: {user.name} (IGA {user.iga})\n"
            f"User: {user_message}\n"
            f"Assistant: {assistant_message}"
        )
        raw = await sk_client.complete(
            MEMORY_EXTRACTOR_PROMPT,
            payload,
            temperature=1,
            mock_fn="memory",
        )
        return self._parse_extraction(raw)

    def _parse_extraction(self, raw: str) -> dict:
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            facts = data.get("semantic_facts") or []
            if isinstance(facts, str):
                facts = [facts]
            return {
                "semantic_facts": [str(item).strip() for item in facts if str(item).strip()],
                "episodic_summary": str(data.get("episodic_summary", "")).strip(),
            }
        except (json.JSONDecodeError, TypeError, ValueError):
            return {"semantic_facts": [], "episodic_summary": ""}

    async def _search_semantic(self, iga: str, query_vector: list[float]) -> list[str]:
        return await self._similarity_search(iga, query_vector, DOC_SEMANTIC, "fact")

    async def _search_episodic(self, iga: str, query_vector: list[float]) -> list[str]:
        return await self._similarity_search(iga, query_vector, DOC_EPISODIC, "summary")

    async def _similarity_search(
        self,
        iga: str,
        query_vector: list[float],
        doc_type: str,
        text_field: str,
    ) -> list[str]:
        result_limit = (
            settings.memory_semantic_limit
            if doc_type == DOC_SEMANTIC
            else settings.memory_episodic_limit
        )
        candidate_limit = max(settings.memory_search_candidate_limit, result_limit)
        rows = await cosmos_client.query(
            f"SELECT TOP {candidate_limit} c.{text_field}, c.embedding "
            f"FROM c WHERE c.doc_type = @doc_type AND c.iga = @iga "
            f"ORDER BY c.created_at DESC",
            [
                {"name": "@doc_type", "value": doc_type},
                {"name": "@iga", "value": iga},
            ],
            partition_key=iga,
        )
        scored: list[tuple[float, str]] = []
        for row in rows:
            embedding = row.get("embedding") or []
            text = row.get(text_field)
            if not text or not embedding:
                continue
            scored.append((cosine_similarity(query_vector, embedding), text))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in scored[:result_limit]]


memory_service = MemoryService()
