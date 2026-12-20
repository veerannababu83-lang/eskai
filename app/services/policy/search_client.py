from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from app.config import DATA_DIR, settings
from app.services.embedding_service import cosine_similarity
from app.services.policy.embeddings import build_policy_embedding_text, embed_policy_text

DOCUMENTS_FILE = DATA_DIR / "policy_documents.json"
logger = logging.getLogger(__name__)

_SEARCH_CACHE: dict[tuple[str, tuple[str, ...], int, str], tuple[tuple["PolicyChunk", ...], float]] = {}


@lru_cache(maxsize=1)
def _azure_search_client():
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    return SearchClient(
        endpoint=settings.azure_search_endpoint.rstrip("/"),
        index_name=settings.azure_search_index,
        credential=AzureKeyCredential(settings.azure_search_api_key),
        api_version=settings.azure_search_api_version,
    )


def _azure_search_blocking(
    query: str,
    filter_expr: str,
    vector: list[float],
    top_k: int,
) -> list["PolicyChunk"]:
    from azure.search.documents.models import VectorizedQuery

    client = _azure_search_client()
    vector_query = VectorizedQuery(
        vector=vector,
        k_nearest_neighbors=max(top_k * 3, 10),
        fields="content_vector",
    )
    chunks: list[PolicyChunk] = []
    results = client.search(
        search_text=query,
        vector_queries=[vector_query],
        filter=filter_expr,
        top=top_k,
        select=["chunk_id", "policy_id", "policy_title", "section", "content"],
    )
    for doc in results:
        chunks.append(
            PolicyChunk(
                chunk_id=doc["chunk_id"],
                policy_id=doc["policy_id"],
                policy_title=doc["policy_title"],
                section=doc["section"],
                content=doc["content"],
                score=float(doc.get("@search.score", 0.0)),
            )
        )
    return chunks


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    policy_id: str
    policy_title: str
    section: str
    content: str
    score: float = 0.0


def clear_policy_chunks_cache() -> None:
    _load_chunks.cache_clear()


@lru_cache(maxsize=1)
def _load_chunks() -> tuple[PolicyChunk, ...]:
    data = json.loads(DOCUMENTS_FILE.read_text(encoding="utf-8"))
    return tuple(
        PolicyChunk(
            chunk_id=item["chunk_id"],
            policy_id=item["policy_id"],
            policy_title=item["policy_title"],
            section=item["section"],
            content=item["content"],
        )
        for item in data.get("chunks", [])
    )


def _keyword_score(query: str, chunk: PolicyChunk) -> float:
    tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}
    if not tokens:
        return 0.0
    haystack = f"{chunk.policy_title} {chunk.section} {chunk.content}".lower()
    hits = sum(1 for token in tokens if token in haystack)
    return hits / len(tokens)


class PolicySearchClient:
    @staticmethod
    def _cache_key(query: str, policy_ids: list[str], top_k: int) -> tuple[str, tuple[str, ...], int, str]:
        backend = "azure" if settings.use_azure_search else "local"
        return (query.strip().lower(), tuple(sorted(set(policy_ids))), top_k, backend)

    @staticmethod
    def _cache_get(key: tuple[str, tuple[str, ...], int, str]) -> list["PolicyChunk"] | None:
        ttl = max(settings.policy_search_cache_ttl_seconds, 0)
        if ttl <= 0:
            return None

        cached = _SEARCH_CACHE.get(key)
        if not cached:
            return None

        value, expires_at = cached
        if time.monotonic() >= expires_at:
            _SEARCH_CACHE.pop(key, None)
            return None

        return list(value)

    @staticmethod
    def _cache_set(key: tuple[str, tuple[str, ...], int, str], chunks: list["PolicyChunk"]) -> None:
        ttl = max(settings.policy_search_cache_ttl_seconds, 0)
        if ttl <= 0:
            return

        _SEARCH_CACHE[key] = (tuple(chunks), time.monotonic() + ttl)

    async def search_authorized(
        self,
        query: str,
        policy_ids: list[str],
        *,
        top_k: int | None = None,
    ) -> list[PolicyChunk]:
        limit = top_k or settings.policy_rag_top_k
        if not policy_ids:
            return []

        key = self._cache_key(query, policy_ids, limit)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        if settings.use_azure_search:
            results = await self._azure_search(query, policy_ids, limit)
            resolved = results if results is not None else []
            self._cache_set(key, resolved)
            return resolved

        resolved = await self._local_search(query, policy_ids, limit)
        self._cache_set(key, resolved)
        return resolved

    async def _azure_search(
        self,
        query: str,
        policy_ids: list[str],
        top_k: int,
    ) -> list[PolicyChunk] | None:
        try:
            from app.services.policy.rbac import build_search_filter
            from app.services.policy.flow_timing import policy_step

            with policy_step("search_embed"):
                vector = await embed_policy_text(query)
            filter_expr = build_search_filter(policy_ids)
            loop = asyncio.get_running_loop()
            with policy_step("search_azure_query"):
                chunks = await loop.run_in_executor(
                    None,
                    _azure_search_blocking,
                    query,
                    filter_expr,
                    vector,
                    top_k,
                )
            return chunks
        except Exception:
            logger.exception("Azure AI Search query failed for index %s", settings.azure_search_index)
            return None

    async def _local_search(
        self,
        query: str,
        policy_ids: list[str],
        top_k: int,
    ) -> list[PolicyChunk]:
        allowed = set(policy_ids)
        candidates = [c for c in _load_chunks() if c.policy_id in allowed]
        if not candidates:
            return []

        query_vector = await embed_policy_text(query)
        scored: list[PolicyChunk] = []
        for chunk in candidates:
            chunk_vector = await embed_policy_text(
                build_policy_embedding_text(
                    policy_title=chunk.policy_title,
                    section=chunk.section,
                    content=chunk.content,
                )
            )
            vector_score = cosine_similarity(query_vector, chunk_vector)
            keyword_score = _keyword_score(query, chunk)
            hybrid = (0.65 * vector_score) + (0.35 * keyword_score)
            scored.append(
                PolicyChunk(
                    chunk_id=chunk.chunk_id,
                    policy_id=chunk.policy_id,
                    policy_title=chunk.policy_title,
                    section=chunk.section,
                    content=chunk.content,
                    score=hybrid,
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return [c for c in scored[:top_k] if c.score > 0.05]


policy_search_client = PolicySearchClient()
