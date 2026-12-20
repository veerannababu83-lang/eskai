import hashlib
import math
from typing import Iterable

from app.config import settings
from app.kernel.factory import get_v1_client

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small


class EmbeddingService:
    async def embed(self, text: str) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            return [0.0] * EMBEDDING_DIMENSIONS

        if settings.use_azure:
            vector = await self._azure_embed(cleaned)
            if vector:
                return vector

        return self._mock_embed(cleaned)

    async def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]

    async def _azure_embed(self, text: str) -> list[float] | None:
        client = get_v1_client()
        if not client:
            return None

        response = await client.embeddings.create(
            model=settings.azure_openai_embedding_deployment,
            input=text,
        )
        if not response.data:
            return None
        return response.data[0].embedding

    def _mock_embed(self, text: str) -> list[float]:
        """Deterministic pseudo-embedding for local dev without Azure embeddings."""
        seed = hashlib.sha256(text.encode()).digest()
        values: list[float] = []
        for index in range(EMBEDDING_DIMENSIONS):
            byte = seed[index % len(seed)]
            values.append((byte / 127.5) - 1.0)
        return _normalize(values)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        return values
    return [v / norm for v in values]


embedding_service = EmbeddingService()
