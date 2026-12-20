import hashlib
import math

from app.config import settings
from app.kernel.factory import get_v1_client

POLICY_EMBEDDING_DIMENSIONS = settings.policy_embedding_dimensions
EMBED_BATCH_SIZE = 16


def build_policy_embedding_text(*, policy_title: str, section: str, content: str) -> str:
    title = (policy_title or "").strip()
    sec = (section or "").strip()
    body = (content or "").strip()

    parts: list[str] = []
    if title:
        parts.append(f"Policy: {title}")
    if sec:
        parts.append(f"Section: {sec}")
    if body:
        parts.append(body)

    return "\n".join(parts) or " "


async def embed_policy_text(text: str, *, deployment: str | None = None) -> list[float]:
    vectors = await embed_policy_texts([text], deployment=deployment)
    return vectors[0]


async def embed_policy_texts(
    texts: list[str],
    *,
    batch_size: int = EMBED_BATCH_SIZE,
    deployment: str | None = None,
) -> list[list[float]]:
    if not texts:
        return []

    results: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        cleaned = [text.strip() or " " for text in batch]
        embedded = await _embed_batch(cleaned, deployment=deployment)
        results.extend(embedded)
    return results


async def _embed_batch(texts: list[str], *, deployment: str | None = None) -> list[list[float]]:
    if settings.use_azure:
        try:
            vectors = await _azure_embed_batch(texts, deployment=deployment)
            if vectors and len(vectors) == len(texts):
                return vectors
        except Exception:
            pass
    return [_mock_embed(text) for text in texts]


async def _azure_embed_batch(
    texts: list[str],
    *,
    deployment: str | None = None,
) -> list[list[float]] | None:
    client = get_v1_client()
    if not client:
        return None

    response = await client.embeddings.create(
        model=deployment or settings.azure_openai_policy_embedding_deployment,
        input=texts,
        dimensions=settings.policy_embedding_dimensions,
    )
    if not response.data:
        return None
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


async def _azure_embed(text: str) -> list[float] | None:
    vectors = await _azure_embed_batch([text])
    return vectors[0] if vectors else None


def _mock_embed(text: str) -> list[float]:
    seed = hashlib.sha256(f"policy:{text}".encode()).digest()
    values: list[float] = []
    for index in range(POLICY_EMBEDDING_DIMENSIONS):
        byte = seed[index % len(seed)]
        values.append((byte / 127.5) - 1.0)
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        return values
    return [v / norm for v in values]
