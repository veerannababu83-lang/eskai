from __future__ import annotations

import json
import logging

from app.config import DATA_DIR, settings
from app.services.policy.embeddings import build_policy_embedding_text, embed_policy_texts

logger = logging.getLogger(__name__)
UPLOAD_BATCH_SIZE = 50

POLICY_INDEX_FIELDS = frozenset(
    {"chunk_id", "policy_id", "policy_title", "section", "content", "content_vector"}
)


def _has_search_connection(
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
) -> bool:
    return bool((azure_search_endpoint or settings.azure_search_endpoint).strip()) and bool(
        (azure_search_api_key or settings.azure_search_api_key).strip()
    )


def _search_credential(api_key: str | None = None):
    from azure.core.credentials import AzureKeyCredential

    return AzureKeyCredential(api_key or settings.azure_search_api_key)


def _index_client(*, azure_search_endpoint: str | None = None, azure_search_api_key: str | None = None):
    from azure.search.documents.indexes import SearchIndexClient

    return SearchIndexClient(
        endpoint=(azure_search_endpoint or settings.azure_search_endpoint).rstrip("/"),
        credential=_search_credential(azure_search_api_key),
        api_version=settings.azure_search_api_version,
    )


def _documents_client(
    *,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_search_index: str | None = None,
):
    from azure.search.documents import SearchClient

    return SearchClient(
        endpoint=(azure_search_endpoint or settings.azure_search_endpoint).rstrip("/"),
        index_name=azure_search_index or settings.azure_search_index,
        credential=_search_credential(azure_search_api_key),
        api_version=settings.azure_search_api_version,
    )


def _escape_odata_string(value: str) -> str:
    return value.replace("'", "''")


def _get_existing_policy_chunk_ids(search_client, policy_ids: set[str]) -> dict[str, set[str]]:
    existing: dict[str, set[str]] = {}
    for policy_id in policy_ids:
        escaped_policy_id = _escape_odata_string(policy_id)
        results = search_client.search(
            search_text="*",
            filter=f"policy_id eq '{escaped_policy_id}'",
            select=["chunk_id"],
        )
        existing[policy_id] = {doc["chunk_id"] for doc in results}
    return existing


def _delete_chunks(search_client, chunk_ids: set[str]) -> int:
    if not chunk_ids:
        return 0

    delete_result = search_client.delete_documents(
        documents=[{"chunk_id": chunk_id} for chunk_id in sorted(chunk_ids)]
    )
    failed = [item for item in delete_result if not item.succeeded]
    if failed:
        message = failed[0].error_message or "Unknown delete error"
        raise RuntimeError(f"Azure AI Search delete failed: {message}")
    return len(chunk_ids)


def _index_schema(dimensions: int, *, index_name: str | None = None):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    return SearchIndex(
        name=index_name or settings.azure_search_index,
        fields=[
            SimpleField(name="chunk_id", type=SearchFieldDataType.String, key=True),
            SimpleField(
                name="policy_id",
                type=SearchFieldDataType.String,
                filterable=True,
                facetable=True,
            ),
            SearchableField(name="policy_title", type=SearchFieldDataType.String),
            SearchableField(name="section", type=SearchFieldDataType.String),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SearchField(
                name="content_vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=dimensions,
                vector_search_profile_name="policy-vector-profile",
            ),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="policy-hnsw")],
            profiles=[
                VectorSearchProfile(
                    name="policy-vector-profile",
                    algorithm_configuration_name="policy-hnsw",
                )
            ],
        ),
    )


def _index_has_policy_schema(index) -> bool:
    fields = {field.name: field for field in index.fields}
    if set(fields) != POLICY_INDEX_FIELDS:
        return False
    chunk_id = fields.get("chunk_id")
    content_vector = fields.get("content_vector")
    return bool(getattr(chunk_id, "key", False)) and bool(getattr(content_vector, "searchable", False))


def create_policy_index(
    *,
    recreate: bool = False,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_search_index: str | None = None,
) -> str:
    """
    Create (or recreate) the Azure AI Search index with the HR policy schema.
    Returns a short status message.
    """
    if not _has_search_connection(azure_search_endpoint, azure_search_api_key):
        raise RuntimeError("Configure AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY in .env")

    from azure.core.exceptions import ResourceNotFoundError

    index_client = _index_client(
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
    )
    index_name = azure_search_index or settings.azure_search_index
    schema = _index_schema(settings.policy_embedding_dimensions, index_name=index_name)

    if not recreate:
        try:
            existing = index_client.get_index(index_name)
            if _index_has_policy_schema(existing):
                return f"Index '{index_name}' already exists with the correct schema"
            logger.warning("Index '%s' schema mismatch — recreating", index_name)
            recreate = True
        except ResourceNotFoundError:
            recreate = True

    if recreate:
        try:
            index_client.delete_index(index_name)
            logger.info("Deleted index '%s'", index_name)
        except ResourceNotFoundError:
            pass

    index_client.create_index(schema)
    logger.info(
        "Created index '%s' (api-version=%s, vector_dims=%s)",
        index_name,
        settings.azure_search_api_version,
        settings.policy_embedding_dimensions,
    )
    return f"Created index '{index_name}' with policy RAG schema"


async def ensure_policy_index(
    *,
    recreate: bool = False,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_search_index: str | None = None,
) -> None:
    if not _has_search_connection(azure_search_endpoint, azure_search_api_key):
        return
    create_policy_index(
        recreate=recreate,
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_search_index=azure_search_index,
    )


async def index_policy_chunks(
    chunks: list[dict],
    *,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_openai_policy_embedding_deployment: str | None = None,
    azure_search_index: str | None = None,
) -> int:
    """Embed and upload chunks to Azure AI Search. Returns count uploaded."""
    if not chunks or not settings.use_azure:
        return 0

    if not _has_search_connection(azure_search_endpoint, azure_search_api_key):
        return 0

    create_policy_index(
        recreate=False,
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_search_index=azure_search_index,
    )

    search_client = _documents_client(
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_search_index=azure_search_index,
    )
    policy_ids = {chunk["policy_id"] for chunk in chunks if chunk.get("policy_id")}
    existing_chunk_ids = _get_existing_policy_chunk_ids(search_client, policy_ids) if policy_ids else {}

    batch: list[dict] = []
    vectors = await embed_policy_texts(
        [
            build_policy_embedding_text(
                policy_title=chunk.get("policy_title", ""),
                section=chunk.get("section", ""),
                content=chunk.get("content", ""),
            )
            for chunk in chunks
        ],
        deployment=azure_openai_policy_embedding_deployment,
    )
    if len(vectors) != len(chunks):
        raise RuntimeError("Failed to embed all policy chunks for indexing")

    for chunk, vector in zip(chunks, vectors, strict=True):
        batch.append(
            {
                "chunk_id": chunk["chunk_id"],
                "policy_id": chunk["policy_id"],
                "policy_title": chunk["policy_title"],
                "section": chunk["section"],
                "content": chunk["content"],
                "content_vector": vector,
            }
        )

    for i in range(0, len(batch), UPLOAD_BATCH_SIZE):
        result = search_client.upload_documents(documents=batch[i : i + UPLOAD_BATCH_SIZE])
        failed = [item for item in result if not item.succeeded]
        if failed:
            message = failed[0].error_message or "Unknown upload error"
            raise RuntimeError(f"Azure AI Search upload failed: {message}")

    stale_chunk_ids: set[str] = set()
    uploaded_chunk_ids = {chunk["chunk_id"] for chunk in batch}
    for policy_id, chunk_ids in existing_chunk_ids.items():
        stale_chunk_ids.update(chunk_ids - {chunk_id for chunk_id in uploaded_chunk_ids if chunk_id.startswith(f"{policy_id}-")})

    deleted_count = _delete_chunks(search_client, stale_chunk_ids)
    if deleted_count:
        logger.info(
            "Deleted %s stale chunks after reindexing for policy ids %s",
            deleted_count,
            sorted(policy_ids),
        )

    logger.info("Uploaded %s chunks to index %s", len(batch), settings.azure_search_index)
    return len(batch)


async def index_all_policy_documents() -> int:
    documents_path = DATA_DIR / "policy_documents.json"
    if not documents_path.exists():
        return 0
    chunks = json.loads(documents_path.read_text(encoding="utf-8")).get("chunks", [])
    return await index_policy_chunks(chunks)


async def delete_policy_chunks(
    policy_id: str,
    *,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_search_index: str | None = None,
) -> str:
    """Delete all chunks for a given policy_id from the Azure AI Search index."""
    if not settings.use_azure:
        raise RuntimeError("Policy delete is unavailable in the current environment")

    if not _has_search_connection(azure_search_endpoint, azure_search_api_key):
        raise RuntimeError("Configure AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY in .env")

    search_client = _documents_client(
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_search_index=azure_search_index,
    )
    existing_chunk_ids = _get_existing_policy_chunk_ids(search_client, {policy_id})
    stale_chunk_ids = existing_chunk_ids.get(policy_id, set())
    deleted_count = _delete_chunks(search_client, stale_chunk_ids)
    if deleted_count:
        message = (
            f"Deleted {deleted_count} chunks for policy id '{policy_id}' "
            f"from index '{azure_search_index or settings.azure_search_index}'"
        )
    else:
        message = (
            f"No chunks found for policy id '{policy_id}' in index '{azure_search_index or settings.azure_search_index}'"
        )

    logger.info(message)
    return message

async def list_indexed_policies(
    *,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_search_index: str | None = None,
) -> list[dict[str, str]]:
    """Return indexed policies with their policy_id and policy_title."""
    if not _has_search_connection(azure_search_endpoint, azure_search_api_key):
        return []

    search_client = _documents_client(
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_search_index=azure_search_index,
    )
    results = search_client.search(
        search_text="*",
        select=["policy_id", "policy_title"],
        filter="policy_id ne ''",
    )
    policies: dict[str, str] = {}
    for doc in results:
        policy_id = doc.get("policy_id")
        if not policy_id:
            continue
        policies.setdefault(policy_id, doc.get("policy_title", ""))

    return [
        {"policy_id": policy_id, "policy_title": policy_title}
        for policy_id, policy_title in sorted(policies.items())
    ]