from __future__ import annotations
 
import asyncio
from typing import Any
 
from app.config import settings
 
 
def _normalize_search_endpoint(endpoint: str) -> str:
    value = endpoint.strip()
    if not value:
        raise ValueError("azure_search_endpoint is required")
    return value.rstrip("/")
 
 
def _retrieve_policy_chunks_blocking(
    *,
    azure_search_endpoint: str,
    azure_search_api_key: str,
    azure_search_index: str,
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
 
    client = SearchClient(
        endpoint=_normalize_search_endpoint(azure_search_endpoint),
        index_name=azure_search_index.strip(),
        credential=AzureKeyCredential(azure_search_api_key.strip()),
        api_version=settings.azure_search_api_version,
    )
 
    results = client.search(
        search_text=query.strip(),
        top=top_k,
        select=["chunk_id", "policy_id", "policy_title", "section", "content"],
    )
    results = list(results)
    chunks: list[dict[str, Any]] = []
    for doc in results:
        chunks.append(
            {
                "chunk_id": doc.get("chunk_id", ""),
                "policy_id": doc.get("policy_id", ""),
                "policy_title": doc.get("policy_title", ""),
                "section": doc.get("section", ""),
                "content": doc.get("content", ""),
                "score": float(doc.get("@search.score", 0.0)),
            }
        )
    return chunks
 
 
async def retrieve_policy_chunks(
    *,
    azure_search_endpoint: str,
    azure_search_api_key: str,
    azure_search_index: str,
    query: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve policy chunks from Azure AI Search for a query."""
    if not query or not query.strip():
        raise ValueError("query is required")
    if not azure_search_api_key or not azure_search_api_key.strip():
        raise ValueError("azure_search_api_key is required")
    if not azure_search_index or not azure_search_index.strip():
        raise ValueError("azure_search_index is required")
 
    limit = top_k or settings.policy_rag_top_k
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: _retrieve_policy_chunks_blocking(
            azure_search_endpoint=azure_search_endpoint,
            azure_search_api_key=azure_search_api_key,
            azure_search_index=azure_search_index,
            query=query,
            top_k=limit,
        ),
    )