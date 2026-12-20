"""Fetch policy PDFs from an Azure Blob Storage container and run the same
chunk → embed → index pipeline used for local uploads.

This module does not change any existing ingestion logic; it only sources the
PDF bytes from a blob container and hands them to `upload_policy_pdf`, which
performs the standard chunking, embedding, and Azure AI Search indexing.
"""

from __future__ import annotations

import asyncio
import json
import importlib
import logging
from fastapi import HTTPException
from app.config import DATA_DIR
from app.services.policy.policy_admin import upload_policy_pdf

logger = logging.getLogger(__name__)
BLOB_SYNC_STATE_FILE = DATA_DIR / "policies" / "blob_sync_state.json"


def get_container_client_with_default_cred(storage_url: str, container_name: str):
    """Return an Azure ContainerClient using the default Azure credential."""
    try:
        azure_blob_module = importlib.import_module("azure.storage.blob")
        azure_identity_module = importlib.import_module("azure.identity")
        BlobServiceClient = getattr(azure_blob_module, "BlobServiceClient")
        DefaultAzureCredential = getattr(azure_identity_module, "DefaultAzureCredential")
        credential = DefaultAzureCredential()
        client = BlobServiceClient(account_url=storage_url, credential=credential)
        return client.get_container_client(container_name)
    except ModuleNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="azure-storage-blob or azure-identity package is not installed",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to connect to storage: {exc}")


def _download_blob_bytes(container_client, blob_name: str) -> bytes:
    blob_client = container_client.get_blob_client(blob_name)
    if not blob_client.exists():
        raise FileNotFoundError(f"Blob not found: {blob_name}")
    return blob_client.download_blob().readall()



async def ingest_policy_from_blob(
    *,
    storage_url: str,
    container_name: str,
    blob_name: str,
    index_to_search: bool = True,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_openai_policy_embedding_deployment: str | None = None,
    azure_search_index: str | None = None,
) -> dict:
    """Download a single PDF blob and run the standard policy ingestion pipeline.

    The blob filename must match a policy rule in policy_rules.json (same
    constraint as local uploads). Returns the result dict from
    `upload_policy_pdf`.
    """
    container_client = get_container_client_with_default_cred(storage_url, container_name)
    file_bytes = await asyncio.to_thread(_download_blob_bytes, container_client, blob_name)

    original_filename = blob_name.split("/")[-1]
    result = await upload_policy_pdf(
        file_bytes=file_bytes,
        original_filename=original_filename,
        index_to_search=index_to_search,
        azure_search_endpoint=azure_search_endpoint,
        azure_search_api_key=azure_search_api_key,
        azure_openai_policy_embedding_deployment=azure_openai_policy_embedding_deployment,
        azure_search_index=azure_search_index,
    )
    result["source"] = "azure_blob"
    result["blob_name"] = blob_name
    logger.info("Ingested policy from blob %s (%s)", blob_name, container_name)
    return result
