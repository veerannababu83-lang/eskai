import asyncio
from typing import Any

from azure.cosmos import CosmosClient, PartitionKey, exceptions

from app.config import settings
from copy import deepcopy
from app.services.crypto.decryption import aes256_decrypt_json
from app.services.crypto.encryption import aes256_encrypt_json

# Single container for free tier — one shared RU/s pool, no per-container throughput.
HR_DATA_CONTAINER = "hr_data"

DOC_SESSION = "session"
DOC_MESSAGE = "message"
DOC_SEMANTIC = "semantic"
DOC_EPISODIC = "episodic"
DOC_ANALYTICS = "analytics"

_ENCRYPTED_FIELDS_BY_DOC_TYPE: dict[str, tuple[str, ...]] = {
    DOC_SESSION: ("user",),
    DOC_MESSAGE: ("content",),
    DOC_SEMANTIC: ("fact",),
    DOC_EPISODIC: ("summary", "user_message", "assistant_message"),
    DOC_ANALYTICS: ("metadata",),
}

_ENCRYPTED_PAYLOAD_REQUIRED_KEYS = {"algorithm", "encrypted", "nonce", "tag"}


def iga_from_session_id(session_id: str) -> str | None:
    """Extract IGA from session ids like iga-43612 or iga-43612-20250607..."""
    if not session_id.startswith("iga-"):
        return None
    parts = session_id.split("-")
    if len(parts) >= 2 and parts[1].isdigit():
        return parts[1]
    return None


class CosmosDBClient:
    """Azure Cosmos DB client — free-tier friendly (1 DB, 1 container, shared RU/s)."""

    def __init__(self) -> None:
        self._client: CosmosClient | None = None
        self._database = None
        self._container = None
        self._initialized = False

    @property
    def is_configured(self) -> bool:
        return settings.use_cosmos

    @property
    def container_name(self) -> str:
        return settings.cosmos_container

    async def init(self) -> None:
        if self._initialized or not self.is_configured:
            return

        def _connect() -> None:
            self._client = CosmosClient(
                settings.cosmos_endpoint,
                settings.cosmos_key,
            )
            # Free tier: one database, shared throughput (max 1000 RU/s per account).
            self._database = self._client.create_database_if_not_exists(
                id=settings.cosmos_database,
                offer_throughput=settings.cosmos_throughput_resolved,
            )
            self._container = self._database.create_container_if_not_exists(
                id=settings.cosmos_container,
                partition_key=PartitionKey(path="/iga"),
            )

        await asyncio.to_thread(_connect)
        self._initialized = True

    def _require_container(self):
        if not self._initialized or self._container is None:
            raise RuntimeError("Cosmos DB not initialized")
        return self._container

    def _encrypt_document(self, document: dict[str, Any]) -> dict[str, Any]:
        # if not settings.RSA_PUBLIC_KEY:
        #     return document

        doc_type = document.get("doc_type")
        fields = _ENCRYPTED_FIELDS_BY_DOC_TYPE.get(doc_type, ())
        if not fields:
            return document

        encrypted_document = deepcopy(document)
        for field in fields:
            value = encrypted_document.get(field)
            if value is None:
                continue
            encrypted_document[field] = aes256_encrypt_json({"value": value})
        return encrypted_document

    def _decrypt_document(self, document: dict[str, Any]) -> dict[str, Any]:
        # if not settings.RSA_PRIVATE_KEY:
        #     return document

        doc_type = document.get("doc_type")
        fields = _ENCRYPTED_FIELDS_BY_DOC_TYPE.get(doc_type, ())
        if not fields:
            return document
        decrypted_document = deepcopy(document)
        for field in fields:
            value = decrypted_document.get(field)
            if not isinstance(value, dict):
                continue
            if not _ENCRYPTED_PAYLOAD_REQUIRED_KEYS.issubset(value):
                continue
            try:
                decrypted_value = aes256_decrypt_json(value)
            except (KeyError, ValueError, TypeError) as exc:
                continue
            decrypted_document[field] = decrypted_value.get("value")
        return decrypted_document

    async def upsert(self, document: dict[str, Any]) -> dict[str, Any]:
        container = self._require_container()

        def _upsert() -> dict[str, Any]:
            # return self._decrypt_document(container.upsert_item(self._encrypt_document(document)))
            return container.upsert_item(document)

        return await asyncio.to_thread(_upsert)

    async def read(self, item_id: str, partition_key: str) -> dict[str, Any] | None:
        container = self._require_container()

        def _read() -> dict[str, Any] | None:
            try:
                row = container.read_item(item=item_id, partition_key=partition_key)
            except exceptions.CosmosResourceNotFoundError:
                rows = list(
                    container.query_items(
                        query="SELECT * FROM c WHERE c.id = @item_id OFFSET 0 LIMIT 1",
                        parameters=[{"name": "@item_id", "value": item_id}],
                        enable_cross_partition_query=True,
                    )
                )
                # return self._decrypt_document(rows[0]) if rows else None
                return rows[0] if rows else None

            return row

        return await asyncio.to_thread(_read)

    async def query(
        self,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        *,
        partition_key: str | None = None,
    ) -> list[dict[str, Any]]:
        container = self._require_container()

        def _query() -> list[dict[str, Any]]:
            kwargs: dict[str, Any] = {
                "query": query,
                "parameters": parameters or [],
                "enable_cross_partition_query": partition_key is None,
            }
            if partition_key is not None:
                kwargs["partition_key"] = partition_key
            # return [self._decrypt_document(row) for row in container.query_items(**kwargs)]
            return [row for row in container.query_items(**kwargs)]
        

        return await asyncio.to_thread(_query)

    async def delete(self, item_id: str, partition_key: str) -> None:
        container = self._require_container()

        def _delete() -> None:
            container.delete_item(item=item_id, partition_key=partition_key)

        await asyncio.to_thread(_delete)


cosmos_client = CosmosDBClient()
