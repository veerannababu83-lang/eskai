from __future__ import annotations

from copy import deepcopy

from app.services.cosmos.client import DOC_SESSION, CosmosDBClient


_SAMPLE_SCENARIO = {
    "name": "session_user",
    "document": {
        "id": "iga-12345",
        "iga": "12345",
        "doc_type": DOC_SESSION,
        "user": {
            "iga": "12345",
            "user_id": "u-12345",
            "name": "Asha Menon",
            "email": "asha.menon@example.com",
            "band": "L5",
            "location": "Bengaluru",
            "department": "Engineering",
        },
        "status": "active",
        "feedback": None,
        "created_at": "2026-08-17T10:00:00",
        "updated_at": "2026-08-17T10:00:00",
        "closed_at": None,
    },
    "sensitive_fields": ["user"],
}


def sample_scenario() -> dict[str, object]:
    return deepcopy(_SAMPLE_SCENARIO)


def assert_round_trip(name: str, original: dict, decrypted: dict, sensitive_fields: list[str]) -> None:
    for field in sensitive_fields:
        if decrypted.get(field) != original.get(field):
            raise AssertionError(f"{name}: field '{field}' did not round-trip correctly")

    for key, value in original.items():
        if key in sensitive_fields:
            continue
        if decrypted.get(key) != value:
            raise AssertionError(f"{name}: non-sensitive field '{key}' changed")


async def load_stored_document(client: CosmosDBClient, document: dict[str, object]) -> dict[str, object] | None:
    item_id = str(document["id"])
    iga = str(document["iga"])
    doc_type = str(document["doc_type"])

    read_back = await client.read(item_id, iga)
    if read_back is not None:
        return read_back

    rows = await client.query(
        "SELECT * FROM c WHERE c.doc_type = @doc_type AND c.id = @item_id",
        [
            {"name": "@doc_type", "value": doc_type},
            {"name": "@item_id", "value": item_id},
        ],
    )
    if rows:
        return rows[0]

    rows = await client.query(
        "SELECT * FROM c WHERE c.doc_type = @doc_type AND c.id = @item_id",
        [
            {"name": "@doc_type", "value": doc_type},
            {"name": "@item_id", "value": item_id},
        ],
        partition_key=iga,
    )
    return rows[0] if rows else None