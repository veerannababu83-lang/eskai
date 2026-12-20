#!/usr/bin/env python3

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from pprint import pprint

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.services.cosmos.client import (
    CosmosDBClient,
)

from cosmos_encryption_shared import (
    assert_round_trip,
    load_stored_document,
    sample_scenario,
)


def main() -> None:
    client = CosmosDBClient()

    async def _run() -> None:
        if not client.is_configured:
            raise RuntimeError(
                "Cosmos DB is not configured. Set COSMOS_ENDPOINT and COSMOS_KEY before running this script."
            )

        await client.init()

        scenario = sample_scenario()
        name = str(scenario["name"])
        original = scenario["document"]
        sensitive_fields = list(scenario["sensitive_fields"])

        await client.upsert(original)

        read_back = await load_stored_document(client, original)

        if read_back is None:
            raise AssertionError(f"{name}: document was not found in Cosmos DB")

        assert_round_trip(name, original, read_back, sensitive_fields)

    asyncio.run(_run())


if __name__ == "__main__":
    main()