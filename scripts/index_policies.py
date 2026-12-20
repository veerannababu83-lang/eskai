#!/usr/bin/env python3
"""
Index HR policy chunks into Azure AI Search.

Usage (from backend/):
  python scripts/index_policies.py

Requires AZURE_SEARCH_* and AZURE_OPENAI_* env vars.
Creates the index if missing, then uploads embedded chunks from data/policy_documents.json.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.services.policy.index_service import index_all_policy_documents  # noqa: E402


async def main() -> None:
    if not settings.use_azure_search:
        sys.exit(1)
    if not settings.use_azure:
        sys.exit(1)

    count = await index_all_policy_documents()


if __name__ == "__main__":
    asyncio.run(main())
