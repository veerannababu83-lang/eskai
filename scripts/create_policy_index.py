#!/usr/bin/env python3
"""
Create or recreate the HR policy Azure AI Search index.

Usage (from backend/):
  python scripts/create_policy_index.py
  python scripts/create_policy_index.py --recreate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.services.policy.index_service import create_policy_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Azure AI Search policy index")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the index even if it already exists",
    )
    args = parser.parse_args()

    if not settings.use_azure_search:
       
        sys.exit(1)

    message = create_policy_index(recreate=args.recreate)

if __name__ == "__main__":
    main()
