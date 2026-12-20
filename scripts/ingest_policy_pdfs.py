#!/usr/bin/env python3
"""
Extract text from policy PDFs and write chunks to data/policy_documents.json.

Steps:
  1. Put PDF files in backend/data/policies/pdf/
  2. Register each file in backend/data/policies/manifest.json
  3. Add RBAC rule in backend/data/policy_rules.json (if new policy)
  4. Run:  python scripts/ingest_policy_pdfs.py
  5. Run:  python scripts/index_policies.py   (upload to Azure AI Search)

Usage (from backend/):
  python scripts/ingest_policy_pdfs.py
  python scripts/ingest_policy_pdfs.py --chunk-size 800 --overlap 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.policy.pdf_ingest import ingest_pdfs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest policy PDFs into policy_documents.json")
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=120)
    args = parser.parse_args()

    chunks, logs = ingest_pdfs(chunk_size=args.chunk_size, overlap=args.overlap)
    for line in logs:
        print(line)

    if not chunks:
        sys.exit(1)


if __name__ == "__main__":
    main()
