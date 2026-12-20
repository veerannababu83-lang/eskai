from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from app.config import DATA_DIR, settings
from app.services.policy.index_service import index_policy_chunks
from app.services.policy.pdf_ingest import (
    DOCUMENTS_FILE,
    PDF_DIR,
    ingest_pdf_file,
    upsert_manifest_entry,
)
from app.services.policy.rbac import (
    PolicyRule,
    load_policy_rules,
    list_known_document_names,
    resolve_rule_from_document,
)
from app.services.policy.search_client import clear_policy_chunks_cache

USERS_FILE = DATA_DIR / "users.json"


def _safe_pdf_filename(policy_id: str, original_name: str) -> str:
    stem = Path(original_name).stem
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-").lower() or "document"
    return f"{policy_id}-{slug}.pdf"


def _rule_to_access_control(rule: PolicyRule) -> dict:
    return {
        "bands": list(rule.bands),
        "exclude_bands": list(rule.exclude_bands),
        "locations": list(rule.locations),
        "departments": list(rule.departments),
        "exclude_departments": list(rule.exclude_departments),
        "region": rule.region,
        "employee_type": list(rule.employee_type),
    }


def resolve_upload(filename: str) -> dict | None:
    resolved = resolve_rule_from_document(filename)
    if not resolved:
        return None
    rule, match_reason = resolved
    return {
        "policy_id": rule.policy_id,
        "policy_title": rule.policy_title,
        "match_reason": match_reason,
        "access_control": _rule_to_access_control(rule),
        "document_name": rule.document_name,
    }


def _chunk_count_by_policy() -> dict[str, int]:
    if not DOCUMENTS_FILE.exists():
        return {}
    chunks = json.loads(DOCUMENTS_FILE.read_text(encoding="utf-8")).get("chunks", [])
    counts: dict[str, int] = {}
    for chunk in chunks:
        policy_id = chunk.get("policy_id", "")
        counts[policy_id] = counts.get(policy_id, 0) + 1
    return counts


def _manifest_by_policy() -> dict[str, dict]:
    manifest_path = DATA_DIR / "policies" / "manifest.json"
    if not manifest_path.exists():
        return {}
    files = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", [])
    return {entry["policy_id"]: entry for entry in files}


def list_policies() -> list[dict]:
    chunk_counts = _chunk_count_by_policy()
    manifest = _manifest_by_policy()
    policies: list[dict] = []

    for rule in load_policy_rules():
        manifest_entry = manifest.get(rule.policy_id)
        filename = manifest_entry["filename"] if manifest_entry else None
        has_pdf = bool(filename and (PDF_DIR / filename).exists())
        policies.append(
            {
                "policy_id": rule.policy_id,
                "policy_title": rule.policy_title,
                "bands": list(rule.bands),
                "exclude_bands": list(rule.exclude_bands),
                "locations": list(rule.locations),
                "departments": list(rule.departments),
                "document_name": rule.document_name,
                "filename": filename,
                "has_pdf": has_pdf,
                "chunk_count": chunk_counts.get(rule.policy_id, 0),
            }
        )
    return policies


def metadata_options() -> dict[str, list[str]]:
    bands: set[str] = {"All"}
    locations: set[str] = {"All"}
    departments: set[str] = {"All"}

    if USERS_FILE.exists():
        users = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        for user in users.values():
            if user.get("band"):
                bands.add(user["band"])
            if user.get("location"):
                locations.add(user["location"])
            if user.get("department"):
                departments.add(user["department"])

    for rule in load_policy_rules():
        bands.update(v for v in rule.bands if v != "All")
        locations.update(v for v in rule.locations if v != "All")
        departments.update(v for v in rule.departments if v != "All")
        bands.update(rule.exclude_bands)

    return {
        "bands": sorted(bands),
        "locations": sorted(locations),
        "departments": sorted(departments),
        "document_names": list_known_document_names(),
    }


def _has_search_connection(
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
) -> bool:
    return bool((azure_search_endpoint or settings.azure_search_endpoint).strip()) and bool(
        (azure_search_api_key or settings.azure_search_api_key).strip()
    )


async def upload_policy_pdf(
    *,
    file_bytes: bytes,
    original_filename: str,
    index_to_search: bool = True,
    azure_search_endpoint: str | None = None,
    azure_search_api_key: str | None = None,
    azure_openai_policy_embedding_deployment: str | None = None,
    azure_search_index: str | None = None,
) -> dict:
    if not original_filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported")

    resolved = resolve_rule_from_document(original_filename)
    if not resolved:
        known = ", ".join(list_known_document_names()[:8])
        raise ValueError(
            f"No policy rule found for '{original_filename}'. "
            f"Rename the PDF to match a name in policy_rules.json (e.g. {known})."
        )

    rule, match_reason = resolved
    policy_id = rule.policy_id
    policy_title = rule.policy_title

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    filename = _safe_pdf_filename(policy_id, original_filename)
    pdf_path = PDF_DIR / filename
    pdf_path.write_bytes(file_bytes)

    upsert_manifest_entry(filename=filename, policy_id=policy_id, policy_title=policy_title)

    chunks, logs = await asyncio.to_thread(
        ingest_pdf_file,
        pdf_path,
        policy_id=policy_id,
        policy_title=policy_title,
    )
    if not chunks:
        raise ValueError(logs[-1] if logs else "Could not extract text from PDF")

    clear_policy_chunks_cache()

    indexing_status = "skipped"
    indexed_count = 0
    if index_to_search:
        if settings.use_azure and _has_search_connection(azure_search_endpoint, azure_search_api_key):
            indexed_count = await index_policy_chunks(
                chunks,
                azure_search_endpoint=azure_search_endpoint,
                azure_search_api_key=azure_search_api_key,
                azure_openai_policy_embedding_deployment=azure_openai_policy_embedding_deployment,
                azure_search_index=azure_search_index,
            )
            if indexed_count == 0:
                raise ValueError("Failed to index policy chunks to Azure AI Search")
            indexing_status = "done"
            logs.append(
                f"Indexed {indexed_count} chunks to Azure AI Search ({azure_search_index or settings.azure_search_index})"
            )
        elif settings.use_azure_search or _has_search_connection(azure_search_endpoint, azure_search_api_key):
            raise ValueError(
                "Azure OpenAI is required for policy embeddings. Check AZURE_OPENAI_* in .env"
            )
        else:
            logs.append("Azure AI Search not configured — using local search fallback only")

    return {
        "policy_id": policy_id,
        "policy_title": policy_title,
        "filename": filename,
        "match_reason": match_reason,
        "chunks_created": len(chunks),
        "indexed": indexed_count > 0,
        "indexed_count": indexed_count,
        "indexing_status": indexing_status,
        "access_control": _rule_to_access_control(rule),
        "logs": logs,
    }
