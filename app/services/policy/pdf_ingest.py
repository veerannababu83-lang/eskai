from __future__ import annotations

import json
import re
from pathlib import Path

from app.config import DATA_DIR

POLICIES_DIR = DATA_DIR / "policies"
PDF_DIR = POLICIES_DIR / "pdf"
MANIFEST_FILE = POLICIES_DIR / "manifest.json"
DOCUMENTS_FILE = DATA_DIR / "policy_documents.json"

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120


def load_manifest() -> list[dict]:
    if not MANIFEST_FILE.exists():
        return []
    data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    return list(data.get("files", []))


def extract_pdf_text(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text.strip())
    return "\n\n".join(page for page in pages if page)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    *,
    policy_id: str,
    policy_title: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    cleaned = _normalize_text(text)
    if not cleaned:
        return []

    chunks: list[dict] = []
    start = 0
    index = 1
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            break_at = cleaned.rfind("\n\n", start, end)
            if break_at > start + chunk_size // 2:
                end = break_at
            else:
                break_at = cleaned.rfind(". ", start, end)
                if break_at > start + chunk_size // 2:
                    end = break_at + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                {
                    "chunk_id": f"{policy_id}-{index:02d}",
                    "policy_id": policy_id,
                    "policy_title": policy_title,
                    "section": f"Section {index}",
                    "content": piece,
                }
            )
            index += 1

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def save_manifest() -> None:
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_FILE.exists():
        MANIFEST_FILE.write_text('{"files": []}\n', encoding="utf-8")


def upsert_manifest_entry(*, filename: str, policy_id: str, policy_title: str) -> None:
    save_manifest()
    data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    files: list[dict] = list(data.get("files", []))
    files = [entry for entry in files if entry.get("policy_id") != policy_id]
    files.append(
        {
            "filename": filename,
            "policy_id": policy_id,
            "policy_title": policy_title,
        }
    )
    MANIFEST_FILE.write_text(
        json.dumps({"files": files}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _merge_chunks(existing: list[dict], new_chunks: list[dict], policy_id: str) -> list[dict]:
    kept = [chunk for chunk in existing if chunk.get("policy_id") != policy_id]
    return kept + new_chunks


def ingest_pdf_file(
    pdf_path: Path,
    *,
    policy_id: str,
    policy_title: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict], list[str]]:
    """Extract one PDF, merge chunks into policy_documents.json."""
    logs: list[str] = []
    if not pdf_path.exists():
        return [], [f"Missing file: {pdf_path}"]

    text = extract_pdf_text(pdf_path)
    pieces = chunk_text(
        text,
        policy_id=policy_id,
        policy_title=policy_title,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if not pieces:
        return [], [f"SKIP empty PDF: {pdf_path.name}"]

    existing: list[dict] = []
    if DOCUMENTS_FILE.exists():
        existing = json.loads(DOCUMENTS_FILE.read_text(encoding="utf-8")).get("chunks", [])

    merged = _merge_chunks(existing, pieces, policy_id)
    DOCUMENTS_FILE.write_text(
        json.dumps({"chunks": merged}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logs.append(f"OK {pdf_path.name} → {len(pieces)} chunks ({policy_id})")
    logs.append(f"Wrote {len(pieces)} chunks ({len(merged)} total)")
    return pieces, logs


def ingest_pdfs(
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict], list[str]]:
    """
    Read PDFs from data/policies/pdf/ per manifest.json.
    Returns (new_chunks, log_messages).
    """
    manifest = load_manifest()
    if not manifest:
        return [], ["No entries in data/policies/manifest.json"]

    all_new: list[dict] = []
    logs: list[str] = []
    touched_policy_ids: set[str] = set()

    for entry in manifest:
        filename = entry["filename"]
        policy_id = entry["policy_id"]
        policy_title = entry["policy_title"]
        pdf_path = PDF_DIR / filename

        if not pdf_path.exists():
            logs.append(f"SKIP missing file: {pdf_path}")
            continue

        text = extract_pdf_text(pdf_path)
        pieces = chunk_text(
            text,
            policy_id=policy_id,
            policy_title=policy_title,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        if not pieces:
            logs.append(f"SKIP empty PDF: {filename}")
            continue

        all_new.extend(pieces)
        touched_policy_ids.add(policy_id)
        logs.append(f"OK {filename} → {len(pieces)} chunks ({policy_id})")

    if not all_new:
        return [], logs

    existing: list[dict] = []
    if DOCUMENTS_FILE.exists():
        existing = json.loads(DOCUMENTS_FILE.read_text(encoding="utf-8")).get("chunks", [])

    kept = [c for c in existing if c.get("policy_id") not in touched_policy_ids]
    merged = kept + all_new
    DOCUMENTS_FILE.write_text(
        json.dumps({"chunks": merged}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logs.append(f"Wrote {len(all_new)} chunks to {DOCUMENTS_FILE} ({len(merged)} total)")
    return all_new, logs
