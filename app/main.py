from contextlib import asynccontextmanager
import asyncio
import base64
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, List

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from app.config import settings
from app.models.schemas import (
    ChatRequest,
    PolicySummary,
    PolicyResolveResponse,
    PolicyUploadResponse,
    Session,
    SessionActionRequest,
    SessionFeedbackRequest,
    SltNomineeDraftUpdate,
    SltNomineeSessionRequest,
    StreamEvent,
    StreamEventType,
    UserContext,
)
from app.agents.orchestrator import orchestrator_agent
from app.a2a.hr_identity import IdentityResolutionError, resolve_employee_identity
from app.a2a.session_helpers import resolve_session_id_from_a2a_context
from app.middleware.rate_limit import RateLimitMiddleware
from app.services.analytics_service import analytics_service
from app.services.chat_store import chat_store
from app.services.guardrails import (
    guardrail_refusal_message,
    log_guardrail_block,
    scan_user_message,
)
from app.services.hr_data import hr_data
from app.services.hr_data import HRDataUnavailableError
from app.services.language_context import resolve_reply_language
from app.services.memory_service import memory_service
from app.services.policy.flow_timing import chat_step
from app.services.policy.policy_admin import (
    list_policies,
    metadata_options,
    resolve_upload,
    upload_policy_pdf,
)
from app.services.policy.index_service import create_policy_index
from app.services.rate_limiter import (
    enforce_chat_rate_limit,
    enforce_upload_rate_limit,
)
from app.services.session_cache import session_cache
from app.services.slt_nominee_flow import (
    chat_text_from_agent_reply,
    get_flow_state,
    list_relationships,
    load_document_rules,
    move_to_edit,
    move_to_review,
    reset_draft,
    store_document,
    submit_draft,
    update_draft_fields,
)
from app.services.user_service import user_service
from app.services.voice_live import handle_voice_websocket
from app.services.sarvam_speech_service import sarvam_speech_service
from app.services.sarvam_voice import handle_sarvam_voice_websocket

import importlib
from typing import List
 
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services.policy.blob_ingest import get_container_client_with_default_cred
from app.services.cosmos.client import cosmos_client
from app.services.policy.search_client import policy_search_client
from app.services.policy.rbac import load_policy_rules
 


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.policy_flow_timing:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(levelname)s %(name)s: %(message)s",
            force=True,
        )
        # If Application Insights is configured, attach the SDK logging handler
        conn_str = os.getenv("AZURE_APP_INSIGHTS")
        if conn_str:
            try:
                from applicationinsights.logging import LoggingHandler as _AIHandler

                ikey = None
                if "InstrumentationKey=" in conn_str:
                    for part in conn_str.split(";"):
                        if part.strip().startswith("InstrumentationKey="):
                            ikey = part.split("=", 1)[1].strip()
                            break
                else:
                    ikey = conn_str

                if ikey:
                    ai_handler = _AIHandler(ikey)
                    ai_handler.setLevel(logging.INFO)
                    logging.getLogger().addHandler(ai_handler)
            except Exception as exc:  # pragma: no cover - best-effort telemetry
                logging.getLogger(__name__).warning("App Insights logging handler not configured: %s", exc)
        for name in ("app.services.policy.flow_timing", "app.services.policy"):
            logging.getLogger(name).setLevel(logging.INFO)
        logging.getLogger("app.agents.orchestrator").setLevel(logging.INFO)
    await chat_store.init()
    await memory_service.init()
    await analytics_service.init()
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan, docs_url=None, openapi_url="/openapi.json")#, docs_url=None, redoc_url=None,openapi_url=None)

app.add_middleware(RateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RESPONSIBLE_AI_REFUSAL_MESSAGE = (
    "Your request can't be processed because it conflicts with the assistant's security and "
    "usage policies. Please rephrase your question or ask about an HR policy, process, or benefit."
)

SWAGGER_UI_BUNDLE_URL = settings.SWAGGER_UI_BUNDLE_URL  
SWAGGER_UI_PRESET_URL = settings.SWAGGER_UI_PRESET_URL
SWAGGER_UI_CSS_URL = settings.SWAGGER_UI_CSS_URL
 
def _map_chat_error_message(exc: Exception) -> str:
    raw = str(exc)
    lower = raw.lower()
    if (
        "responsibleaipolicyviolation" in lower
        or "content_filter" in lower
        or "prompt triggering azure openai's content management policy" in lower
    ):
        return RESPONSIBLE_AI_REFUSAL_MESSAGE
    return raw

def _history_from_session(session) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in session.messages]


async def _warm_session(user: UserContext) -> Session:
    """Load session + recent messages into memory (call on POST /api/sessions)."""
    base = await chat_store.get_or_create_session_by_iga(user)
    session = await chat_store.get_session(
        base.session_id,
        message_limit=settings.memory_short_term_limit,
    )
    session = session or base
    session_cache.put(session)
    return session


async def _load_chat_session(
    user: UserContext,
    session_id: str | None,
) -> Session | None:
    if session_id:
        cached = session_cache.get(session_id)
        if cached:
            if cached.user.iga != user.iga:
                raise HTTPException(status_code=403, detail="Session does not belong to this user")
            if cached.status != "closed":
                return cached

        session = await chat_store.get_session(
            session_id,
            message_limit=settings.memory_short_term_limit,
        )
        if session:
            if session.user.iga != user.iga:
                raise HTTPException(status_code=403, detail="Session does not belong to this user")
            session_cache.put(session)
        return session

    session = await chat_store.get_or_create_session_by_iga(user)
    if not session.messages:
        loaded = await chat_store.get_session(
            session.session_id,
            message_limit=settings.memory_short_term_limit,
        )
        if loaded:
            session = loaded
    session_cache.put(session)
    return session


def _resolve_user(iga: str) -> UserContext:
    user = user_service.get_user_by_iga(iga)
    if not user:
        raise HTTPException(status_code=404, detail=f"User not found for iga={iga}")
    return user


async def _proxy_swagger_asset(url: str) -> Response:
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        upstream = await client.get(url)
    upstream.raise_for_status()

    content_type = upstream.headers.get("content-type", "application/octet-stream")
    return Response(
        content=upstream.content,
        media_type=content_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/docs", include_in_schema=False)
async def swagger_docs():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url or "/openapi.json",
        title=f"{settings.app_name} - Swagger UI",
        swagger_js_url= settings.SWAGGER_JS_URL,
        swagger_css_url= settings.SWAGGER_CSS_URL,
        swagger_favicon_url= settings.SWAGGER_FAVICON_URL,
        swagger_ui_parameters={"displayRequestDuration": True},
    )


@app.get("/docs-assets/swagger-ui-bundle.js", include_in_schema=False)
async def swagger_ui_bundle_js():
    return await _proxy_swagger_asset(SWAGGER_UI_BUNDLE_URL)


@app.get("/docs-assets/swagger-ui-standalone-preset.js", include_in_schema=False)
async def swagger_ui_standalone_preset_js():
    return await _proxy_swagger_asset(SWAGGER_UI_PRESET_URL)


@app.get("/docs-assets/swagger-ui.css", include_in_schema=False)
async def swagger_ui_css():
    return await _proxy_swagger_asset(SWAGGER_UI_CSS_URL)

# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ListFilesRequest(BaseModel):
    storage_url: str
    container_name: str

class DownloadFileRequest(BaseModel):
    storage_url: str
    container_name: str
    blob_id: str  # full blob name returned from /blob/files
 
 
class IngestPolicyFromBlobRequest(BaseModel):
    storage_url: str
    container_name: str
    blob_name: str
    index_to_search: bool = True
    azure_search_endpoint: str 
    azure_search_api_key: str 
    azure_openai_policy_embedding_deployment: str
    azure_search_index: str
 
class ListIndexedPoliciesRequest(BaseModel):
    azure_search_endpoint: str
    azure_search_api_key: str
    azure_search_index: str

class GET_POLICY_CHUNKS(BaseModel):
    azure_search_endpoint: str
    azure_search_api_key: str
    azure_search_index: str
    query: str = Field(..., description="The search query to retrieve policy chunks for."),
    top_k: int  


class CosmosQueryRequest(BaseModel):
    query: str = Field(..., description="The SQL query to run against Cosmos DB.")
    parameters: list[dict[str, Any]] | None = None
    partition_key: str | None = None
    max_items: int | None = None


class CosmosTextSearchRequest(BaseModel):
    query: str = Field(..., description="Free-text query to search document content")
    top_k: int | None = Field(None, description="Maximum results to return (overrides default)")
    doc_types: list[str] | None = Field(None, description="Optional list of doc_type values to filter")
    fields: list[str] | None = Field(None, description="Fields to search (default: content, policy_title, section)")
    partition_key: str | None = None


class TextPolicySearchRequest(BaseModel):
    query: str = Field(..., description="Free-text search query")
    top_k: int | None = None
    policy_ids: list[str] | None = None
# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------
 
class BlobFileItem(BaseModel):
    id: str           # full blob name  (use this to download)
    name: str         # display name (last segment after /)
    size: int         # bytes
    last_modified: str
  
class PolicyDelete(BaseModel):
    policy_id: str

@app.get("/health", include_in_schema=False)
async def health():
    from app.kernel.factory import get_chat_service

    return {
        "status": "ok",
        "azure_configured": settings.use_azure,
        "azure_search_configured": settings.use_azure_search,
        "policy_rag_index": settings.azure_search_index,
        "cosmos_configured": settings.use_cosmos,
        "chat_store": chat_store.backend_name,
        "cosmos_throughput_ru": settings.cosmos_throughput_resolved if settings.use_cosmos else None,
        "cosmos_container": settings.cosmos_container if settings.use_cosmos else None,
        "semantic_kernel": True,
        "chat_service": get_chat_service() is not None,
        "v1_client": settings.azure_openai_use_v1,
        "endpoint": settings.azure_openai_endpoint_resolved,
        "api_version": settings.azure_openai_api_version_resolved,
        "rate_limit_enabled": settings.rate_limit_enabled,
        "hr_data_backend": hr_data.backend,
        "user_backend": "sap" if settings.use_sap_user else settings.user_backend,
        "voice_live_configured": settings.use_azure_voicelive,
        "voice_backend": settings.voice_backend_resolved,
    }

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/policies/retrieve-policy-chunks")
async def retrieve_policy_chunks_from_Azure_AI_search(request : GET_POLICY_CHUNKS):
    """
    Retrieve the Azure AI Search chunks from index used for policy RAG.
    """
    from app.services.policy.chunk_retrieval import retrieve_policy_chunks
 
    try:
        chunks = await retrieve_policy_chunks(
            azure_search_endpoint=request.azure_search_endpoint,
            azure_search_api_key=request.azure_search_api_key,
            azure_search_index=request.azure_search_index,
            query=request.query,
            top_k=request.top_k
        )
        return {
            "status": "ok",
            "index": request.azure_search_index,
            "query": request.query,
            "count": len(chunks),
            "chunks": chunks,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Policy retrieval is unavailable right now") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Policy retrieval failed: {exc}") from exc
 
@app.post("/api/files", response_model=List[BlobFileItem])
def list_blob_files(request: ListFilesRequest):
    """
    List all files in the given Azure Blob Storage container.
 
    Returns a list of file items. Use the `id` field of each item when
    calling /blob/download to retrieve that file.
    """
    container_client = get_container_client_with_default_cred(
        request.storage_url, request.container_name
    )
 
    try:
        blobs = container_client.list_blobs()
        items: List[BlobFileItem] = []
        for blob in blobs:
            display_name = blob.name.split("/", 1)[-1] if "/" in blob.name else blob.name
            items.append(
                BlobFileItem(
                    id=blob.name,
                    name=display_name,
                    size=blob.size or 0,
                    last_modified=str(blob.last_modified),
                )
            )
        return items
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error listing blobs: {exc}")
 
 
@app.post("/api/download")
def download_blob_file(request: DownloadFileRequest):
    """
    Download a file from Azure Blob Storage by its blob id (full blob name).
 
    Pass the `id` value returned from /blob/files as `blob_id`.
    """
    container_client = get_container_client_with_default_cred(
        request.storage_url, request.container_name
    )
 
    try:
        blob_client = container_client.get_blob_client(request.blob_id)
 
        if not blob_client.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Blob not found: {request.blob_id}"
            )
 
        # Stream the blob content back to the caller
        blob_data = blob_client.download_blob()
        file_name = request.blob_id.split("/")[-1]
 
        # Determine content type based on extension
        ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
        content_type_map = {
            "pdf": "application/pdf",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "doc": "application/msword",
            "txt": "text/plain",
            "csv": "text/csv",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "json": "application/json",
        }
        content_type = content_type_map.get(ext, "application/octet-stream")
 
        return StreamingResponse(
            blob_data.chunks(),
            media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
        )
 
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error downloading blob: {exc}")
 
 
@app.post("/api/policies/ingest-from-blob")
async def ingest_policies_from_blob(request: IngestPolicyFromBlobRequest):
    """
    Fetch a single policy PDF from an Azure Blob Storage container and run the
    standard chunk → embed → index pipeline (same as local upload).

    `blob_name` is required and identifies the PDF to ingest.
    """
    from app.services.policy.blob_ingest import (
        ingest_policy_from_blob,
    )

    try:
        return await ingest_policy_from_blob(
            storage_url=request.storage_url,
            container_name=request.container_name,
            blob_name=request.blob_name,
            index_to_search=request.index_to_search,
            azure_search_endpoint=request.azure_search_endpoint,
            azure_search_api_key=request.azure_search_api_key,
            azure_openai_policy_embedding_deployment=request.azure_openai_policy_embedding_deployment,
            azure_search_index=request.azure_search_index,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error ingesting policies from blob: {exc}") from exc

@app.post("/api/policies/list_indexed_policies")
async def list_indexed_policy(request: ListIndexedPoliciesRequest):
    """
    List all policies currently indexed in the Azure AI Search index.
    """
    from app.services.policy.index_service import list_indexed_policies

    try:
        return await list_indexed_policies(
            azure_search_endpoint=request.azure_search_endpoint,
            azure_search_api_key=request.azure_search_api_key,
            azure_search_index=request.azure_search_index,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Policy listing is unavailable right now") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Policy listing failed") from exc
    
@app.post("/api/policies/delete-policy-chunks")
async def delete_policy_chunks_from_Azure_AI_search(request :PolicyDelete): 
    
    """
    Delete the Azure AI Search chunks from index used for policy RAG.
    """
    from app.services.policy.index_service import delete_policy_chunks

    try:
        message = await delete_policy_chunks(policy_id=request.policy_id)
        return {"status": "ok", "message": message, "index": settings.azure_search_index}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Policy delete is unavailable right now") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Policy delete failed") from exc


@app.post("/api/cosmos/query")
async def cosmos_query(request: CosmosQueryRequest):
    """
    Run a read-only query against the configured Cosmos DB container.
    This endpoint is intended for diagnostics and debugging; it supports
    parameterized queries and optional partition_key to limit cross-partition reads.
    """
    if not settings.use_cosmos:
        raise HTTPException(status_code=503, detail="Cosmos DB is not configured")

    try:
        results = await cosmos_client.query(request.query, request.parameters or [], partition_key=request.partition_key)
        if request.max_items:
            results = results[: request.max_items]
        return {"status": "ok", "count": len(results), "results": results}
    except Exception as exc:
        logging.exception("Cosmos query failed")
        raise HTTPException(status_code=500, detail=f"Cosmos query failed: {exc}") from exc


@app.post("/api/policies/search")
async def policies_text_search(request: TextPolicySearchRequest):
    """
    Semantic search over policy chunks using the configured search backend.
    If `policy_ids` is omitted, the search runs across all known policies.
    """
    try:
        top_k = request.top_k or settings.policy_rag_top_k
        policy_ids = request.policy_ids
        if not policy_ids:
            policy_ids = [r.policy_id for r in load_policy_rules()]

        chunks = await policy_search_client.search_authorized(request.query, policy_ids, top_k=top_k)
        # return serializable chunk dicts
        return {
            "status": "ok",
            "query": request.query,
            "count": len(chunks),
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "policy_id": c.policy_id,
                    "policy_title": c.policy_title,
                    "section": c.section,
                    "content": c.content,
                    "score": c.score,
                }
                for c in chunks
            ],
        }
    except Exception as exc:
        logging.exception("Policy search failed")
        raise HTTPException(status_code=500, detail=f"Policy search failed: {exc}") from exc


@app.post("/api/cosmos/search")
async def cosmos_text_search(request: CosmosTextSearchRequest):
    """
    Search Cosmos DB documents by free-text using SQL LIKE over specified fields.
    This is a simple, read-only text search intended for debugging or diagnostics.
    """
    if not settings.use_cosmos:
        raise HTTPException(status_code=503, detail="Cosmos DB is not configured")

    q = (request.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query must not be empty")

    # default fields to search
    fields = request.fields or ["content", "policy_title", "section"]
    # split into words and build LIKE conditions (parameterized)
    import re

    tokens = [t for t in re.findall(r"[\w]+", q) if len(t) > 1]
    if not tokens:
        raise HTTPException(status_code=400, detail="Query must contain searchable tokens (min length 2)")

    params: list[dict[str, any]] = []
    token_clauses: list[str] = []
    pidx = 0
    for tok in tokens:
        part_clauses: list[str] = []
        pname = f"@p{pidx}"
        params.append({"name": pname, "value": f"%{tok.lower()}%"})
        for f in fields:
            part_clauses.append(f"LOWER(c.{f}) LIKE {pname}")
        token_clauses.append("(" + " OR ".join(part_clauses) + ")")
        pidx += 1

    where = " AND ".join(token_clauses)

    # optional doc_type filter
    if request.doc_types:
        docs = ",".join(f"'{d}'" for d in request.doc_types)
        where = f"({where}) AND c.doc_type IN ({docs})"

    top_k = request.top_k or settings.policy_rag_top_k
    sql = f"SELECT TOP {top_k} * FROM c WHERE {where} ORDER BY c._ts DESC"

    try:
        results = await cosmos_client.query(sql, params, partition_key=request.partition_key)
        return {"status": "ok", "query": request.query, "count": len(results), "results": results}
    except Exception as exc:
        logging.exception("Cosmos text search failed")
        raise HTTPException(status_code=500, detail=f"Cosmos text search failed: {exc}") from exc

@app.get("/api/users/{iga}", include_in_schema=False)
async def get_user(iga: str):
    return _resolve_user(iga)


@app.get("/api/sessions/{session_id}", include_in_schema=False)
async def get_session(session_id: str):
    session = await chat_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.post("/api/sessions", include_in_schema=False)
async def create_session(iga: str):
    user = _resolve_user(iga)
    session = await _warm_session(user)
    return {"session_id": session.session_id, "user": session.user, "iga": iga}


@app.post("/api/sessions/close", include_in_schema=False)
async def close_session(request: SessionActionRequest):
    session = await chat_store.close_session(request.session_id, request.iga)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session_cache.invalidate(request.session_id)

    await analytics_service.log_event(
        iga=request.iga,
        event_type="session_close",
        session_id=request.session_id,
        metadata={"status": session.status},
    )
    return {"session_id": session.session_id, "status": session.status}


@app.post("/api/sessions/feedback", include_in_schema=False)
async def submit_feedback(request: SessionFeedbackRequest):
    session = await chat_store.save_feedback(
        request.session_id, request.iga, request.helpful
    )
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    await analytics_service.log_event(
        iga=request.iga,
        event_type="feedback",
        session_id=request.session_id,
        metadata={"helpful": request.helpful, "feedback": session.feedback},
    )
    return {"session_id": session.session_id, "feedback": session.feedback}


@app.get("/api/analytics/summary", include_in_schema=False)
async def analytics_summary(iga: str, limit: int = 50):
    return await analytics_service.get_summary(iga, limit=limit)


@app.get("/api/policies", response_model=list[PolicySummary], include_in_schema=False)
async def get_policies():
    return list_policies()


@app.get("/api/policies/metadata-options",include_in_schema=False)
async def get_policy_metadata_options():
    return metadata_options()


@app.get("/api/policies/resolve", response_model=PolicyResolveResponse, include_in_schema=False)
async def resolve_policy_document(filename: str):
    result = resolve_upload(filename)
    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"No policy rule found for '{filename}'. Set document_name in policy_rules.json to match the PDF filename.",
        )
    return result


@app.post("/api/policies/index/setup", include_in_schema=False)
async def setup_policy_index(recreate: bool = True):
    """Create or recreate the Azure AI Search index with the HR policy schema."""
    try:
        message = create_policy_index(recreate=recreate)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "ok", "message": message, "index": settings.azure_search_index}


@app.post("/api/policies/upload", response_model=PolicyUploadResponse)
async def upload_policy(
    request: Request,
    file: UploadFile = File(...),
    index_to_search: bool = Form(True),
):
    await enforce_upload_rate_limit(request)
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        result = await upload_policy_pdf(
            file_bytes=payload,
            original_filename=file.filename or "policy.pdf",
            index_to_search=index_to_search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


async def _require_chat_session(iga: str, session_id: str) -> tuple[UserContext, Session]:
    user = _resolve_user(iga)
    session = await _load_chat_session(user, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user.iga != user.iga:
        raise HTTPException(status_code=403, detail="Session does not belong to this user")
    if session.status == "closed":
        raise HTTPException(status_code=400, detail="Session is closed")
    return user, session


def _resolve_request_iga(request: Request, explicit_iga: str | None = None) -> str:
    headers = {key.lower(): value for key, value in request.headers.items()}
    try:
        identity = resolve_employee_identity(headers)
        return str(identity["iga"])
    except IdentityResolutionError:
        if explicit_iga:
            return explicit_iga.strip()
        raise HTTPException(
            status_code=401,
            detail="Missing employee identity. Send Authorization: Bearer <access_token>.",
        )


async def _require_chat_session_from_request(
    request: Request,
    session_id: str | None,
    explicit_iga: str | None = None,
    context_id: str | None = None,
) -> tuple[UserContext, Session]:
    iga = _resolve_request_iga(request, explicit_iga)
    resolved_session_id = session_id
    if not resolved_session_id and context_id:
        resolved_session_id = resolve_session_id_from_a2a_context(iga, context_id)
        if not resolved_session_id:
            resolved_session_id = context_id
    if not resolved_session_id:
        raise HTTPException(status_code=400, detail="session_id or contextId is required")
    return await _require_chat_session(iga, resolved_session_id)


@app.get("/api/slt/relationships", include_in_schema=False)
async def slt_relationships():
    return {"relationships": list_relationships()}


@app.get("/api/slt/document-rules", include_in_schema=False)
async def slt_document_rules(request: Request):
    _resolve_request_iga(request)
    return {"rules": load_document_rules()}

@app.get("/api/slt/rel-doc-rules")
async def slt_relationship_and_document_rules(request: Request):
    _resolve_request_iga(request)
    relationships = list_relationships()
    rules = load_document_rules()

    relationship_id_by_name = {
        str(item.get("name", "")).strip().lower(): str(item.get("id", "")).strip()
        for item in relationships
        if isinstance(item, dict)
    }

    merged_rules: list[dict[str, Any]] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        rel_name = str(rule.get("Relationship") or rule.get("name") or "").strip()
        rel_id = relationship_id_by_name.get(rel_name.lower(), "")
        merged_rules.append(
            {
                "id": rel_id,
                "name": rel_name,
                "isMultiple": bool(rule.get("isMultiple", False)),
                "Affidavit": bool(rule.get("Affidavit", False)),
                "Relationship Proof": bool(rule.get("Relationship Proof", False)),
                "Photo": bool(rule.get("Photo", False)),
            }
        )

    return {"rules": merged_rules}

@app.get("/api/slt/nominee-flow", include_in_schema=False)
async def get_slt_nominee_flow(
    request: Request,
    session_id: str | None = None,
    contextId: str | None = None,
    iga: str | None = None,
):
    user, _session = await _require_chat_session_from_request(request, session_id, iga, contextId)
    return get_flow_state(user.user_id)


@app.put("/api/slt/nominee-flow", include_in_schema=False)
async def update_slt_nominee_flow(request: Request, body: SltNomineeDraftUpdate):
    user, _session = await _require_chat_session_from_request(
        request,
        body.resolved_session_id,
        body.iga,
        body.context_id,
    )
    update_draft_fields(user.user_id, body.model_dump(exclude={"iga", "session_id", "context_id"}))
    return get_flow_state(user.user_id)


@app.post("/api/slt/nominee-flow/documents", include_in_schema=False)
async def upload_slt_nominee_document(
    request: Request,
    iga: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    contextId: str | None = Form(default=None),
    doc_type: str = Form(...),
    file: UploadFile = File(...),
):
    await enforce_upload_rate_limit(request)
    user, _session = await _require_chat_session_from_request(request, session_id, iga, contextId)
    if doc_type not in ("relationship_proof", "nominee_photo"):
        raise HTTPException(status_code=400, detail="doc_type must be relationship_proof or nominee_photo")

    max_size = settings.max_upload_size_bytes
    max_mb = max_size / (1024 * 1024)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > max_size:
        raise HTTPException(status_code=413, detail=f"File is too large. Maximum allowed size is {max_mb:.0f} MB.")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(payload) > max_size:
        raise HTTPException(status_code=413, detail=f"File is too large. Maximum allowed size is {max_mb:.0f} MB.")

    store_document(
        user.user_id,
        doc_type,
        filename=file.filename or doc_type,
        content=payload,
        content_type=file.content_type or "application/octet-stream",
    )
    return get_flow_state(user.user_id)


@app.post("/api/slt/nominee-flow/review", include_in_schema=False)
async def review_slt_nominee_flow(request: Request, body: SltNomineeSessionRequest):
    user, _session = await _require_chat_session_from_request(
        request,
        body.resolved_session_id,
        body.iga,
        body.context_id,
    )
    draft, errors = move_to_review(user.user_id)
    state = get_flow_state(user.user_id)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors, "state": state})
    return state


@app.post("/api/slt/nominee-flow/edit", include_in_schema=False)
async def edit_slt_nominee_flow(request: Request, body: SltNomineeSessionRequest):
    user, _session = await _require_chat_session_from_request(
        request,
        body.resolved_session_id,
        body.iga,
        body.context_id,
    )
    move_to_edit(user.user_id)
    return get_flow_state(user.user_id)


@app.post("/api/slt/nominee-flow/submit", include_in_schema=False)
async def submit_slt_nominee_flow(request: Request, body: SltNomineeSessionRequest):
    user, session = await _require_chat_session_from_request(
        request,
        body.resolved_session_id,
        body.iga,
        body.context_id,
    )
    try:
        draft, record = submit_draft(user.user_id, user, session_id=session.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "submitted",
        "message": "Nominee recorded (console preview only — not saved to database).",
        "record": record,
        "state": get_flow_state(user.user_id),
    }


@app.post("/api/slt/nominee-flow/submit-form", include_in_schema=False)
async def submit_slt_nominee_form(
    request: Request,
    contextId: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    iga: str | None = Form(default=None),
    nomineeID: str | None = Form(default=None),
    first_name: str = Form(...),
    last_name: str = Form(...),
    date_of_birth: str = Form(...),
    mobile_number: str = Form(...),
    # is_infant: bool = Form(...),
    relationship_id: str = Form(...),
    relationship_proof: UploadFile = File(...),
    nominee_photo: UploadFile = File(...),
    affidavit: UploadFile | None = File(default=None),
):
    await enforce_upload_rate_limit(request)
    user, session = await _require_chat_session_from_request(
        request,
        session_id,
        iga,
        contextId,
    )

    max_size = settings.max_upload_size_bytes
    max_mb = max_size / (1024 * 1024)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > (max_size * 3) + (512 * 1024):
        raise HTTPException(
            status_code=413,
            detail=f"Upload is too large. Maximum allowed size per file is {max_mb:.0f} MB.",
        )

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_of_birth.strip()):
        raise HTTPException(status_code=400, detail="date_of_birth must be in YYYY-MM-DD format")

    relationships = list_relationships()
    relationship_name = ""
    for rel in relationships:
        if str(rel.get("id", "")).strip() == relationship_id.strip():
            relationship_name = str(rel.get("name", "")).strip()
            break
    if not relationship_name:
        raise HTTPException(status_code=400, detail="Invalid relationship_id")

    async def _read_uploaded_document(doc_type: str, file: UploadFile | None, *, required: bool) -> dict[str, Any] | None:
        if file is None:
            if required:
                raise HTTPException(status_code=400, detail=f"{doc_type} file is required")
            return None
        payload = await file.read()
        if not payload:
            if required:
                raise HTTPException(status_code=400, detail=f"{doc_type} file is required")
            return None
        if len(payload) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"{doc_type} file is too large. Maximum allowed size is {max_mb:.0f} MB.",
            )
        return {
            "filename": file.filename or doc_type,
            "content_type": file.content_type or "application/octet-stream",
            "content": payload,
        }

    relationship_proof_file = await _read_uploaded_document("relationship_proof", relationship_proof, required=True)
    nominee_photo_file = await _read_uploaded_document("nominee_photo", nominee_photo, required=True)
    affidavit_file = await _read_uploaded_document("affidavit", affidavit, required=False)

    def _to_b64(raw: bytes) -> str:
        return base64.b64encode(raw).decode("utf-8")

    file_data = [
        {
            "fileName": relationship_proof_file["filename"],
            "fileContent": _to_b64(relationship_proof_file["content"]),
            "documentType": "Relationship",
        },
        {
            "fileName": nominee_photo_file["filename"],
            "fileContent": _to_b64(nominee_photo_file["content"]),
            "documentType": "Photo",
        },
    ]
    if affidavit_file:
        file_data.append(
            {
                "fileName": affidavit_file["filename"],
                "fileContent": _to_b64(affidavit_file["content"]),
                "documentType": "Affidavit",
            }
        )

    nominee_payload = {
        "title": "Mr",
        "firstName": first_name.strip(),
        "lastName": last_name.strip(),
        "dateofBirth": f"{date_of_birth.strip()}T00:00:00.000Z",
        "relationship": relationship_name,
        "relationshipID": int(relationship_id.strip()),
        "fileData": file_data,
        "mobileNo": re.sub(r"\D", "", mobile_number.strip()),
        # "infant": bool(is_infant),
    }

    is_update = bool((nomineeID or "").strip())
    nominee_id_clean = str(nomineeID or "").strip()

    from app.services.sap_user_service import sap_user_service

    if is_update:
        submit_result = sap_user_service.update_slt_nominee(
            user.iga or user.user_id,
            nominee_id_clean,
            [nominee_payload],
        )
    else:
        submit_result = sap_user_service.add_slt_nominee(user.iga or user.user_id, [nominee_payload])
    if submit_result.get("status") != "success":
        raise HTTPException(status_code=400, detail=submit_result.get("message") or "Failed to submit nominee")

    reset_draft(user.user_id)

    record = {
        "employee": {
            "iga": user.iga,
            "user_id": user.user_id,
            "name": user.name,
            "email": user.email,
        },
        "nominee": {
            "nominee_id": str(nomineeID).strip() if is_update else None,
            "first_name": first_name.strip(),
            "last_name": last_name.strip(),
            "full_name": f"{first_name.strip()} {last_name.strip()}".strip(),
            "date_of_birth": date_of_birth.strip(),
            "mobile_number": mobile_number.strip(),
            # "is_infant": bool(is_infant),
            "relationship_id": relationship_id.strip(),
            "relationship_name": relationship_name,
        },
        "documents": {
            "relationship_proof": {
                "filename": relationship_proof_file["filename"],
                "size_bytes": len(relationship_proof_file["content"]),
                "content_type": relationship_proof_file["content_type"],
            },
            "nominee_photo": {
                "filename": nominee_photo_file["filename"],
                "size_bytes": len(nominee_photo_file["content"]),
                "content_type": nominee_photo_file["content_type"],
            },
        },
        "submitted_at": datetime.utcnow().isoformat() + "Z",
        "session_id": session.session_id,
        "submit_result": submit_result.get("data"),
    }

    return {
        "status": "updated" if is_update else "submitted",
        "message": "Nominee updated successfully." if is_update else "Nominee recorded successfully.",
        "record": record,
        "state": get_flow_state(user.user_id),
        "contextId": contextId or session.session_id,
        "session_id": session.session_id,
    }


@app.post("/api/slt/nominee-flow/reset", include_in_schema=False)
async def reset_slt_nominee_flow(request: Request, body: SltNomineeSessionRequest):
    user, _session = await _require_chat_session_from_request(
        request,
        body.resolved_session_id,
        body.iga,
        body.context_id,
    )
    reset_draft(user.user_id)
    return get_flow_state(user.user_id)


@app.get("/api/voice/config", include_in_schema=False)
async def voice_config():
    # When Sarvam key is configured, prefer Sarvam realtime voice over Azure Voice Live.
    if sarvam_speech_service.api_key:
        return {
            "enabled": True,
            "backend": "sarvam",
            "sample_rate": 16000,
            "voice": settings.sarvam_tts_speaker,
            "model": "saaras:v3 + bulbul:v3",
        }

    return {
        "enabled": settings.use_azure_voicelive,
        "backend": settings.voice_backend_resolved,
        "sample_rate": settings.azure_voicelive_sample_rate,
        "voice": settings.azure_voicelive_voice,
        "model": settings.azure_voicelive_model,
    }


@app.post("/api/voice/tts", include_in_schema=False)
async def voice_tts(body: dict):
    text = str(body.get("text") or "").strip()
    language = str(body.get("language") or "en-IN").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    result = sarvam_speech_service.text_to_speech(text=text, language_code=language)
    if result.get("status") != "success":
        raise HTTPException(status_code=502, detail=result.get("message") or "Sarvam TTS failed")

    return {
        "audio_base64": result["audio_base64"],
        "mime_type": result.get("mime_type", "audio/wav"),
    }


@app.post("/api/voice/stt", include_in_schema=False)
async def voice_stt(
    file: UploadFile = File(...),
    language: str = Form("unknown"),
):
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="audio file is required")

    result = sarvam_speech_service.speech_to_text(
        audio_bytes=payload,
        filename=file.filename or "audio.webm",
        content_type=file.content_type or "audio/webm",
        language_code=(language or "unknown").strip(),
    )
    if result.get("status") != "success":
        raise HTTPException(status_code=502, detail=result.get("message") or "Sarvam STT failed")

    return {
        "transcript": result["transcript"],
        "language_code": result.get("language_code", ""),
    }


@app.websocket("/api/voice/ws")
async def voice_websocket(
    websocket: WebSocket,
    iga: str,
    session_id: str | None = None,
    language: str | None = None,
):
    try:
        user = _resolve_user(iga)
    except HTTPException as exc:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": exc.detail})
        await websocket.close()
        return

    if not session_id:
        session = await chat_store.get_or_create_session_by_iga(user)
        session_id = session.session_id
    else:
        session = await _load_chat_session(user, session_id)
        if not session:
            await websocket.accept()
            await websocket.send_json({"type": "error", "message": "Session not found"})
            await websocket.close()
            return
        if session.status == "closed":
            await websocket.accept()
            await websocket.send_json({"type": "error", "message": "Session is closed"})
            await websocket.close()
            return

    if sarvam_speech_service.api_key:
        await handle_sarvam_voice_websocket(
            websocket, user=user, session_id=session_id, language_hint=language
        )
        return

    await handle_voice_websocket(
        websocket, user=user, session_id=session_id, language_hint=language
    )


@app.post("/api/chat/stream", include_in_schema=False)
async def chat_stream(request: ChatRequest):
    user = request.user or _resolve_user(request.iga)

    if user.iga != request.iga:
        raise HTTPException(status_code=400, detail="iga mismatch between request and user profile")

    await enforce_chat_rate_limit(request.iga)

    async def event_generator():
        assistant_parts: dict[str, list[str]] = {}
        started_at = time.perf_counter()
        agents_used: set[str] = set()

        try:
            yield StreamEvent(
                type=StreamEventType.STATUS,
                data={"agent": "assistant", "message": "Thinking..."},
            ).to_sse()

            with chat_step("session_load"):
                session = await _load_chat_session(user, request.session_id)
                if not session:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        data={"error": "Session not found"},
                    ).to_sse()
                    return
                if session.user.iga != request.iga:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        data={"error": "Session does not belong to this iga"},
                    ).to_sse()
                    return
                if session.status == "closed":
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        data={"error": "Session is closed"},
                    ).to_sse()
                    return

            yield StreamEvent(
                type=StreamEventType.SESSION,
                data={"session_id": session.session_id, "iga": user.iga},
            ).to_sse()

            guardrail = scan_user_message(request.message)
            if not guardrail.allowed:
                log_guardrail_block(user.iga, guardrail, request.message)
                refusal = guardrail_refusal_message()
                yield StreamEvent(
                    type=StreamEventType.PLAN,
                    data={
                        "reasoning": "Blocked by input guardrails.",
                        "tasks": [
                            {
                                "agent": "assistant",
                                "question": request.message,
                                "confidence": 1.0,
                            }
                        ],
                        "consolidated": False,
                    },
                ).to_sse()
                yield StreamEvent(
                    type=StreamEventType.AGENT_START,
                    data={"agent": "assistant", "question": request.message},
                ).to_sse()
                yield StreamEvent(
                    type=StreamEventType.TOKEN,
                    data={"agent": "assistant", "token": refusal},
                ).to_sse()
                yield StreamEvent(
                    type=StreamEventType.AGENT_DONE,
                    data={"agent": "assistant", "content": refusal},
                ).to_sse()
                yield StreamEvent(
                    type=StreamEventType.DONE,
                    data={"session_complete": True},
                ).to_sse()
                session_cache.append_message(session.session_id, "user", request.message)
                session_cache.append_message(session.session_id, "assistant", refusal, agent="assistant")
                asyncio.create_task(
                    chat_store.add_message(session.session_id, "user", request.message)
                )
                asyncio.create_task(
                    chat_store.add_message(session.session_id, "assistant", refusal, agent="assistant")
                )
                return

            session_cache.append_message(session.session_id, "user", request.message)
            cached_session = session_cache.get(session.session_id) or session
            history = _history_from_session(cached_session)
            language_hint = request.language or cached_session.preferred_reply_language
            reply_language = resolve_reply_language(request.message, language_hint)
            cached_session.preferred_reply_language = reply_language
            session_cache.put(cached_session)

            with chat_step("orchestrator"):
                async for event in orchestrator_agent.execute_stream(
                    session.user,
                    request.message,
                    history,
                    memory=None,
                    reply_language=reply_language,
                    language_hint=request.language,
                    session_id=session.session_id,
                ):
                    if event.type == StreamEventType.TOKEN:
                        agent = event.data.get("agent", "assistant")
                        agents_used.add(agent)
                        raw_token = event.data.get("token", "") or ""
                        # Never stream raw SLT form JSON in chat UI — A2A only.
                        token = chat_text_from_agent_reply(raw_token)
                        assistant_parts.setdefault(agent, []).append(token)
                        if token != raw_token:
                            yield StreamEvent(
                                type=StreamEventType.TOKEN,
                                data={**event.data, "token": token},
                            ).to_sse()
                            continue
                    elif event.type == StreamEventType.AGENT_DONE:
                        agent = event.data.get("agent", "assistant")
                        agents_used.add(agent)
                        content = event.data.get("content") or "".join(assistant_parts.get(agent, []))
                        content = chat_text_from_agent_reply(content)
                        yield StreamEvent(
                            type=StreamEventType.AGENT_DONE,
                            data={**event.data, "content": content},
                        ).to_sse()

                        async def _persist_assistant_turn(
                            agent_name: str = agent,
                            reply_content: str = content,
                        ) -> None:
                            session_cache.append_message(
                                session.session_id,
                                "assistant",
                                reply_content,
                                agent=agent_name,
                            )
                            await chat_store.add_message(
                                session.session_id, "assistant", reply_content, agent=agent_name
                            )
                            await memory_service.persist_turn(
                                user,
                                session.session_id,
                                request.message,
                                reply_content,
                            )

                        asyncio.create_task(_persist_assistant_turn())
                        continue
                    yield event.to_sse()

            asyncio.create_task(
                chat_store.add_message(session.session_id, "user", request.message)
            )

            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            await analytics_service.log_event(
                iga=user.iga,
                event_type="chat_turn",
                session_id=session.session_id,
                metadata={
                    "message_length": len(request.message),
                    "agents": sorted(agents_used),
                    "latency_ms": elapsed_ms,
                },
            )

        except Exception as exc:
            if isinstance(exc, HRDataUnavailableError) and exc.service == "servicenow":
                message = str(exc)
            else:
                message = _map_chat_error_message(exc)
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"error": message},
            ).to_sse()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
