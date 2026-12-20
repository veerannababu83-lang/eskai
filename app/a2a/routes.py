"""Shared A2A route/handler setup for standalone and Azure combined modes."""

import json
from pathlib import Path

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore

from app.a2a.agent_card import HTTP_CARD_URL, build_agent_card
from app.a2a.auth import (
    a2a_api_key_required,
    extract_api_key_from_request,
    is_public_a2a_path,
    validate_api_key,
    validate_a2a_user_key
)
from app.a2a.hr_agent_executor import HrAgentExecutor
from app.a2a.hr_context_builder import HrServerCallContextBuilder
from app.a2a.integrator import build_integrator_manifest
from app.a2a.session_api import (
    A2ASessionCloseRequest,
    SessionNotFoundError,
    close_a2a_session,
    resolve_iga_for_session_close,
)
from app.a2a.token_api import (
    TokenExchangeRequest,
    TokenRevokeRequest,
    exchange_a2a_token,
    revoke_a2a_token,
)
from app.a2a.token_rate_limit import TokenRateLimitExceeded

A2A_MOUNT_PREFIX = "/a2a"
A2A_PROTO_PATH = Path(__file__).resolve().parent / "proto" / "a2a.proto"
HR_CONTEXT_BUILDER = HrServerCallContextBuilder()


class A2AAuthMiddleware(BaseHTTPMiddleware):
    """Optional integrator API-key gate for A2A JSON-RPC routes."""

    @staticmethod
    def _is_servicenow_unavailable_task_failure(body: bytes, content_type: str) -> bool:
        if "application/json" not in content_type:
            return False
        if not body:
            return False

        try:
            payload = json.loads(body)
        except Exception:
            return False

        result = payload.get("result") if isinstance(payload, dict) else None
        task = result.get("task") if isinstance(result, dict) else None
        status = task.get("status") if isinstance(task, dict) else None
        state = status.get("state") if isinstance(status, dict) else None
        if state != "TASK_STATE_FAILED":
            return False

        message = status.get("message") if isinstance(status, dict) else None
        parts = message.get("parts") if isinstance(message, dict) else None
        if not isinstance(parts, list):
            return False

        text_chunks = [str(part.get("text", "")) for part in parts if isinstance(part, dict)]
        combined = " ".join(text_chunks).lower()
        return "service now api is not available" in combined

    @staticmethod
    async def _response_body_bytes(response: Response) -> bytes:
        body = getattr(response, "body", None)
        if body is not None:
            return body if isinstance(body, bytes) else bytes(body)

        chunks: list[bytes] = []
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is None:
            return b""

        async for chunk in body_iterator:
            if isinstance(chunk, bytes):
                chunks.append(chunk)
            else:
                chunks.append(str(chunk).encode("utf-8"))
        return b"".join(chunks)

    @staticmethod
    def _replay_headers(response: Response) -> dict[str, str]:
        headers = dict(response.headers)
        headers.pop("content-length", None)
        headers.pop("transfer-encoding", None)
        return headers

    async def _postprocess_a2a_response(self, request: Request, response: Response) -> Response:
        if request.method != "POST" or not request.url.path.startswith(A2A_MOUNT_PREFIX):
            return response

        body = await self._response_body_bytes(response)
        content_type = (response.headers.get("content-type") or "").lower()

        if (
            response.status_code == 200
            and self._is_servicenow_unavailable_task_failure(body, content_type)
        ):
            try:
                payload = json.loads(body)
            except Exception:
                payload = {"detail": "Service now api is not available"}
            return JSONResponse(content=payload, status_code=503)

        return Response(
            content=body,
            status_code=response.status_code,
            headers=self._replay_headers(response),
            media_type=response.media_type,
        )

    async def dispatch(self, request: Request, call_next) -> Response:
        
        path = request.url.path
        if not path.startswith(A2A_MOUNT_PREFIX):
            return await call_next(request)
        if is_public_a2a_path(path):
            return await call_next(request)
        if not validate_a2a_user_key(request):
            return JSONResponse(
                {
                    "error" : "Unauthorized"
                },
                status_code=401,
            )
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return await call_next(request)
        response = await call_next(request)
        return await self._postprocess_a2a_response(request, response)


def create_a2a_request_handler() -> DefaultRequestHandler:
    agent_card = build_agent_card()
    return DefaultRequestHandler(
        agent_executor=HrAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )


def _prefix_route(route: Route, prefix: str) -> Route:
    normalized = prefix.rstrip("/")
    return Route(
        path=f"{normalized}{route.path}",
        endpoint=route.endpoint,
        methods=route.methods,
    )


def _integrator_routes(prefix: str = "") -> list[Route]:
    normalized = prefix.rstrip("/")
    mount_prefix = normalized or ""

    async def integrator_manifest(_request):
        return JSONResponse(
            build_integrator_manifest(
                base_url=HTTP_CARD_URL,
                mount_prefix=mount_prefix,
            )
        )

    async def serve_proto(_request):
        return FileResponse(
            A2A_PROTO_PATH,
            media_type="application/x-protobuf",
            filename="a2a.proto",
        )

    return [
        Route(
            path=f"{normalized}/integrator.json",
            endpoint=integrator_manifest,
            methods=["GET"],
        ),
        Route(
            path=f"{normalized}/proto/a2a.proto",
            endpoint=serve_proto,
            methods=["GET"],
        ),
    ]


def _auth_routes(prefix: str = "") -> list[Route]:
    normalized = prefix.rstrip("/")

    async def token_exchange(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        try:
            payload = TokenExchangeRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors()}, status_code=422)
        try:
            result = await exchange_a2a_token(request, payload)
        except PermissionError:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        except TokenRateLimitExceeded as exc:
            return JSONResponse(
                {"error": "Too many requests", "retry_after": exc.retry_after},
                status_code=429,
                headers={"Retry-After": str(exc.retry_after)},
            )
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(result)

    async def token_revoke(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        try:
            payload = TokenRevokeRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors()}, status_code=422)
        try:
            result = await revoke_a2a_token(request, payload)
        except PermissionError:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(result)

    return [
        Route(
            path=f"{normalized}/auth/token",
            endpoint=token_exchange,
            methods=["POST"],
        ),
        Route(
            path=f"{normalized}/auth/revoke",
            endpoint=token_revoke,
            methods=["POST"],
        ),
    ]


def _session_routes(prefix: str = "") -> list[Route]:
    normalized = prefix.rstrip("/")

    async def close_session(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        try:
            payload = A2ASessionCloseRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors()}, status_code=422)

        headers = {key.lower(): value for key, value in request.headers.items()}
        try:
            iga = resolve_iga_for_session_close(payload, headers)
            result = await close_a2a_session(
                payload.resolved_session_id,
                iga=iga,
                headers=headers,
            )
        except SessionNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        return JSONResponse(result)

    return [
        Route(
            path=f"{normalized}/sessions/close",
            endpoint=close_session,
            methods=["POST"],
        ),
    ]


def create_a2a_starlette_app() -> Starlette:
    request_handler = create_a2a_request_handler()
    agent_card = build_agent_card()

    async def agent_card_alias(_request):
        return JSONResponse(agent_card_to_dict(agent_card))

    routes = []
    routes.extend(create_agent_card_routes(agent_card))
    routes.append(
        Route(
            path="/agent-card.json",
            endpoint=agent_card_alias,
            methods=["GET"],
        )
    )
    routes.extend(_integrator_routes())
    routes.extend(_auth_routes())
    routes.extend(_session_routes())
    routes.extend(
        create_jsonrpc_routes(
            request_handler,
            "/",
            context_builder=HR_CONTEXT_BUILDER,
            enable_v0_3_compat=True,
        )
    )
    app = Starlette(routes=routes)
    app.add_middleware(A2AAuthMiddleware)
    return app


def register_a2a_on_fastapi(fastapi_app) -> None:
    """Attach A2A routes directly on FastAPI (more reliable on Azure than mount)."""
    from fastapi import HTTPException, Request

    request_handler = create_a2a_request_handler()
    agent_card = build_agent_card()

    async def agent_card_alias(_request):
        return JSONResponse(agent_card_to_dict(agent_card))

    async def a2a_health(_request):
        return JSONResponse({"status": "ok", "a2a": True})

    async def close_session_endpoint(request: Request, payload: A2ASessionCloseRequest):
        headers = {key.lower(): value for key, value in request.headers.items()}
        try:
            iga = resolve_iga_for_session_close(payload, headers)
            return await close_a2a_session(
                payload.resolved_session_id,
                iga=iga,
                headers=headers,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def token_exchange_endpoint(request: Request, payload: TokenExchangeRequest):
        try:
            return await exchange_a2a_token(request, payload)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail="Unauthorized") from exc
        except TokenRateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail="Too many requests",
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def token_revoke_endpoint(request: Request, payload: TokenRevokeRequest):
        try:
            return await revoke_a2a_token(request, payload)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail="Unauthorized") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    card_routes = [
        _prefix_route(route, A2A_MOUNT_PREFIX)
        for route in create_agent_card_routes(agent_card)
    ]
    card_routes.append(
        Route(
            path=f"{A2A_MOUNT_PREFIX}/agent-card.json",
            endpoint=agent_card_alias,
            methods=["GET"],
        )
    )
    card_routes.append(
        Route(
            path=f"{A2A_MOUNT_PREFIX}/health",
            endpoint=a2a_health,
            methods=["GET"],
        )
    )
    card_routes.extend(_integrator_routes(A2A_MOUNT_PREFIX))

    jsonrpc_routes = [
        _prefix_route(route, A2A_MOUNT_PREFIX)
        for route in create_jsonrpc_routes(
            request_handler,
            "/",
            context_builder=HR_CONTEXT_BUILDER,
            enable_v0_3_compat=True,
        )
    ]

    add_a2a_routes_to_fastapi(
        fastapi_app,
        agent_card_routes=card_routes,
        jsonrpc_routes=jsonrpc_routes,
    )
    fastapi_app.add_api_route(
        f"{A2A_MOUNT_PREFIX}/sessions/close",
        close_session_endpoint,
        methods=["POST"],
        tags=["a2a"],
    )
    fastapi_app.add_api_route(
        f"{A2A_MOUNT_PREFIX}/auth/token",
        token_exchange_endpoint,
        methods=["POST"],
        tags=["a2a"],
    )
    fastapi_app.add_api_route(
        f"{A2A_MOUNT_PREFIX}/auth/revoke",
        token_revoke_endpoint,
        methods=["POST"],
        tags=["a2a"],
    )
    fastapi_app.add_middleware(A2AAuthMiddleware)