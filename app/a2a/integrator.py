"""Integrator-facing discovery document for proto, reflection, and auth."""

from __future__ import annotations

import os

from app.a2a.agent_card import HTTP_CARD_URL
from app.a2a.auth import A2A_API_KEY_HEADER, a2a_api_key_required
from app.a2a.grpc_runtime import (
    AZURE_GRPC_PORT_ENV,
    DEFAULT_AZURE_GRPC_PORT,
    resolve_grpc_listen_port,
    resolve_public_grpc_url,
)
from app.a2a.token_config import (
    A2A_ALLOW_LEGACY_IGA,
    A2A_JWT_TTL_SECONDS,
    jwt_required_for_messages,
    token_exchange_configured,
)

A2A_PUBLIC_HOST = os.getenv("A2A_PUBLIC_HOST", "localhost").strip()
A2A_GRPC_PORT = int(os.getenv("A2A_GRPC_PORT", "50051"))
A2A_SPEC_PROTO_URL = (
    "https://raw.githubusercontent.com/a2aproject/A2A/main/specification/a2a.proto"
)


def build_integrator_manifest(
    base_url: str | None = None,
    mount_prefix: str = "/a2a",
) -> dict:
    """JSON manifest integrators can fetch alongside the Agent Card."""
    root = (base_url or HTTP_CARD_URL).rstrip("/")
    prefix = mount_prefix.rstrip("/")

    def route_path(suffix: str) -> str:
        return f"{root}{prefix}{suffix}" if prefix else f"{root}{suffix}"

    auth_section: dict = {
        "api_key": {
            "enabled": a2a_api_key_required(),
            "header": A2A_API_KEY_HEADER,
            "note": (
                "Integrator machine identity for token exchange and optional message calls. "
                "Send on POST /a2a/auth/token and POST /a2a/auth/revoke."
            ),
        },
        "employee_access_token": {
            "enabled": token_exchange_configured(),
            "required_for_messages": jwt_required_for_messages(),
            "legacy_iga_allowed": A2A_ALLOW_LEGACY_IGA,
            "obtain": {
                "method": "POST",
                "url": route_path("/auth/token"),
                "description": (
                    "Server-to-server token exchange. Integrator backend sends a signed "
                    "employee_assertion; HR backend returns a short-lived Bearer token. "
                    "IGA is resolved internally — never send raw IGA on agent-to-agent calls."
                ),
                "request_body": {
                    "employee_assertion": "<JWT from corporate IdP or integrator>",
                },
                "response": {
                    "access_token": "<opaque Bearer JWT>",
                    "token_type": "Bearer",
                    "expires_in": A2A_JWT_TTL_SECONDS,
                },
            },
            "use_on_messages": {
                "header": "Authorization: Bearer <access_token>",
                "grpc_metadata": ("authorization", "Bearer <access_token>"),
                "note": "Do not include raw IGA in metadata when JWT mode is enabled.",
            },
            "revoke": {
                "method": "POST",
                "url": route_path("/auth/revoke"),
                "body": {"access_token": "<token-to-revoke>"},
            },
        },
        "legacy_employee_identity": {
            "deprecated": jwt_required_for_messages(),
            "allowed": A2A_ALLOW_LEGACY_IGA,
            "http_jsonrpc": {
                "location": "params.metadata",
                "keys": ["iga"],
            },
            "grpc": {
                "location": "request metadata",
                "keys": ["iga", "x-iga"],
            },
            "note": (
                "Legacy direct IGA exchange. Disabled in production when "
                "A2A_ALLOW_LEGACY_IGA=false."
            ),
        },
        "protocol_headers": {
            "Content-Type": "application/json",
            "A2A-Version": "1.0",
        },
        "streaming_headers": {
            "Accept": "text/event-stream",
            "note": "Required in addition to protocol_headers for SendStreamingMessage.",
        },
    }

    message_headers = {
        **auth_section["protocol_headers"],
    }
    if token_exchange_configured():
        message_headers["Authorization"] = "Bearer <access_token-from-/auth/token>"

    message_metadata: dict[str, str] = {}
    if not jwt_required_for_messages() or A2A_ALLOW_LEGACY_IGA:
        message_metadata = {"iga": "IGA12345"}

    message_params_base = {
        "message": {
            "messageId": "msg-1",
            "role": "ROLE_USER",
            "parts": [{"text": "What is my leave balance?"}],
        },
    }
    if message_metadata:
        message_params_base["metadata"] = message_metadata

    return {
        "agent": "6Eskai HR Assistant",
        "a2a_protocol_version": "1.0",
        "discovery": {
            "agent_card": route_path("/agent-card.json"),
            "integrator_manifest": route_path("/integrator.json"),
            "health": route_path("/health"),
            "token_exchange": route_path("/auth/token"),
            "token_revoke": route_path("/auth/revoke"),
            "session_close": route_path("/sessions/close"),
        },
        "protobuf": {
            "served_url": route_path("/proto/a2a.proto"),
            "official_spec_url": A2A_SPEC_PROTO_URL,
            "package": "lf.a2a.v1",
            "service": "A2AService",
            "note": (
                "The served copy matches the official A2A specification. "
                "It imports google/api/*.proto; use buf or protoc include paths from "
                "googleapis when generating clients."
            ),
        },
        "grpc": {
            "public_url": resolve_public_grpc_url(),
            "internal_listen_port": resolve_grpc_listen_port(),
            "azure_configuration": {
                "required_app_setting": {
                    "name": AZURE_GRPC_PORT_ENV,
                    "value": str(DEFAULT_AZURE_GRPC_PORT),
                },
                "portal_settings": [
                    "HTTP version = 2.0",
                    "HTTP 2.0 Proxy = gRPC only",
                ],
                "client_connect": {
                    "host": A2A_PUBLIC_HOST or "<your-app-name>.azurewebsites.net",
                    "port": 443,
                    "tls": True,
                    "note": (
                        "External gRPC clients connect to the App Service hostname on "
                        "port 443 with TLS. Azure forwards HTTP/2 gRPC traffic to "
                        f"{AZURE_GRPC_PORT_ENV} inside the container."
                    ),
                },
            },
            "server_reflection": {
                "enabled": resolve_grpc_listen_port() is not None,
                "note": (
                    "Enabled when gRPC is running (HTTP20_ONLY_PORT set on Azure). "
                    "Use grpcurl with -insecure is NOT valid for Azure; use TLS."
                ),
            },
            "example_metadata": [
                ("authorization", "Bearer <access_token-from-/auth/token>"),
                (A2A_API_KEY_HEADER.lower(), "<api-key-if-configured>"),
            ],
            "example_grpcurl": (
                "grpcurl "
                "<your-app-name>.azurewebsites.net:443 "
                "lf.a2a.v1.A2AService/SendMessage"
            ),
        },
        "jsonrpc": {
            "url": route_path("/"),
            "transport": "HTTPS JSON-RPC (alternate) + gRPC over HTTPS/HTTP2 on :443 (primary on Azure)",
            "required_headers": auth_section["protocol_headers"],
            "streaming_headers": auth_section["streaming_headers"],
            "methods_v1": [
                "SendMessage",
                "SendStreamingMessage",
                "GetTask",
                "ListTasks",
            ],
            "methods_v0_3_compat": [
                "message/send",
                "message/stream",
                "tasks/get",
            ],
            "methods_unsupported": [
                "CancelTask",
                "tasks/cancel",
            ],
            "task_store_note": (
                "GetTask and ListTasks use an in-memory task store. Task history is "
                "lost on server restart. Long-term conversation history is persisted "
                "via contextId/session, not via GetTask."
            ),
            "example_requests": {
                "send_message": {
                    "description": "Non-streaming message (full response)",
                    "headers": message_headers,
                    "body": {
                        "jsonrpc": "2.0",
                        "id": "1",
                        "method": "SendMessage",
                        "params": message_params_base,
                    },
                },
                "send_streaming_message": {
                    "description": "Streaming message (recommended)",
                    "headers": {
                        **message_headers,
                        "Accept": "text/event-stream",
                    },
                    "body": {
                        "jsonrpc": "2.0",
                        "id": "2",
                        "method": "SendStreamingMessage",
                        "params": {
                            **message_params_base,
                            "message": {
                                "messageId": "msg-2",
                                "role": "ROLE_USER",
                                "parts": [{"text": "Show upcoming holidays"}],
                            },
                        },
                    },
                },
                "follow_up_message": {
                    "description": "Multi-turn — reuse contextId from a prior response",
                    "headers": message_headers,
                    "body": {
                        "jsonrpc": "2.0",
                        "id": "3",
                        "method": "SendMessage",
                        "params": {
                            **message_params_base,
                            "message": {
                                "messageId": "msg-3",
                                "contextId": "<context-id-from-previous-response>",
                                "role": "ROLE_USER",
                                "parts": [{"text": "What about October?"}],
                            },
                        },
                    },
                },
                "get_task": {
                    "description": "Poll status of an in-flight or completed task",
                    "headers": auth_section["protocol_headers"],
                    "body": {
                        "jsonrpc": "2.0",
                        "id": "4",
                        "method": "GetTask",
                        "params": {
                            "id": "<task-id-from-send-response>",
                        },
                    },
                },
                "list_tasks": {
                    "description": "List tasks, optionally filtered by conversation contextId",
                    "headers": auth_section["protocol_headers"],
                    "body": {
                        "jsonrpc": "2.0",
                        "id": "5",
                        "method": "ListTasks",
                        "params": {
                            "contextId": "<optional-context-id>",
                        },
                    },
                },
            },
            # Backward-compatible alias for older integrator clients
            "example_request": {
                "jsonrpc": "2.0",
                "id": "1",
                "method": "SendMessage",
                "params": message_params_base,
            },
        },
        "authentication_and_metadata": auth_section,
        "session_management": {
            "context_id": {
                "description": (
                    "Reuse contextId from SendMessage responses to continue a "
                    "multi-turn conversation. Maps to the backend chat session."
                ),
                "field_names": ["contextId", "session_id"],
            },
            "close_session": {
                "method": "POST",
                "url": route_path("/sessions/close"),
                "headers": message_headers if token_exchange_configured() else auth_section["protocol_headers"],
                "body": {
                    "contextId": "<context-id-from-conversation>",
                    **({"iga": "IGA12345"} if not jwt_required_for_messages() or A2A_ALLOW_LEGACY_IGA else {}),
                },
                "response": {
                    "session_id": "<same-as-contextId>",
                    "contextId": "<same-as-contextId>",
                    "status": "closed",
                },
                "note": (
                    "Call when the integrator ends a conversation thread. "
                    "Closed sessions reject further messages on that contextId."
                ),
            },
        },
    }