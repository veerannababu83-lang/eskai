"""HTTP and gRPC ServerCallContext builders with JWT / legacy identity support."""

from __future__ import annotations

import grpc.aio
from starlette.requests import Request

from a2a.auth.user import UnauthenticatedUser, User
from a2a.extensions.common import HTTP_EXTENSION_HEADER, get_requested_extensions
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers.grpc_handler import DefaultGrpcServerCallContextBuilder
from a2a.server.routes.common import ServerCallContextBuilder

from app.a2a.hr_identity import IdentityResolutionError, resolve_employee_identity


class HrServerCallContextBuilder(ServerCallContextBuilder):
    """Build JSON-RPC ServerCallContext with validated employee identity."""

    def build(self, request: Request) -> ServerCallContext:
        headers = {key.lower(): value for key, value in request.headers.items()}
        state: dict = {"headers": dict(request.headers)}
        try:
            identity = resolve_employee_identity(headers)
            state.update(identity)
        except IdentityResolutionError as exc:
            state["identity_error"] = str(exc)
        return ServerCallContext(
            user=UnauthenticatedUser(),
            state=state,
            requested_extensions=get_requested_extensions(
                request.headers.getlist(HTTP_EXTENSION_HEADER)
            ),
        )


class HrGrpcServerCallContextBuilder(DefaultGrpcServerCallContextBuilder):
    """Extract validated employee identity from gRPC metadata."""

    def build(self, context: grpc.aio.ServicerContext) -> ServerCallContext:
        server_context = super().build(context)
        metadata = _metadata_pairs(context)
        try:
            identity = resolve_employee_identity(metadata)
            server_context.state.update(identity)
        except IdentityResolutionError as exc:
            server_context.state["identity_error"] = str(exc)
        return server_context

    def build_user(self, context: grpc.aio.ServicerContext) -> User:
        return UnauthenticatedUser()


def _metadata_pairs(context: grpc.aio.ServicerContext) -> dict[str, str]:
    metadata = context.invocation_metadata()
    if not metadata:
        return {}

    values: dict[str, str] = {}
    for entry_key, entry_value in metadata:
        if isinstance(entry_value, bytes):
            values[entry_key.lower()] = entry_value.decode("utf-8")
        else:
            values[entry_key.lower()] = str(entry_value)
    return values