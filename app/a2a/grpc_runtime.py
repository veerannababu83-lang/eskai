"""Shared A2A gRPC server startup (standalone and Azure combined modes)."""

from __future__ import annotations

import asyncio
import logging
import os

import grpc.aio

from a2a.server.request_handlers import DefaultRequestHandler, GrpcHandler
from a2a.types import a2a_pb2_grpc

from app.a2a.hr_context_builder import HrGrpcServerCallContextBuilder

logger = logging.getLogger(__name__)

AZURE_GRPC_PORT_ENV = "HTTP20_ONLY_PORT"
DEFAULT_AZURE_GRPC_PORT = 8585


def resolve_grpc_listen_port() -> int | None:
    """Return the gRPC listen port when gRPC should run in this process."""
    azure_port = os.getenv(AZURE_GRPC_PORT_ENV, "").strip()
    if azure_port:
        return int(azure_port)

    enabled = os.getenv("A2A_GRPC_ENABLED", "").strip().lower()
    if enabled in {"1", "true", "yes", "on"}:
        return int(os.getenv("A2A_GRPC_PORT", str(DEFAULT_AZURE_GRPC_PORT)))
    return None


def resolve_public_grpc_url() -> str:
    """Host:port shown in the Agent Card for external gRPC clients."""
    explicit = os.getenv("A2A_GRPC_URL", "").strip()
    if explicit:
        return explicit

    host = os.getenv("A2A_PUBLIC_HOST", "localhost").strip()
    if os.getenv(AZURE_GRPC_PORT_ENV, "").strip():
        return f"{host}:443"
    return f"{host}:{os.getenv('A2A_GRPC_PORT', '50051')}"


async def run_grpc_server(port: int, *, wait_for_termination: bool = True) -> grpc.aio.Server:
    from grpc_reflection.v1alpha import reflection

    from a2a.types import a2a_pb2

    from app.a2a.routes import create_a2a_request_handler

    request_handler = create_a2a_request_handler()
    server = grpc.aio.server()
    a2a_pb2_grpc.add_A2AServiceServicer_to_server(
        GrpcHandler(
            request_handler=request_handler,
            context_builder=HrGrpcServerCallContextBuilder(),
        ),
        server,
    )
    service_name = a2a_pb2.DESCRIPTOR.services_by_name["A2AService"].full_name
    reflection.enable_server_reflection((service_name, reflection.SERVICE_NAME), server)
    bind_address = f"[::]:{port}"
    server.add_insecure_port(bind_address)
    await server.start()
    logger.warning(
        "A2A gRPC server listening on %s (reflection enabled for %s)",
        bind_address,
        service_name,
    )
    if wait_for_termination:
        await server.wait_for_termination()
    return server


async def run_grpc_background(port: int) -> None:
    """Run gRPC until cancelled (for combined FastAPI + gRPC on Azure)."""
    server = await run_grpc_server(port, wait_for_termination=False)
    try:
        await server.wait_for_termination()
    except asyncio.CancelledError:
        logger.info("Stopping A2A gRPC server...")
        await server.stop(grace=5)
        raise