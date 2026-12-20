"""
Standalone A2A gRPC server for the HR orchestrator.

Run separately from the deployed FastAPI app:
    python -m app.a2a.grpc_server

Does not modify or replace /api/chat/stream.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

import uvicorn

from app.a2a.agent_card import A2A_GRPC_PORT, A2A_HTTP_PORT
from app.a2a.grpc_runtime import run_grpc_server
from app.a2a.routes import create_a2a_request_handler, create_a2a_starlette_app
from app.services.chat_store import chat_store
from app.services.memory_service import memory_service

logger = logging.getLogger(__name__)


async def _init_services() -> None:
    await chat_store.init()
    await memory_service.init()


async def _run_agent_card_http(_request_handler, port: int) -> None:
    app = create_a2a_starlette_app()
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    logger.info("A2A agent card HTTP server listening on 0.0.0.0:%s", port)
    await server.serve()


async def main_async(grpc_port: int, http_port: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    await _init_services()

    create_a2a_request_handler()

    await asyncio.gather(
        run_grpc_server(grpc_port),
        _run_agent_card_http(None, http_port),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HR orchestrator as an A2A gRPC server.")
    parser.add_argument("--grpc-port", type=int, default=A2A_GRPC_PORT)
    parser.add_argument("--http-port", type=int, default=A2A_HTTP_PORT)
    args = parser.parse_args()

    try:
        asyncio.run(main_async(args.grpc_port, args.http_port))
    except KeyboardInterrupt:
        logger.info("A2A server stopped.")


if __name__ == "__main__":
    main()