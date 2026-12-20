"""
Azure App Service entrypoint: existing FastAPI app + A2A on the same port.

Use this instead of app.main:app when deploying to Azure App Service:

    uvicorn app.a2a.combined_entrypoint:app --host 0.0.0.0 --port 8000

A2A endpoints (same host/port as your API):
  GET  https://<your-app>.azurewebsites.net/a2a/.well-known/agent-card.json
  GET  https://<your-app>.azurewebsites.net/a2a/agent-card.json   (alias)
  GET  https://<your-app>.azurewebsites.net/a2a/health            (quick check)
  POST https://<your-app>.azurewebsites.net/a2a/
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from app.a2a.grpc_runtime import resolve_grpc_listen_port, run_grpc_background
from app.a2a.routes import A2A_MOUNT_PREFIX, register_a2a_on_fastapi
from app.main import app, lifespan as main_lifespan

logger = logging.getLogger(__name__)

_grpc_task = None

UVICORN_COMMAND = (
    "uvicorn app.a2a.combined_entrypoint:app --host 0.0.0.0 --port 8000"
)
BUILD_TAG = os.getenv("A2A_BUILD_TAG", os.getenv("WEBSITE_SITE_NAME", "local"))


def _startup_banner() -> str:
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        f"HR BACKEND STARTUP | entrypoint=combined_entrypoint | "
        f"build={BUILD_TAG} | started_at={started_at}"
    )


def _log_startup() -> None:
    banner = _startup_banner()
    lines = [
        "=" * 72,
        banner,
        f"Startup command: {UVICORN_COMMAND}",
        "A2A routes:",
        f"  GET  {A2A_MOUNT_PREFIX}/health",
        f"  GET  {A2A_MOUNT_PREFIX}/agent-card.json",
        f"  GET  {A2A_MOUNT_PREFIX}/.well-known/agent-card.json",
        f"  GET  {A2A_MOUNT_PREFIX}/integrator.json",
        f"  GET  {A2A_MOUNT_PREFIX}/proto/a2a.proto",
        f"  POST {A2A_MOUNT_PREFIX}/auth/token",
        f"  POST {A2A_MOUNT_PREFIX}/auth/revoke",
        f"  POST {A2A_MOUNT_PREFIX}/sessions/close",
        f"  POST {A2A_MOUNT_PREFIX}/",
    ]
    grpc_port = resolve_grpc_listen_port()
    if grpc_port:
        lines.insert(-1, f"  gRPC :{grpc_port} (HTTP/2, Azure HTTP20_ONLY_PORT)")
    lines.extend([
        "=" * 72,
    ])
    message = "\n".join(lines)
    
    logger.warning(banner)
    logger.warning("Startup command: %s", UVICORN_COMMAND)


_log_startup()
register_a2a_on_fastapi(app)
logger.warning("A2A routes registered on FastAPI app (%s)", A2A_MOUNT_PREFIX)


async def _run_grpc_background_safe(port: int) -> None:
    try:
        await run_grpc_background(port)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("A2A gRPC server failed on port %s", port)


@asynccontextmanager
async def combined_lifespan(fastapi_app):
    """Run main startup (Cosmos, etc.) then gRPC; FastAPI 0.136+ ignores on_event."""
    global _grpc_task
    async with main_lifespan(fastapi_app):
        grpc_port = resolve_grpc_listen_port()
        if grpc_port is not None:
            _grpc_task = asyncio.create_task(_run_grpc_background_safe(grpc_port))
            logger.warning(
                "A2A gRPC enabled on port %s (public URL from Agent Card GRPC interface)",
                grpc_port,
            )
        
           
        # if _grpc_task is None:
        #     return

        try:
            yield
        finally:
            if _grpc_task is not None:
                _grpc_task.cancel()
                try:
                    await _grpc_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("Error while stopping A2A gRPC server")
                _grpc_task = None
 

app.router.lifespan_context = combined_lifespan