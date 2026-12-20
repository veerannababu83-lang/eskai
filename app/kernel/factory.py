from openai import AsyncOpenAI
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.kernel import Kernel

from app.config import settings

_chat_service: AzureChatCompletion | None = None
_v1_client: AsyncOpenAI | None = None
_kernel: Kernel | None = None


def get_v1_client() -> AsyncOpenAI | None:
    """Foundry OpenAI v1 client — no api-version parameter."""
    global _v1_client
    if not settings.use_azure or not settings.azure_openai_use_v1:
        return None
    if _v1_client is None:
        _v1_client = AsyncOpenAI(
            base_url=settings.azure_openai_v1_base_url,
            api_key=settings.azure_openai_api_key,
        )
    return _v1_client


def get_chat_service() -> AzureChatCompletion | None:
    global _chat_service
    if not settings.use_azure or settings.azure_openai_use_v1:
        return None
    if _chat_service is None:
        _chat_service = AzureChatCompletion(
            deployment_name=settings.azure_openai_deployment,
            endpoint=settings.azure_openai_endpoint_resolved,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version_resolved,
        )
    return _chat_service


def get_kernel() -> Kernel:
    global _kernel
    if _kernel is None:
        _kernel = Kernel()
        service = get_chat_service()
        if service:
            _kernel.add_service(service)
    return _kernel


def reset_clients() -> None:
    """Reset cached clients (useful after config changes)."""
    global _chat_service, _v1_client, _kernel
    _chat_service = None
    _v1_client = None
    _kernel = None
