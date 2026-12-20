from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"
DATA_DIR = BASE_DIR / "data"

# Supported Azure OpenAI api-version values (classic deployment endpoint)
SUPPORTED_AZURE_API_VERSIONS = (
    "2024-12-01-preview",
    "2024-10-21",
    "2024-08-01-preview",
    "2024-06-01",
    "2025-03-01-preview",
)


def normalize_azure_endpoint(endpoint: str) -> str:
    """
    Normalize Azure / Foundry endpoints for chat completions.

    Accepts:
    - https://resource.openai.azure.com/
    - https://resource.services.ai.azure.com/
    - https://resource.services.ai.azure.com/api/projects/project-name  (Foundry project URL)
    """
    value = endpoint.strip().rstrip("/")

    # Foundry project URL -> resource base
    if "/api/projects/" in value:
        value = value.split("/api/projects/")[0].rstrip("/")

    parsed = urlparse(value)
    host = parsed.netloc

    # Prefer classic OpenAI resource hostname when using Foundry host
    if host.endswith(".services.ai.azure.com"):
        resource = host.removesuffix(".services.ai.azure.com")
        return f"https://{resource}.openai.azure.com/"

    if host.endswith(".openai.azure.com"):
        return f"https://{host}/"

    # Fallback: return as-is with trailing slash
    return f"{value}/"


def normalize_azure_api_version(api_version: str) -> str:
    """Map invalid/custom values to a supported Azure OpenAI api-version."""
    value = api_version.strip()
    if value in SUPPORTED_AZURE_API_VERSIONS:
        return value
    # Foundry portal sometimes shows bare dates — use a stable preview version
    return "2024-12-01-preview"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Azure Foundry / Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4o-mini"
    azure_openai_api_version: str = "2024-12-01-preview"
    # Set true for Foundry OpenAI v1 endpoint (no api-version query param)
    azure_openai_use_v1: bool = False

    # App
    app_name: str = "HR Assistant"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    database_path: str = str(BASE_DIR / "sessions.db")

    # Azure Cosmos DB (chat, memory, analytics)
    cosmos_endpoint: str = ""
    cosmos_key: str = ""
    cosmos_database: str = "hr_assistant"
    cosmos_container: str = "hr_data"
    # Shared RU/s for the database (free tier: max 1000 RU/s per account).
    # One container shares this pool — safe default is 400 RU/s.
    cosmos_throughput: int = 400

    @property
    def cosmos_throughput_resolved(self) -> int:
        """Clamp to Cosmos free-tier limits (400 min, 1000 max per account)."""
        return min(max(self.cosmos_throughput, 400), 1000)

    # Embeddings for semantic / episodic memory search
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    # Policy RAG — text-embedding-3-large + Azure AI Search
    azure_openai_policy_embedding_deployment: str = "text-embedding-3-large"
    azure_openai_policy_chat_deployment: str = ""
    policy_embedding_dimensions: int = 3072
    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""
    azure_search_index: str = "hr-policies"
    azure_search_api_version: str = "2024-07-01"
    policy_rag_top_k: int = 10
    policy_rag_max_tokens: int = 1500
    policy_chunk_max_chars: int = 1200
    policy_rephrase_max_tokens: int = 120
    policy_flow_timing: bool = True
    policy_search_cache_ttl_seconds: int = 120

    # Prompt-injection guardrails
    guardrails_enabled: bool = True
    guardrails_max_message_chars: int = 4000

    # HR data: HTTP API or SAP (local JSON fallback removed)
    # Set HR_DATA_BACKEND=sap to use SAP SuccessFactors for leave balance + holidays
    hr_data_backend: str = "sap"
    hr_data_api_base_url: str = ""
    hr_data_api_key: str = ""
    hr_data_api_timeout: float = 30.0
    # SAP HR data URLs (used when HR_DATA_BACKEND=sap)
    sap_leave_balance_api_url: str = ""   # SAP_LEAVE_BALANCE_API_URL
    sap_holiday_api_url: str = ""          # SAP_HOLIDAY_API_URL
    sap_holiday_assignment_id: str = ""   # SAP_HOLIDAY_ASSIGNMENT_ID (optional)
    sap_holiday_year: int = 2026   # SAP_HOLIDAY_YEAR (optional)

    # User profile: local JSON or SAP (SAML IDP → bearer token → OData)
    user_backend: str = "sap"
    # New SAML-based SAP auth (matches sap_service.py / sap_user_service.py)
    sap_idp_url: str = ""           # SAP_IDP_URL
    sap_token_url: str = ""         # SAP_TOKEN_URL
    sap_user_info_url: str = ""     # SAP_USER_INFO_URL
    sap_client_id: str = ""         # SAP_CLIENT_ID
    sap_company_id: str = ""        # SAP_COMPANY_ID
    sap_private_key: str = ""       # SAP_PRIVATE_KEY
    sap_base_token: str = ""        # SAP_BASE_TOKEN
    sap_user_key: str = ""          # SAP_USER_KEY
    sap_manager_api_url: str = ""   # SAP_MANAGER_API_URL (optional)
    sap_api_timeout: float = 30.0

    # Rate limiting (in-memory per server process)
    rate_limit_enabled: bool = True
    rate_limit_chat_per_minute: int = 20
    rate_limit_api_per_minute: int = 120
    rate_limit_upload_per_hour: int = 10
    # Max size (bytes) for a single SLT nominee document upload — 1 MB
    max_upload_size_bytes: int = 1 * 1024 * 1024

    # Memory layer limits
    memory_short_term_limit: int = 20
    memory_semantic_limit: int = 10
    memory_episodic_limit: int = 10
    memory_search_candidate_limit: int = 50

    # LLM behavior
    temperature: float = 1
    max_completion_tokens: int = 2048

    # Azure Foundry Voice Live (real-time voice agent)
    azure_voicelive_enabled: bool = False
    azure_voicelive_endpoint: str = ""
    azure_voicelive_api_key: str = ""
    azure_voicelive_api_version: str = "2025-10-01"
    azure_voicelive_model: str = "gpt-4.1"
    azure_voicelive_voice: str = "en-IN-NeerjaNeural"
    azure_voicelive_sample_rate: int = 24000
    # Optional: connect to a Foundry portal voice agent instead of raw model
    azure_voicelive_agent_name: str = ""
    azure_voicelive_project_name: str = ""
    azure_voicelive_agent_version: str = ""
    voice_backend: str = "browser"  # browser | azure

    # Sarvam speech
    sarvam_api_key: str = ""
    sarvam_tts_speaker: str = "priya"
    
    # Swagger UI (for /docs and /redoc)
    SWAGGER_UI_BUNDLE_URL: ClassVar[str] = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"
    SWAGGER_UI_PRESET_URL: ClassVar[str] = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-standalone-preset.js"
    SWAGGER_UI_CSS_URL: ClassVar[str] = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css"
    SWAGGER_JS_URL: ClassVar[str] = "/docs-assets/swagger-ui-bundle.js"
    SWAGGER_CSS_URL: ClassVar[str] = "/docs-assets/swagger-ui.css"
    SWAGGER_FAVICON_URL: ClassVar[str] = "https://fastapi.tiangolo.com/img/favicon.png"
    
    RSA_PRIVATE_KEY: str = ""
    RSA_PUBLIC_KEY: str = ""
    @property
    def use_hr_data_api(self) -> bool:
        return self.hr_data_backend.strip().lower() == "api" and bool(
            self.hr_data_api_base_url.strip()
        )

    @property
    def use_sap_hr_data(self) -> bool:
        """True when HR_DATA_BACKEND=sap and at least one SAP HR URL is configured."""
        return self.hr_data_backend.strip().lower() == "sap" and bool(
            self.sap_leave_balance_api_url.strip() or self.sap_holiday_api_url.strip()
        )

    @property
    def use_sap_user(self) -> bool:
        return self.user_backend.strip().lower() == "sap" and bool(
            self.sap_idp_url.strip()
            and self.sap_token_url.strip()
            and self.sap_user_info_url.strip()
        )

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def use_azure(self) -> bool:
        if not (self.azure_openai_endpoint and self.azure_openai_api_key):
            return False
        placeholders = ("your-resource", "your-api-key", "changeme")
        return not any(p in self.azure_openai_endpoint.lower() for p in placeholders) and not any(
            p in self.azure_openai_api_key.lower() for p in placeholders
        )

    @property
    def use_cosmos(self) -> bool:
        if not (self.cosmos_endpoint and self.cosmos_key):
            return False
        placeholders = ("your-cosmos", "your-key", "changeme")
        return not any(p in self.cosmos_endpoint.lower() for p in placeholders) and not any(
            p in self.cosmos_key.lower() for p in placeholders
        )

    @property
    def use_azure_search(self) -> bool:
        if not (self.azure_search_endpoint and self.azure_search_api_key):
            return False
        placeholders = ("your-search", "your-key", "changeme")
        return not any(p in self.azure_search_endpoint.lower() for p in placeholders) and not any(
            p in self.azure_search_api_key.lower() for p in placeholders
        )

    @property
    def azure_openai_endpoint_resolved(self) -> str:
        return normalize_azure_endpoint(self.azure_openai_endpoint)

    @property
    def azure_openai_api_version_resolved(self) -> str:
        if self.azure_openai_use_v1:
            return "2024-12-01-preview"
        return normalize_azure_api_version(self.azure_openai_api_version)

    @property
    def azure_voicelive_endpoint_resolved(self) -> str:
        raw = (self.azure_voicelive_endpoint or self.azure_openai_endpoint).strip().rstrip("/")
        if "/api/projects/" in raw:
            raw = raw.split("/api/projects/")[0].rstrip("/")
        return raw

    @property
    def azure_voicelive_api_key_resolved(self) -> str:
        return self.azure_voicelive_api_key or self.azure_openai_api_key

    @property
    def use_azure_voicelive(self) -> bool:
        if not self.azure_voicelive_enabled:
            return False
        key = self.azure_voicelive_api_key_resolved
        endpoint = self.azure_voicelive_endpoint_resolved
        if not key or not endpoint:
            return False
        placeholders = ("your-api-key", "changeme", "your-resource")
        return not any(p in key.lower() for p in placeholders) and not any(
            p in endpoint.lower() for p in placeholders
        )

    @property
    def voice_backend_resolved(self) -> str:
        if self.use_azure_voicelive and self.voice_backend.strip().lower() == "azure":
            return "azure"
        return "browser"

    @property
    def azure_openai_v1_base_url(self) -> str:
        """Foundry / Azure OpenAI v1 base URL (no api-version parameter)."""
        base = self.azure_openai_endpoint.strip().rstrip("/")
        if "/api/projects/" in base:
            base = base.split("/api/projects/")[0].rstrip("/")
        if base.endswith("/openai/v1"):
            return f"{base}/"
        if ".openai.azure.com" in base and not base.endswith("/openai/v1"):
            return f"{base.rstrip('/')}/openai/v1/"
        if ".services.ai.azure.com" in base:
            return f"{base}/openai/v1/"
        return f"{base}/openai/v1/"

    @property
    def policy_chat_deployment_resolved(self) -> str:
        return (self.azure_openai_policy_chat_deployment or self.azure_openai_deployment).strip()


settings = Settings()
