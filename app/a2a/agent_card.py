import os

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    APIKeySecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)

from app.a2a.auth import A2A_API_KEY_HEADER, a2a_api_key_required
from app.a2a.grpc_runtime import resolve_public_grpc_url
from app.a2a.token_config import jwt_required_for_messages, token_exchange_configured

A2A_PUBLIC_HOST = os.getenv("A2A_PUBLIC_HOST", "localhost").strip()
A2A_GRPC_PORT = int(os.getenv("A2A_GRPC_PORT", "50051"))
A2A_HTTP_PORT = int(os.getenv("A2A_HTTP_PORT", "8010"))

GRPC_URL = resolve_public_grpc_url()
HTTP_CARD_URL = os.getenv(
    "A2A_HTTP_CARD_URL",
    f"http://{A2A_PUBLIC_HOST}:{A2A_HTTP_PORT}",
).rstrip("/")


def build_agent_card() -> AgentCard:
    skills = [
        AgentSkill(
            id="leave",
            name="Leave",
            description="Leave balance.",
            tags=["leave", "hr"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
            examples=["What is my leave balance?"],
        ),
        AgentSkill(
            id="holiday",
            name="Holidays",
            description="Company and regional holiday calendar.",
            tags=["holiday", "hr"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
            examples=["Show upcoming holidays", "Holidays in October"],
        ),
        AgentSkill(
            id="policy",
            name="HR Policies",
            description="Search and explain HR policy documents.",
            tags=["policy", "hr"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
            examples=["What is the travel policy?", "Domestic travel insurance coverage"],
        ),
        # AgentSkill(
        #     id="slt",
        #     name="SLT Nominees",
        #     description="Staff Leisure Travel nominee management.",
        #     tags=["slt", "travel", "hr"],
        #     input_modes=["text/plain"],
        #     output_modes=["text/plain"],
        #     examples=["Who are my SLT nominees?", "Add SLT nominee"],
        # ),
        # AgentSkill(
        #     id="servicenow",
        #     name="ServiceNow",
        #     description="Employee ServiceNow ticket lookup.",
        #     tags=["servicenow", "tickets", "hr"],
        #     input_modes=["text/plain"],
        #     output_modes=["text/plain"],
        #     examples=["Show my open tickets", "ServiceNow ticket status"],
        # ),
        AgentSkill(
            id="ot",
            name="Overtime",
            description="Overtime records and requests.",
            tags=["overtime", "ot", "hr"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
            examples=["What is my overtime balance?", "Request overtime for last week"],
        ),
    ]

    integrator_url = f"{HTTP_CARD_URL}/a2a/integrator.json"
    proto_url = f"{HTTP_CARD_URL}/a2a/proto/a2a.proto"

    security_schemes = None
    security_requirements = None
    if a2a_api_key_required():
        security_schemes = {
            "integratorApiKey": SecurityScheme(
                api_key_security_scheme=APIKeySecurityScheme(
                    description=(
                        "Integrator API key issued by the HR platform team. "
                        "Send as a request header on JSON-RPC and gRPC calls."
                    ),
                    location="header",
                    name=A2A_API_KEY_HEADER,
                )
            ),
        }
        requirement = SecurityRequirement()
        requirement.schemes["integratorApiKey"].CopyFrom(StringList())
        security_requirements = [requirement]

    identity_note = (
        "Employee access via Bearer token from POST /a2a/auth/token (recommended). "
        if token_exchange_configured()
        else "Requires employee IGA in metadata (legacy). "
    )
    if jwt_required_for_messages() and not token_exchange_configured():
        identity_note = "Requires employee IGA in metadata. "

    return AgentCard(
        name="6Eskai HR Assistant",
        description=(
            "HR orchestrator for leave, holidays, policies, SLT nominees, and ServiceNow. "
            f"{identity_note}"
            f"Integrator guide: {integrator_url}. Proto: {proto_url}."
        ),
        version="1.0.0",
        documentation_url=integrator_url,
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=True, extended_agent_card=False),
        supported_interfaces=[
            AgentInterface(
                protocol_binding="GRPC",
                url=GRPC_URL,
                protocol_version="1.0",
            ),
            AgentInterface(
                protocol_binding="JSONRPC",
                url=f"{HTTP_CARD_URL}/",
                protocol_version="1.0",
            ),
        ],
        security_schemes=security_schemes,
        security_requirements=security_requirements,
        skills=skills,
    )