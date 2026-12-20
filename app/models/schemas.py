from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AgentType(StrEnum):
    ORCHESTRATOR = "orchestrator"
    ASSISTANT = "assistant"
    LEAVE = "leave"
    HOLIDAY = "holiday"
    SLT = "slt"
    SERVICENOW = "servicenow"
    POLICY = "policy"
    OT = "ot"
    CLARIFICATION = "clarification"


class ManagerInfo(BaseModel):
    user_id: str = ""
    iga: str = ""
    name: str = ""
    email: str = ""


class UserContext(BaseModel):
    iga: str
    user_id: str
    name: str
    email: str
    band: str
    location: str
    department: str = "Engineering"
    manager: ManagerInfo | None = None
    # Extended SAP fields (populated when user_backend = "sap")
    first_name: str = ""
    last_name: str = ""
    country: str = ""
    city: str = ""
    state: str = ""
    job_code: str = ""
    division: str = ""
    region: str = ""
    designation: str = ""
    custom06: str = ""
    custom09: str = ""
    custom10: str = ""
    roster_manager: str = ""
    hr_partner: str = ""
    employee_type: str = ""
    user_location: str = ""


class ChatMessage(BaseModel):
    role: str
    content: str
    agent: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Session(BaseModel):
    session_id: str
    user: UserContext
    messages: list[ChatMessage] = Field(default_factory=list)
    preferred_reply_language: str | None = None
    status: str = "active"
    feedback: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    closed_at: datetime | None = None


class SessionActionRequest(BaseModel):
    iga: str
    session_id: str


class SessionFeedbackRequest(BaseModel):
    iga: str
    session_id: str
    helpful: bool


class ChatRequest(BaseModel):
    iga: str
    session_id: str | None = None
    message: str
    user: UserContext | None = None
    language: str | None = None  # UI keyboard locale, e.g. hi-IN


class AgentTask(BaseModel):
    agent: AgentType
    question: str
    confidence: float = 1.0
    search_question: str | None = None


class OrchestratorPlan(BaseModel):
    tasks: list[AgentTask]
    reasoning: str = ""


class MemoryContext(BaseModel):
    short_term: list[dict[str, str]] = Field(default_factory=list)
    semantic_facts: list[str] = Field(default_factory=list)
    episodic_events: list[str] = Field(default_factory=list)


class StreamEventType(StrEnum):
    SESSION = "session"
    PLAN = "plan"
    STATUS = "status"
    AGENT_START = "agent_start"
    TOKEN = "token"
    AGENT_DONE = "agent_done"
    DONE = "done"
    ERROR = "error"


class StreamEvent(BaseModel):
    type: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        return f"data: {self.model_dump_json()}\n\n"


class PolicyAccessControl(BaseModel):
    bands: list[str] = Field(default_factory=lambda: ["All"])
    exclude_bands: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=lambda: ["All"])
    departments: list[str] = Field(default_factory=lambda: ["All"])


class PolicySummary(BaseModel):
    policy_id: str
    policy_title: str
    bands: list[str]
    exclude_bands: list[str] = Field(default_factory=list)
    locations: list[str]
    departments: list[str]
    document_name: str = ""
    filename: str | None = None
    has_pdf: bool = False
    chunk_count: int = 0


class PolicyResolveResponse(BaseModel):
    policy_id: str
    policy_title: str
    match_reason: str
    access_control: PolicyAccessControl
    document_name: str = ""


class PolicyUploadResponse(BaseModel):
    policy_id: str
    policy_title: str
    filename: str
    match_reason: str
    chunks_created: int
    indexed: bool
    indexed_count: int
    indexing_status: str = "skipped"
    access_control: PolicyAccessControl
    logs: list[str] = Field(default_factory=list)


class SltNomineeDraftUpdate(BaseModel):
    iga: str | None = None
    session_id: str | None = Field(default=None, alias="sessionId")
    context_id: str | None = Field(default=None, alias="contextId")
    first_name: str | None = None
    last_name: str | None = None
    date_of_birth: str | None = None
    mobile_number: str | None = None
    is_infant: bool | None = None
    relationship_id: str | None = None

    model_config = {"populate_by_name": True}

    @property
    def resolved_session_id(self) -> str | None:
        return self.session_id or self.context_id


class SltNomineeSessionRequest(BaseModel):
    iga: str | None = None
    session_id: str | None = Field(default=None, alias="sessionId")
    context_id: str | None = Field(default=None, alias="contextId")

    model_config = {"populate_by_name": True}

    @property
    def resolved_session_id(self) -> str | None:
        return self.session_id or self.context_id
