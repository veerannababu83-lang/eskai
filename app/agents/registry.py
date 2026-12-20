from app.agents.specialists import (
    AssistantAgent,
    ClarificationAgent,
    HolidayAgent,
    LeaveAgent,
    PolicyAgent,
    ServiceNowAgent,
    SLTAgent,
    OTAgent,
)
from app.models.schemas import AgentType

AGENT_REGISTRY = {
    AgentType.ASSISTANT: AssistantAgent(),
    AgentType.LEAVE: LeaveAgent(),
    AgentType.HOLIDAY: HolidayAgent(),
    # AgentType.SLT: SLTAgent(),
    # AgentType.SERVICENOW: ServiceNowAgent(),
    AgentType.POLICY: PolicyAgent(),
    AgentType.OT: OTAgent(),
    AgentType.CLARIFICATION: ClarificationAgent(),
}
