"""Deterministic routing for common HR intents — skips slow LLM planner."""

from __future__ import annotations

from app.models.schemas import AgentTask, AgentType, OrchestratorPlan
from app.services.intent_keywords import LEAVE_KEYWORDS, is_assistant_intent
from app.services.policy.rbac import detect_target_policy

POLICY_HINTS = (
    
)

HOLIDAY_HINTS = ()

SLT_HINTS = ()

TICKET_HINTS = ()

OT_HINTS = ()

def try_fast_route(message: str) -> OrchestratorPlan | None:
    text = message.strip()
    if not text:
        return None

    lower = text.lower()

    if is_assistant_intent(text):
        return OrchestratorPlan(
            reasoning="Fast route: greeting, profile, or acknowledgment",
            tasks=[AgentTask(agent=AgentType.ASSISTANT, question=text, confidence=0.95)],
        )

    leave_match = any(kw in lower for kw in LEAVE_KEYWORDS)
    if leave_match and "policy" not in lower:
        return OrchestratorPlan(
            reasoning="Fast route: leave question",
            tasks=[AgentTask(agent=AgentType.LEAVE, question=text, confidence=0.9)],
        )

    holiday_match = any(hint in lower for hint in HOLIDAY_HINTS)
    if holiday_match:
        return OrchestratorPlan(
            reasoning="Fast route: holiday question",
            tasks=[AgentTask(agent=AgentType.HOLIDAY, question=text, confidence=0.9)],
        )

    slt_match = any(hint in lower for hint in SLT_HINTS)
    if slt_match:
        return OrchestratorPlan(
            reasoning="Fast route: SLT question",
            tasks=[AgentTask(agent=AgentType.SLT, question=text, confidence=0.9)],
        )

    ticket_match = any(hint in lower for hint in TICKET_HINTS)
    if ticket_match:
        return OrchestratorPlan(
            reasoning="Fast route: ServiceNow question",
            tasks=[AgentTask(agent=AgentType.SERVICENOW, question=text, confidence=0.9)],
        )

    target_policy = detect_target_policy(text)
    if target_policy:
        return OrchestratorPlan(
            reasoning="Fast route: matched HR policy",
            tasks=[AgentTask(agent=AgentType.POLICY, question=text, confidence=0.95)],
        )

    policy_match = any(hint in lower for hint in POLICY_HINTS)
    if policy_match:
        return OrchestratorPlan(
            reasoning="Fast route: HR policy question",
            tasks=[AgentTask(agent=AgentType.POLICY, question=text, confidence=0.9)],
        )

    ot_match = any(hint in lower for hint in OT_HINTS)
    if ot_match:
        return OrchestratorPlan(
            reasoning="Fast route: OT question",
            tasks=[AgentTask(agent=AgentType.OT, question=text, confidence=0.9)],
        )

    return None


def is_policy_route(message: str) -> bool:
    plan = try_fast_route(message)
    return (
        plan is not None
        and len(plan.tasks) == 1
        and plan.tasks[0].agent == AgentType.POLICY
    )


def agent_skips_memory(agent: AgentType) -> bool:
    """Specialists use session history + data APIs; Cosmos memory is not needed per turn."""
    result = agent in {
        AgentType.ASSISTANT,
        AgentType.POLICY,
        AgentType.HOLIDAY,
        AgentType.LEAVE,
        AgentType.SLT,
        AgentType.SERVICENOW,
        AgentType.CLARIFICATION,
    }
    return result


def agent_needs_memory(agent: AgentType) -> bool:
    result = not agent_skips_memory(agent)
    return result
