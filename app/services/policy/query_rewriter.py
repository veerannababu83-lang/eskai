from __future__ import annotations

import json
import re

from app.models.schemas import UserContext
from app.services.policy.flow_timing import policy_step
from app.services.policy.rbac import detect_target_policy, get_eligible_rules
from app.services.sk_client import sk_client

POLICY_QUERY_SYSTEM = """Rewrite the employee question as a keyword-rich search query for HR policy documents.

Respond with JSON only: {"search_query": "..."}
Under 35 words.

Rules:
- Preserve the employee's original policy/topic terms.
- Do not invent, infer, expand, or replace policy names, program names, acronyms, or document titles.
- Do not add a policy name unless it appears explicitly in the employee question.
- Add relevant search terms such as coverage, eligibility, limit, exclusion, calculation, payout, payment schedule, or timeline when appropriate.
- Focus only on concepts explicitly implied by the question.
- Do not answer the question.
"""


_FOLLOWUP_MARKERS = (
    "that policy",
    "this policy",
    "same policy",
    "it ",
    " that ",
    "above",
    "earlier",
    "you said",
    "you mentioned",
)

_POLICY_HINTS = (
    "policy",
    "insurance",
    "medical",
    "health",
    "travel",
    "mobile",
    "wfh",
    "reimbursement",
    "coverage",
    "covered",
    "eligible",
    "benefit",
    "claim",
    "allowance",
)


def _parse_search_query(raw: str, fallback: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
    data = json.loads(cleaned)
    search_query = (data.get("search_query") or "").strip()
    return search_query or fallback


def _needs_llm_rephrase(question: str, history: list[dict[str, str]] | None) -> bool:
    lower = question.lower()
    if history and any(marker in lower for marker in _FOLLOWUP_MARKERS):
        return True
    words = re.findall(r"[a-z0-9]+", lower)
    if len(words) <= 4:
        return True
    return False


def _fast_search_query(user: UserContext, question: str) -> str | None:
    """Instant rewrite when the question is already clear — skips the LLM call."""
    target = detect_target_policy(question)
    if target:
        return f"{target.policy_title}. {question}"

    lower = question.lower()
    if any(hint in lower for hint in _POLICY_HINTS) and len(lower.split()) >= 5:
        return question

    return None


async def rephrase_policy_query(
    user: UserContext,
    question: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Rewrite a policy question for Azure Search embedding + hybrid retrieval."""
    if not _needs_llm_rephrase(question, history):
        fast = _fast_search_query(user, question)
        if fast:
            with policy_step("query_rephrase_fast"):
                return fast

    eligible = ", ".join(rule.policy_title for rule in get_eligible_rules(user))
    parts = [
        f"Policies available: {eligible}",
        f"Question: {question}",
    ]
    if history:
        recent = history[-2:]
        parts.append(
            "Context:\n" + "\n".join(f"{m['role']}: {m['content'][:180]}" for m in recent)
        )

    with policy_step("query_rephrase_llm"):
        try:
            from app.config import settings

            raw = await sk_client.complete(
                POLICY_QUERY_SYSTEM,
                "\n\n".join(parts),
                temperature=1,
                max_completion_tokens=settings.policy_rephrase_max_tokens,
            )
            return _parse_search_query(raw, question)
        except (json.JSONDecodeError, ValueError, TypeError):
            return question
