from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import tabulate

from app.config import DATA_DIR
from app.models.schemas import UserContext

RULES_FILE = DATA_DIR / "policy_rules.json"
_POLICY_ID_PATTERN = re.compile(r"pol-\d+", re.IGNORECASE)

_rules_cache: tuple["PolicyRule", ...] | None = None
_rules_cache_mtime: float | None = None


@dataclass(frozen=True)
class PolicyRule:
    policy_id: str
    policy_title: str
    bands: tuple[str, ...]
    locations: tuple[str, ...]
    departments: tuple[str, ...]
    exclude_bands: tuple[str, ...] = ()
    document_name: str = ""
    exclude_departments : tuple[str, ...] = ()
    region: str = ""
    employee_type: tuple[str, ...] = ()
    exclude_employee_type: tuple[str, ...] = ()
    employee_group: tuple[str, ...] = ()
    exclude_employee_group: tuple[str, ...] = ()
    exclude_locations: tuple[str, ...] = ()
    exclude_region: tuple[str, ...] = ()


def _normalize_token(value: str) -> str:
    return value.strip().upper()

def remove_parenthesized_codes(text: str) -> str:
    """
    Removes trailing or embedded numeric codes in parentheses like (50025664)
    """
    return re.sub(r"\s*\(\d+\)", "", text).strip()


def _normalize_access_values(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        "All" if v.strip().lower() == "all" else _normalize_token(v) for v in values
    )


def _matches(values: tuple[str, ...], user_value: str) -> bool:
    if "All" in values:
        return True
    return _normalize_token(user_value) in values

def _matches_without_normalise(
    values: tuple[str, ...],
    user_value: str | None,
) -> bool:
    if not values or not user_value or "All" in values:
        return True

    return user_value in values

def _matches_with_exclude(rule_values, exclude_values, user_value):
    if not user_value:
        return True

    normalized_user_value = remove_parenthesized_codes(user_value)

    if exclude_values:
        normalized_excludes = {
            remove_parenthesized_codes(value)
            for value in exclude_values
        }

        if normalized_user_value in normalized_excludes:
            return False

    if not rule_values or "All" in rule_values:
        return True

    return _matches(rule_values, normalized_user_value)


def _rule_applies(rule: PolicyRule, user: UserContext) -> bool:
    user_band = _normalize_token(user.band)
  
    band_match = _matches_with_exclude(
    rule.bands,
    rule.exclude_bands,
    user_band,
    )

    department_match = _matches_with_exclude(
        rule.departments,
        rule.exclude_departments,
        user.department.upper(),
    )
    
    region_match = _matches_with_exclude(
        rule.region.upper(),
        rule.exclude_region,
        user.region.upper(),
    )

    employee_group_match = _matches_without_normalise(
        rule.employee_group,
        user.custom09.upper(),
    )

    employee_type_match = _matches_with_exclude(
        rule.employee_type,
        rule.exclude_employee_type,
        user.employee_type,
    )

    location_match = _matches(
            rule.locations,
            user.user_location,
        )

    return (
        band_match
        and department_match
        and region_match
        and employee_group_match
        and employee_type_match
        and location_match
    )


def clear_policy_rules_cache() -> None:
    global _rules_cache, _rules_cache_mtime
    _rules_cache = None
    _rules_cache_mtime = None


def load_policy_rules() -> tuple[PolicyRule, ...]:
    """Load policy rules, reloading automatically when policy_rules.json changes."""
    global _rules_cache, _rules_cache_mtime

    mtime = RULES_FILE.stat().st_mtime
    if _rules_cache is not None and _rules_cache_mtime == mtime:
        return _rules_cache

    data = json.loads(RULES_FILE.read_text(encoding="utf-8"))
    rules: list[PolicyRule] = []
    for item in data.get("rules", []):
        rules.append(
            PolicyRule(
                policy_id=item["policy_id"],
                policy_title=item["policy_title"],
                bands=_normalize_access_values(item.get("bands", ["All"])),
                locations=_normalize_access_values(item.get("locations", ["All"])),
                departments=_normalize_access_values(item.get("departments", ["All"])),
                exclude_bands=_normalize_access_values(item.get("exclude_bands", [])),
                document_name=str(item.get("document_name", "")),
                exclude_departments=_normalize_access_values(item.get("exclude_departments", [])),
                region=str(item.get("region", "")),
                employee_type=_normalize_access_values(item.get("employee_type", [])),
                exclude_employee_type=_normalize_access_values(item.get("exclude_employee_type", [])),
                employee_group=_normalize_access_values(item.get("employee_group", [])),
                exclude_employee_group=_normalize_access_values(item.get("exclude_employee_group", [])),
                exclude_locations=_normalize_access_values(item.get("exclude_locations", [])),
                exclude_region=str(item.get("exclude_region", ""))
            )
        )

    _rules_cache = tuple(rules)
    _rules_cache_mtime = mtime
    return _rules_cache


def _normalize_document_name(name: str) -> str:
    stem = Path(name).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-")


def resolve_rule_from_document(filename: str) -> tuple[PolicyRule, str] | None:
    """
    Match an uploaded PDF filename to a pre-defined rule in policy_rules.json.
    Returns (rule, match_reason).
    """
    normalized = _normalize_document_name(filename)
    if not normalized:
        return None

    policy_id_match = _POLICY_ID_PATTERN.search(Path(filename).stem)
    if policy_id_match:
        policy_id = policy_id_match.group(0).upper()
        rule = find_rule_by_id(policy_id)
        if rule:
            return rule, f"Matched policy ID in filename ({policy_id})"

    for rule in load_policy_rules():
        if rule.document_name and normalized == _normalize_document_name(rule.document_name):
            return rule, f"Matched document name ({rule.document_name})"

    return None


def list_known_document_names() -> list[str]:
    return sorted(
        rule.document_name for rule in load_policy_rules() if rule.document_name
    )


def get_eligible_rules(user: UserContext) -> list[PolicyRule]:
    return [rule for rule in load_policy_rules() if _rule_applies(rule, user)]


def get_eligible_policy_ids(user: UserContext) -> list[str]:
    return [rule.policy_id for rule in get_eligible_rules(user)]


def is_user_eligible_for_policy(user: UserContext, policy_id: str) -> bool:
    rule = find_rule_by_id(policy_id)
    return bool(rule and _rule_applies(rule, user))


def find_rule_by_id(policy_id: str) -> PolicyRule | None:
    for rule in load_policy_rules():
        if rule.policy_id == policy_id:
            return rule
    return None


POLICY_ALIASES: dict[str, str] = {
    "wfh": "POL-002",
    "work from home": "POL-002",
    "executive travel": "POL-006",
    "business class": "POL-006",
    "relocation": "POL-007",
    "us relocation": "POL-007",
    "domestic travel": "POL-008",
    "health insurance": "POL-009",
    "medical condition": "POL-009",
    "pre-existing": "POL-009",
    "pre existing": "POL-009",
    "mobile device": "POL-010",
    "mobile device protection": "POL-010",
    "mobile device policy": "POL-010",
}

_CROSS_POLICY_MARKERS = (
    "which policy",
    "what policy",
    "which policies",
    "what policies",
    "where is",
    "where are",
    "compare",
    "difference between",
    "across policies",
)


def is_cross_policy_question(question: str) -> bool:
    """Questions that may span multiple policies — do not narrow to one."""
    lower = question.lower()
    return any(marker in lower for marker in _CROSS_POLICY_MARKERS)


def detect_target_policy(question: str) -> PolicyRule | None:
    """Best-effort match when the user names a specific policy."""
    lower = question.lower()
    for alias, policy_id in POLICY_ALIASES.items():
        if alias in lower:
            return find_rule_by_id(policy_id)

    for rule in load_policy_rules():
        if rule.policy_id.lower() in lower:
            return rule
        title = rule.policy_title.lower()
        if title in lower:
            return rule
        title_words = title.replace(" policy", "").strip()
        if title_words and len(title_words) > 4 and title_words in lower:
            return rule
    return None


def build_search_filter(policy_ids: list[str]) -> str:
    """OData filter for Azure AI Search — restrict to authorized policy IDs."""
    if not policy_ids:
        return "policy_id eq '__none__'"
    if len(policy_ids) == 1:
        return f"policy_id eq '{policy_ids[0]}'"
    # search.in(field, 'val1,val2,val3', ',') — second arg is one comma-separated string
    values = ",".join(policy_ids)
    return f"search.in(policy_id, '{values}', ',')"


def format_not_eligible(user: UserContext, rule: PolicyRule) -> str:
    return "You are not eligible for this policy, please contact HR for further query."
