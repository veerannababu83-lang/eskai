"""Leave application workflow service."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import os
import re

import requests

from app.services.sap_service import get_sap_service
from app.services.sap_user_service import sap_user_service
from app.services.session_service import get_session_manager
from app.utils.date_context import resolve_date_range_from_text

logger = logging.getLogger(__name__)


class LeaveApplicationService:
    """Manage conversational leave application flow and submission."""

    WORKFLOW_NAME = "leave_apply"

    def __init__(self):
        self.sap_service = get_sap_service()
        self.session_manager = get_session_manager()
        self.token_url = os.getenv(
            "SAP_LEAVE_APPLY_TOKEN_URL",
            "https://successfactor-uat-3scale-apicast-production.apps.ocpnonprodcl01.goindigo.in/SuccessFactor-oAuth/oauth/token",
        )
        self.leave_apply_url = os.getenv(
            "SAP_LEAVE_APPLY_URL",
            "https://successfactor-uat-3scale-apicast-production.apps.ocpnonprodcl01.goindigo.in/http/postLeave",
        )
        self.client_id = os.getenv("SAP_LEAVE_APPLY_CLIENT_ID")
        self.client_secret = os.getenv("SAP_LEAVE_APPLY_CLIENT_SECRET")
        self.user_key = os.getenv("SAP_USER_KEY")

    def _resolve_user_field(self, user_context: Dict[str, Any] | Any, field_name: str) -> Any:
        if isinstance(user_context, dict):
            return user_context.get(field_name)
        return getattr(user_context, field_name, None)

    def _resolve_user_id(self, user_context: Dict[str, Any] | Any) -> str | None:
        return (
            self._resolve_user_field(user_context, "iga")
            or self._resolve_user_field(user_context, "person_id")
            or self._resolve_user_field(user_context, "userId")
            or self._resolve_user_field(user_context, "user_id")
        )    

    async def handle_query(
        self,
        query: str,
        session_id: Optional[str],
        user_context: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Handle leave apply flow if active or newly requested."""
        if not session_id:
            return None

        session = self.session_manager.get_session(session_id)
        if not session or not session.authenticated:
            if self.is_leave_apply_intent(query):
                return {
                    "answer": "Please log in first so I can apply leave for you.",
                    "interaction": None,
                    "status": "blocked",
                }
            return None

        if self._is_cancel_request(query):
            self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)
            return {
                "answer": "Leave application cancelled.",
                "interaction": None,
                "status": "cancelled",
            }

        workflow_state = self.session_manager.get_workflow_state(session_id, self.WORKFLOW_NAME)
        if workflow_state:
            return await self._continue_workflow(query, session_id, user_context or {}, workflow_state)

        if self._is_submit_confirmation(query):
            inferred_submission = await self._build_submission_from_history(session_id, user_context or {})
            if inferred_submission:
                submission_result = await self._submit_leave_application(
                    user_context=user_context or {},
                    leave_type=inferred_submission["leave_type"],
                    start_date=inferred_submission["start_date"],
                    end_date=inferred_submission["end_date"],
                    session_detail=inferred_submission.get("session_detail", "FullDay"),
                )

                if submission_result.get("status") == "success":
                    return {
                        "answer": "Leave applied successfully",
                        "interaction": None,
                        "status": "completed",
                    }

                return {
                    "answer": submission_result.get(
                        "message",
                        "I couldn't complete your leave application right now. Please try again later.",
                    ),
                    "interaction": None,
                    "status": "error",
                }

        if not self.is_leave_apply_intent(query) and not self._is_apply_confirmation(query, session_id):
            return None

        return await self._start_workflow(session_id, user_context or {}, query)

    async def get_leave_status(
        self,
        user_context: Dict[str, Any] | Any,
        filters: Dict[str, Any] | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> str | None:
        user_id = self._resolve_user_id(user_context)
        if not user_id:
            return "I couldn't identify your employee profile, so I can't check leave status right now."

        result = await self.sap_service.get_leave_requests(str(user_id), filters or {}, agent_id=agent_id, session_id=session_id)
        if result.get("status") != "success":
            return result.get("message") or "I couldn't fetch your leave status right now. Please try again later."

        records = result.get("data", []) if isinstance(result.get("data"), list) else []
        if not records:
            return "I couldn't find any matching leave requests for the details you shared."

        def _clean_date(value: Any) -> str:
            text = str(value or "").strip()
            if not text:
                return "-"

            sap_match = re.search(r"/Date\((\d+)\)/", text)
            if sap_match:
                raw_value = int(sap_match.group(1))
                # SAP OData often returns milliseconds since epoch.
                if raw_value > 10_000_000_000:
                    raw_value //= 1000
                try:
                    return datetime.utcfromtimestamp(raw_value).strftime("%d %b %Y")
                except (OverflowError, OSError, ValueError):
                    return text

            candidates = (
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%d",
                "%d-%m-%Y",
                "%d/%m/%Y",
                "%m/%d/%Y",
            )
            for fmt in candidates:
                try:
                    parsed = datetime.strptime(text[:19], fmt) if fmt in {"%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"} else datetime.strptime(text, fmt)
                    return parsed.strftime("%d %b %Y")
                except ValueError:
                    continue

            if len(text) >= 10 and text[4] == "-" and text[7] == "-":
                try:
                    parsed = datetime.strptime(text[:10], "%Y-%m-%d")
                    return parsed.strftime("%d %b %Y")
                except ValueError:
                    pass

            return text

        def _sort_date(value: Any) -> datetime:
            text = str(value or "").strip()
            if not text:
                return datetime.max

            sap_match = re.search(r"/Date\((\d+)\)/", text)
            if sap_match:
                raw_value = int(sap_match.group(1))
                if raw_value > 10_000_000_000:
                    raw_value //= 1000
                try:
                    return datetime.utcfromtimestamp(raw_value)
                except (OverflowError, OSError, ValueError):
                    return datetime.max

            for fmt in (
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%d",
                "%d-%m-%Y",
                "%d/%m/%Y",
                "%m/%d/%Y",
            ):
                try:
                    return datetime.strptime(text[:19], fmt) if fmt in {"%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"} else datetime.strptime(text, fmt)
                except ValueError:
                    continue

            if len(text) >= 10 and text[4] == "-" and text[7] == "-":
                try:
                    return datetime.strptime(text[:10], "%Y-%m-%d")
                except ValueError:
                    pass

            return datetime.max

        unique_records: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str, str, str]] = set()

        for record in records:
            if not isinstance(record, dict):
                continue

            leave_type = (
                record.get("leaveTypeText")
                or record.get("leaveType")
                or record.get("timeType")
                or ((record.get("timeTypeNav") or {}).get("nameDefaultValue") if isinstance(record.get("timeTypeNav"), dict) else None)
                or "Leave"
            )
            start_raw = record.get("startDate") or record.get("effectiveStartDate") or record.get("start")
            end_raw = record.get("endDate") or record.get("effectiveEndDate") or record.get("end")
            status = (
                record.get("approvalStatus")
                or record.get("status")
                or record.get("workflowRequestStatus")
                or "Unknown"
            )
            quantity = record.get("quantityInDays")
            quantity_text = "-"
            if quantity is not None and str(quantity).strip() != "":
                quantity_text = str(quantity).strip()

            record_key = (
                str(leave_type).strip().lower(),
                str(start_raw or "").strip().lower(),
                str(end_raw or "").strip().lower(),
                str(status).strip().lower(),
                quantity_text,
            )
            if record_key in seen_keys:
                continue

            seen_keys.add(record_key)
            unique_records.append(record)

        unique_records.sort(
            key=lambda record: (
                _sort_date(record.get("endDate") or record.get("effectiveEndDate") or record.get("end")),
                _sort_date(record.get("startDate") or record.get("effectiveStartDate") or record.get("start")),
                str(
                    record.get("approvalStatus")
                    or record.get("status")
                    or record.get("workflowRequestStatus")
                    or "Unknown"
                ).lower(),
            )
        )

        lines = [
            f"I found {len(unique_records)} matching leave request{'s' if len(unique_records) != 1 else ''}. Here are the details:",
            "",
            "| Leave Type | Start Date | End Date | Status | Quantity (Days) |",
            "|---|---|---|---|---|",
        ]

        for record in unique_records:
            leave_type = (
                record.get("leaveTypeText")
                or record.get("leaveType")
                or record.get("timeType")
                or ((record.get("timeTypeNav") or {}).get("nameDefaultValue") if isinstance(record.get("timeTypeNav"), dict) else None)
                or "Leave"
            )
            start_date = _clean_date(record.get("startDate") or record.get("effectiveStartDate") or record.get("start"))
            end_date = _clean_date(record.get("endDate") or record.get("effectiveEndDate") or record.get("end"))
            status = (
                record.get("approvalStatus")
                or record.get("status")
                or record.get("workflowRequestStatus")
                or "Unknown"
            )
            quantity = record.get("quantityInDays")
            quantity_text = "-"
            if quantity is not None and str(quantity).strip() != "":
                quantity_text = str(quantity).strip()

            lines.append(f"| {leave_type} | {start_date} | {end_date} | {status} | {quantity_text} |")

        return "\n".join(lines)

    def is_leave_apply_intent(self, query: str) -> bool:
        """Detect leave application intent."""
        query_lower = query.lower().strip()
        apply_patterns = [
            "apply leave",
            "leave apply",
            "apply for leave",
            "request leave",
            "book leave",
            "take leave",
            "leave request",
        ]
        if any(pattern in query_lower for pattern in apply_patterns):
            return True
        return "leave" in query_lower and "apply" in query_lower

    async def _start_workflow(self, session_id: str, user_context: Dict[str, Any], query: str) -> Dict[str, Any]:
        # user_id = user_context.get("iga") or user_context.get("person_id") or user_context.get("userId")
        user_id = self._resolve_user_id(user_context)
        if not user_id:
            return {
                "answer": "I couldn't identify your employee profile. Please log in again and retry.",
                "interaction": None,
                "status": "error",
            }

        leave_types = await self._get_leave_types(str(user_id), agent_id=None, session_id=session_id)
        if not leave_types:
            return {
                "answer": "I couldn't fetch your leave types right now, so I can't continue with leave application.",
                "interaction": None,
                "status": "error",
            }

        inference_text = self._build_inference_text(query, session_id)
        inferred_leave_type = self._match_leave_type(inference_text, leave_types)
        inferred_dates = self._parse_date_range(inference_text)
        inferred_duration_days = self._parse_duration_days(inference_text)
        if inferred_dates and inferred_duration_days and inferred_duration_days > 1:
            inferred_dates = self._expand_date_range_with_duration(inferred_dates[0], inferred_dates[1], inferred_duration_days)

        state = {
            "step": "leave_type",
            "leave_types": leave_types,
            "started_at": datetime.utcnow().isoformat(),
        }

        if inferred_leave_type:
            state["selected_leave_type"] = inferred_leave_type

        if inferred_dates:
            state["start_date"] = inferred_dates[0].strftime("%Y-%m-%d")
            state["end_date"] = inferred_dates[1].strftime("%Y-%m-%d")

        if inferred_leave_type and inferred_dates:
            submission_result = await self._submit_leave_application(
                user_context=user_context,
                leave_type=inferred_leave_type,
                start_date=inferred_dates[0],
                end_date=inferred_dates[1],
            )

            if submission_result.get("status") == "success":
                self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)
                return {
                    "answer": "Leave applied successfully",
                    "interaction": None,
                    "status": "completed",
                }

            return {
                "answer": submission_result.get(
                    "message",
                    "I couldn't complete your leave application right now. Please try again later.",
                ),
                "interaction": None,
                "status": "error",
            }

        if inferred_leave_type and not inferred_dates:
            state["step"] = "dates"

        self.session_manager.set_workflow_state(session_id, self.WORKFLOW_NAME, state)

        options = [
            {
                "label": f"{leave_type['name']} ({leave_type['code']})",
                "value": leave_type["code"],
            }
            for leave_type in leave_types
        ]

        if inferred_leave_type and not inferred_dates:
            return {
                "answer": (
                    f"Got it. I picked {inferred_leave_type['name']} ({inferred_leave_type['code']}). "
                    "Please enter your leave dates in this format: YYYY-MM-DD to YYYY-MM-DD"
                ),
                "interaction": {
                    "type": "leave_apply",
                    "step": "dates",
                    "helperText": "Example: 2026-06-10 to 2026-06-12",
                },
                "status": "in_progress",
            }

        leave_list = "\n".join([f"• {option['label']}" for option in options])
        return {
            "answer": (
                "Sure, I can help you apply for leave. Please select your leave type from the options below:\n"
                f"{leave_list}"
            ),
            "interaction": {
                "type": "leave_apply",
                "step": "leave_type",
                "options": options,
                "helperText": "Choose a leave type to continue.",
            },
            "status": "in_progress",
        }

    async def _continue_workflow(
        self,
        query: str,
        session_id: str,
        user_context: Dict[str, Any],
        workflow_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        step = workflow_state.get("step")

        if step == "leave_type":
            selected_leave_type = self._match_leave_type(query, workflow_state.get("leave_types", []))
            if not selected_leave_type:
                options = [
                    {
                        "label": f"{leave_type['name']} ({leave_type['code']})",
                        "value": leave_type["code"],
                    }
                    for leave_type in workflow_state.get("leave_types", [])
                ]
                return {
                    "answer": "I couldn't match that leave type. Please choose one of the available leave types.",
                    "interaction": {
                        "type": "leave_apply",
                        "step": "leave_type",
                        "options": options,
                        "helperText": "Choose a leave type exactly as shown.",
                    },
                    "status": "in_progress",
                }

            workflow_state["selected_leave_type"] = selected_leave_type
            workflow_state["step"] = "dates"
            self.session_manager.set_workflow_state(session_id, self.WORKFLOW_NAME, workflow_state)

            return {
                "answer": "Please enter your leave dates in this format: YYYY-MM-DD to YYYY-MM-DD",
                "interaction": {
                    "type": "leave_apply",
                    "step": "dates",
                    "helperText": "Example: 2026-06-10 to 2026-06-12",
                },
                "status": "in_progress",
            }

        if step == "dates":
            date_range = self._parse_date_range(query)
            duration_days = self._parse_duration_days(query)
            if not date_range and self._looks_like_leave_type(query):
                selected_leave_type = self._match_leave_type(query, workflow_state.get("leave_types", []))
                if selected_leave_type:
                    workflow_state["selected_leave_type"] = selected_leave_type
                    self.session_manager.set_workflow_state(session_id, self.WORKFLOW_NAME, workflow_state)
                    return {
                        "answer": (
                            f"Got it. I updated the leave type to {selected_leave_type['name']} ({selected_leave_type['code']}). "
                            "Now please enter your leave dates in this format: YYYY-MM-DD to YYYY-MM-DD"
                        ),
                        "interaction": {
                            "type": "leave_apply",
                            "step": "dates",
                            "helperText": "Example: 2026-06-10 to 2026-06-12",
                        },
                        "status": "in_progress",
                    }

            if not date_range:
                return {
                    "answer": "I couldn't understand the dates. Please enter them as YYYY-MM-DD to YYYY-MM-DD",
                    "interaction": {
                        "type": "leave_apply",
                        "step": "dates",
                        "helperText": "Example: 2026-06-10 to 2026-06-12",
                    },
                    "status": "in_progress",
                }

            if duration_days and duration_days > 1:
                date_range = self._expand_date_range_with_duration(date_range[0], date_range[1], duration_days)

            start_date, end_date = date_range
            if start_date > end_date:
                return {
                    "answer": "Start date cannot be after end date. Please enter a valid date range.",
                    "interaction": {
                        "type": "leave_apply",
                        "step": "dates",
                        "helperText": "Example: 2026-06-10 to 2026-06-12",
                    },
                    "status": "in_progress",
                }

            selected_leave_type = workflow_state.get("selected_leave_type")
            if not selected_leave_type:
                self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)
                return {
                    "answer": "Your leave application session expired. Please start again.",
                    "interaction": None,
                    "status": "error",
                }

            submission_result = await self._submit_leave_application(
                user_context=user_context,
                leave_type=selected_leave_type,
                start_date=start_date,
                end_date=end_date,
            )

            self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)

            if submission_result.get("status") == "success":
                return {
                    "answer": "Leave applied successfully",
                    "interaction": None,
                    "status": "completed",
                }

            return {
                "answer": submission_result.get(
                    "message",
                    "I couldn't complete your leave application right now. Please try again later.",
                ),
                "interaction": None,
                "status": "error",
            }

        self.session_manager.clear_workflow_state(session_id, self.WORKFLOW_NAME)
        return None

    async def _get_leave_types(self, user_id: str, agent_id: str | None = None, session_id: str | None = None) -> List[Dict[str, Any]]:
        leave_result = await self.sap_service.get_leave_balance(user_id=user_id, agent_id=agent_id, session_id=session_id)
        if leave_result.get("status") != "success":
            logger.error("Failed to fetch leave types for leave apply: %s", leave_result.get("message"))
            return []

        leave_types: List[Dict[str, Any]] = []
        for item in leave_result.get("data", {}).get("value", []):
            time_account_type = item.get("timeAccount", {}).get("timeAccountType", {})
            balances = item.get("balances", {})
            code = time_account_type.get("externalCode")
            name = time_account_type.get("externalName")
            available = balances.get("available", {}).get("value", 0)
            if not code or not name:
                continue
            leave_types.append(
                {
                    "code": code,
                    "name": name,
                    "available": available,
                }
            )

        leave_types.sort(key=lambda item: item.get("available", 0), reverse=True)
        return leave_types

    def _match_leave_type(self, query: str, leave_types: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        normalized_query = query.strip().lower()
        if not normalized_query:
            return None

        if normalized_query.isdigit():
            index = int(normalized_query) - 1
            if 0 <= index < len(leave_types):
                return leave_types[index]

        for leave_type in leave_types:
            if normalized_query == leave_type["code"].lower():
                return leave_type
            if normalized_query == leave_type["name"].lower():
                return leave_type
            combined = f"{leave_type['name']} ({leave_type['code']})".lower()
            if normalized_query == combined:
                return leave_type

        cleaned_query = self._normalize_text(normalized_query)
        scored_matches: List[tuple[int, Dict[str, Any]]] = []

        for leave_type in leave_types:
            name_tokens = [token for token in self._normalize_text(leave_type["name"]).split() if len(token) > 2]
            code_token = leave_type["code"].lower()
            score = 0

            if code_token in cleaned_query:
                score += 3

            for token in name_tokens:
                if token in cleaned_query:
                    score += 1

            if score > 0:
                scored_matches.append((score, leave_type))

        if scored_matches:
            scored_matches.sort(key=lambda item: item[0], reverse=True)
            return scored_matches[0][1]

        return None

    def _parse_date_range(self, query: str) -> Optional[tuple[datetime, datetime]]:
        date_strings = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", query)
        if len(date_strings) == 1:
            parsed_date = self._parse_single_date(date_strings[0])
            if parsed_date:
                return parsed_date, parsed_date
        if len(date_strings) >= 2:
            start_date = self._parse_single_date(date_strings[0])
            end_date = self._parse_single_date(date_strings[1])
            if start_date and end_date:
                return start_date, end_date

        alt_dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b", query)
        if len(alt_dates) == 1:
            parsed_date = self._parse_single_date(alt_dates[0])
            if parsed_date:
                return parsed_date, parsed_date
        if len(alt_dates) >= 2:
            start_date = self._parse_single_date(alt_dates[0])
            end_date = self._parse_single_date(alt_dates[1])
            if start_date and end_date:
                return start_date, end_date

        month_name_patterns = re.findall(
            r"\b\d{1,2}\s+(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)\s+\d{4}\b",
            query,
            flags=re.IGNORECASE,
        )
        if len(month_name_patterns) == 1:
            parsed_date = self._parse_single_date(month_name_patterns[0])
            if parsed_date:
                return parsed_date, parsed_date
        if len(month_name_patterns) >= 2:
            start_date = self._parse_single_date(month_name_patterns[0])
            end_date = self._parse_single_date(month_name_patterns[1])
            if start_date and end_date:
                return start_date, end_date

        # Fallback: resolve relative phrases like "next wednesday", "tomorrow",
        # "this friday", "next week" into concrete dates.
        relative_range = resolve_date_range_from_text(query)
        if relative_range:
            start_date = self._parse_single_date(relative_range["start_date"])
            end_date = self._parse_single_date(relative_range["end_date"])
            if start_date and end_date:
                return start_date, end_date

        return None

    def _parse_single_date(self, date_str: str) -> Optional[datetime]:
        cleaned_date = re.sub(r",", "", date_str.strip())
        for fmt in (
            "%Y-%m-%d",
            "%d-%m-%Y",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%d %b %Y",
            "%d %B %Y",
        ):
            try:
                return datetime.strptime(cleaned_date, fmt)
            except ValueError:
                continue
        return None

    async def _submit_leave_application(
        self,
        user_context: Dict[str, Any],
        leave_type: Dict[str, Any],
        start_date: datetime,
        end_date: datetime,
        session_detail: str = "FullDay",
    ) -> Dict[str, Any]:
        if not self.client_id or not self.client_secret or not self.user_key:
            logger.error("Leave apply configuration missing required credentials")
            return {
                "status": "error",
                "message": "Leave application is not configured yet. Please contact the administrator.",
            }

        employee_email = user_context.get("email") or user_context.get("user_info", {}).get("email")
        manager_details = self._extract_manager_details(user_context)

        if not employee_email:
            return {
                "status": "error",
                "message": "I couldn't find your email in session data, so I can't submit the leave request.",
            }

        if not manager_details.get("name") or not manager_details.get("email"):
            return {
                "status": "error",
                "message": "I couldn't find your manager details in session data, so I can't submit the leave request.",
            }

        leave_payload_fields = self._resolve_leave_payload_fields(leave_type)
        payload = {
            "appliedBy": employee_email,
            "leaveTypeCode": leave_payload_fields["leaveTypeCode"],
            "leaveTypeText": leave_payload_fields["leaveTypeText"],
            "leaveAppliedDate": datetime.utcnow().strftime("%Y-%m-%dT00:00:00"),
            "effectiveStartDate": start_date.strftime("%Y-%m-%dT00:00:00"),
            "effectiveEndDate": end_date.strftime("%Y-%m-%dT00:00:00"),
            "leaveRequestedUnits": "",
            "returningtoWorkOn": self._next_business_day(end_date).strftime("%Y-%m-%dT00:00:00"),
            "leaveReasonType": leave_payload_fields["leaveReasonType"],
            "leaveReasonText": "",
            "sessionDetail": session_detail,
            "employeeComments": "Applied via HR Assistant",
            "attachment": "",
            "dobOfNewBorn": "",
            "compOffAgainstDate": "",
            "managerName": manager_details["name"],
            "managerEmail": manager_details["email"],
        }


        logger.warning(
            "Leave apply flow calling SAP user service for user=%s",
            employee_email,
        )

        return sap_user_service.submit_leave_application(payload)

    def _get_leave_apply_token(self) -> Dict[str, Any]:
        payload = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        headers = {
            "content-type": "application/x-www-form-urlencoded",
            "user_key": self.user_key,
        }

        try:
            response = requests.post(self.token_url, data=payload, headers=headers, timeout=60)
            if response.status_code != 200:
                logger.error("Leave token request failed: %s - %s", response.status_code, response.text)
                return {
                    "status": "error",
                    "message": "Couldn't generate leave application token.",
                }

            token_data = response.json()
            access_token = token_data.get("access_token")
            if not access_token:
                logger.error("Leave token response missing access_token")
                return {
                    "status": "error",
                    "message": "Couldn't generate leave application token.",
                }

            return {
                "status": "success",
                "access_token": access_token,
            }
        except Exception as exc:
            logger.error("Leave token exception: %s", exc)
            return {
                "status": "error",
                "message": "Couldn't generate leave application token.",
            }

    def _extract_manager_details(self, user_context: Dict[str, Any]) -> Dict[str, str]:
        manager = user_context.get("manager") or {}
        if isinstance(manager, dict):
            manager_name = manager.get("name") or ""
            manager_email = manager.get("email") or ""
            if manager_name and manager_email:
                return {"name": manager_name, "email": manager_email}

        cached_user_data = user_context.get("cached_user_data", {})
        l1manager = cached_user_data.get("l1manager") or user_context.get("l1manager") or {}

        if isinstance(l1manager, dict):
            results = l1manager.get("d", {}).get("results", [])
            if results:
                manager_record = results[0]
                name = manager_record.get("displayName") or manager_record.get("firstName") or ""
                email = manager_record.get("email") or ""
                if name and email:
                    return {"name": name, "email": email}

        manager_name = cached_user_data.get("roster_manager") or user_context.get("roster_manager") or ""
        manager_email = cached_user_data.get("manager_email") or user_context.get("manager_email") or ""
        return {"name": manager_name, "email": manager_email}

    def _next_business_day(self, current_date: datetime) -> datetime:
        next_day = current_date + timedelta(days=1)
        while next_day.weekday() >= 5:
            next_day += timedelta(days=1)
        return next_day

    def _is_cancel_request(self, query: str) -> bool:
        normalized_query = query.lower().strip()
        return normalized_query in {"cancel", "cancel leave", "stop", "exit"}

    def _is_apply_confirmation(self, query: str, session_id: str) -> bool:
        normalized_query = self._normalize_text(query)
        if normalized_query not in {
            "yes please apply",
            "please apply",
            "apply it",
            "apply leave",
            "yes apply",
        }:
            return False

        session = self.session_manager.get_session(session_id)
        if not session:
            return False

        recent_text = " ".join(
            message.get("content", "")
            for message in session.conversation_history[-6:]
            if message.get("role") == "user"
        ).lower()
        return "leave" in recent_text

    def _build_inference_text(self, query: str, session_id: str) -> str:
        session = self.session_manager.get_session(session_id)
        if not session:
            return query

        recent_user_messages = [
            message.get("content", "")
            for message in session.conversation_history[-6:]
            if message.get("role") == "user"
        ]
        return " ".join(recent_user_messages + [query])

    async def _build_submission_from_history(
        self,
        session_id: str,
        user_context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        session = self.session_manager.get_session(session_id)
        if not session:
            return None

        user_id = user_context.get("iga") or user_context.get("person_id") or user_context.get("userId")
        if not user_id:
            return None

        leave_types = await self._get_leave_types(str(user_id), agent_id=None, session_id=session_id)
        if not leave_types:
            return None

        recent_messages = session.conversation_history[-8:]
        combined_text = " ".join(message.get("content", "") for message in recent_messages)
        leave_type = self._match_leave_type(combined_text, leave_types)
        date_range = self._parse_date_range(combined_text)
        duration_days = self._parse_duration_days(combined_text)
        session_detail = self._parse_session_detail(combined_text)

        if not leave_type or not date_range:
            return None

        if duration_days and duration_days > 1:
            date_range = self._expand_date_range_with_duration(date_range[0], date_range[1], duration_days)

        return {
            "leave_type": leave_type,
            "start_date": date_range[0],
            "end_date": date_range[1],
            "session_detail": session_detail,
        }

    def _parse_duration_days(self, query: str) -> Optional[int]:
        match = re.search(r"\b(\d+)\s+(day|days)\b", query, flags=re.IGNORECASE)
        if not match:
            return None

        try:
            value = int(match.group(1))
            return value if value > 0 else None
        except ValueError:
            return None

    def _expand_date_range_with_duration(
        self,
        start_date: datetime,
        end_date: datetime,
        duration_days: int,
    ) -> tuple[datetime, datetime]:
        if start_date != end_date:
            return start_date, end_date
        return start_date, start_date + timedelta(days=duration_days - 1)

    def _parse_session_detail(self, query: str) -> str:
        normalized_query = self._normalize_text(query)
        if "half day" in normalized_query or "halfday" in normalized_query:
            return "HalfDay"
        return "FullDay"

    def _is_submit_confirmation(self, query: str) -> bool:
        normalized_query = self._normalize_text(query)
        return normalized_query in {
            "confirmed",
            "confirm",
            "yes please proceed",
            "please proceed",
            "yes proceed",
            "proceed",
        }

    def _normalize_text(self, value: str) -> str:
        return re.sub(r"[^a-z0-9\s]", " ", value.lower()).strip()

    def _resolve_leave_payload_fields(self, leave_type: Dict[str, Any]) -> Dict[str, str]:
        """Resolve payload fields for leave apply API based on selected leave type."""
        code = str(leave_type.get("code", "")).strip()
        name = str(leave_type.get("name", "")).strip()
        normalized_text = self._normalize_text(f"{code} {name}")

        is_sick_casual = (
            code.upper() in {"SLCL", "CSL"}
            or ("sick" in normalized_text and "casual" in normalized_text)
        )

        if is_sick_casual:
            return {
                "leaveTypeCode": "CSL",
                "leaveTypeText": "Sick / Casual Leave",
                "leaveReasonType": "CL",
            }

        return {
            "leaveTypeCode": code,
            "leaveTypeText": name,
            "leaveReasonType": "",
        }

    def _looks_like_leave_type(self, query: str) -> bool:
        normalized_query = self._normalize_text(query)
        leave_keywords = {"sick", "casual", "privilege", "comp", "off", "leave", "pl", "cl", "sl"}
        return any(keyword in normalized_query.split() for keyword in leave_keywords)


_leave_application_service: Optional[LeaveApplicationService] = None


def get_leave_application_service() -> LeaveApplicationService:
    """Get or create leave application service."""
    global _leave_application_service
    if _leave_application_service is None:
        _leave_application_service = LeaveApplicationService()
    return _leave_application_service