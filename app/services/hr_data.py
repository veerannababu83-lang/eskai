"""
HR data access — HTTP API or SAP via .env (no local JSON fallback).

Set HR_DATA_BACKEND=api    → calls HR_DATA_API_BASE_URL
Set HR_DATA_BACKEND=sap    → calls SAP SuccessFactors APIs for leave/holiday

Expected API routes (when backend=api):
  GET    /leave/balance/{user_id}
  GET    /leave/requests/{user_id}
  POST   /leave/requests
  GET    /holidays?location=
  GET    /slt/profile/{user_id}
  GET    /slt/nominees/{user_id}
  POST   /slt/nominees
  PATCH  /slt/nominees/{user_id}/{nominee_id}
  DELETE /slt/nominees/{user_id}/{nominee_id}
  GET    /servicenow/tickets/{user_id}
  POST   /servicenow/tickets
"""

from __future__ import annotations

import logging
import os
import time
import threading
import atexit
from datetime import datetime
from typing import Any

import requests

from app.config import settings

logger = logging.getLogger(__name__)

try:
    from applicationinsights import TelemetryClient as _AppInsightsTelemetryClient
except Exception:
    _AppInsightsTelemetryClient = None


def _init_ai_client():
    conn = os.getenv("AZURE_APP_INSIGHTS")
    if not conn or _AppInsightsTelemetryClient is None:
        return None
    ikey = None
    if "InstrumentationKey=" in conn:
        try:
            for part in conn.split(";"):
                if part.strip().startswith("InstrumentationKey="):
                    ikey = part.split("=", 1)[1].strip()
                    break
        except Exception:
            ikey = None
    if not ikey:
        ikey = conn
    try:
        return _AppInsightsTelemetryClient(ikey)
    except Exception:
        return None


_ai_client = _init_ai_client()
_last_ai_flush = 0.0

if _ai_client is not None:
    try:
        atexit.register(lambda c=_ai_client: c.flush())
    except Exception:
        pass


def _maybe_flush_ai() -> None:
    global _last_ai_flush
    if _ai_client is None:
        return
    try:
        interval = float(os.getenv("TELEMETRY_FLUSH_INTERVAL_SECONDS", "15"))
    except Exception:
        interval = 15.0
    now = time.monotonic()
    if now - _last_ai_flush < interval:
        return
    _last_ai_flush = now
    try:
        threading.Thread(target=_ai_client.flush, daemon=True).start()
    except Exception:
        pass


def _track_sf_api_call(
    *,
    api_name: str,
    url: str | None,
    agent_id: str | None,
    session_id: str | None,
    status: str,
    duration_ms: int | None = None,
    backend: str = "sap",
) -> None:
    if _ai_client is None:
        return
    try:
        props = {
            "event_type": "sf_api_call",
            "api_name": api_name,
            "url": str(url or ""),
            "agent_id": str(agent_id or "-"),
            "session_id": str(session_id or "-"),
            "status": status,
            "backend": backend,
        }
        if duration_ms is not None:
            props["duration_ms"] = str(duration_ms)
        _ai_client.track_event("sap_outbound_request", props)
        _maybe_flush_ai()
    except Exception:
        pass


class HRDataUnavailableError(RuntimeError):
    """Raised when upstream HR data APIs are unavailable or misconfigured."""

    def __init__(self, service: str, message: str) -> None:
        self.service = service
        super().__init__(message)


# ── SAP HR Data Adapter ───────────────────────────────────────────────────────

class SapHrDataAdapter:
    """
    Synchronous SAP SuccessFactors adapter for leave balance and holidays.
    Reuses the SAML token cache from sap_user_service (no extra auth overhead).
    """

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _get_token(auth_user: str = "SFADMIN") -> str:
        # Import here to avoid circular imports at module load time
        from app.services.sap_user_service import _get_sap_access_token
        return _get_sap_access_token(auth_user=auth_user)

    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {
            "accept": "application/json",
            "authorization": f"Bearer {token}",
            "cache-control": "max-age=0",
            "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
            "user_key": os.getenv("SAP_USER_KEY", ""),
        }

    @staticmethod
    def _extract_items(body: Any) -> list[dict]:
        """Normalise SAP OData d.results / value / raw list to a flat list."""
        if isinstance(body, dict):
            if "timeAccountBalances" in body and isinstance(body["timeAccountBalances"], list):
                return body["timeAccountBalances"]
            if "items" in body and isinstance(body["items"], list):
                return body["items"]
            if "data" in body and isinstance(body["data"], list):
                return body["data"]
            if "value" in body and isinstance(body["value"], list):
                return body["value"]
            if "d" in body:
                inner = body["d"]
                if isinstance(inner, dict) and "results" in inner:
                    return inner["results"]
                if isinstance(inner, list):
                    return inner
        if isinstance(body, list):
            return body
        return []

    @staticmethod
    def _map_leave_type(code: str) -> str | None:
        """Map a SAP timeAccountType code to app leave key (annual/sick/casual)."""
        c = code.upper()
        if any(k in c for k in ("CO", "COMP OFF", "COMP_OFF", "COMP-OFF")):
            return "comp_off"
        if any(
            k in c
            for k in (
                "EL",
                "AL",
                "PL",
                "ANNUAL",
                "PTO",
                "EARN",
                "PRIVILEGE",
                "PRIVILAGE",
                "PRVIELAGE",
                "PRIVELEGE",
                "VACATION",
            )
        ):
            return "annual"
        if any(k in c for k in ("SL", "SICK", "MED", "MEDICAL", "MCL")):
            return "sick"
        if any(k in c for k in ("CL", "CASUAL", "CCL")):
            return "casual"
        return None

    @staticmethod
    def _stringify(value: Any) -> str:
        if isinstance(value, dict):
            preferred = (
                value.get("externalCode")
                or value.get("externalName")
                or value.get("code")
                or value.get("name")
                or value.get("label")
                or value.get("value")
            )
            return str(preferred or "")
        return str(value or "")

    @staticmethod
    def _extract_balance_value(item: dict[str, Any]) -> float:
        balances = item.get("balances") if isinstance(item.get("balances"), dict) else {}
        candidates = (
            item.get("totalBalance"),
            item.get("balanceAmount"),
            item.get("leaveBalance"),
            (balances or {}).get("available", {}).get("value") if isinstance((balances or {}).get("available"), dict) else None,
            (balances or {}).get("earned", {}).get("value") if isinstance((balances or {}).get("earned"), dict) else None,
            (balances or {}).get("remaining", {}).get("value") if isinstance((balances or {}).get("remaining"), dict) else None,
            (balances or {}).get("bookable", {}).get("value") if isinstance((balances or {}).get("bookable"), dict) else None,
            item.get("bookingBalance"),
            item.get("balance"),
            item.get("remainingBalance"),
            item.get("availableBalance"),
            item.get("bookableAmount"),
            item.get("entitledAmount"),
            item.get("value"),
            item.get("amount"),
            (item.get("balance") or {}).get("value") if isinstance(item.get("balance"), dict) else None,
            (item.get("bookableAmount") or {}).get("value") if isinstance(item.get("bookableAmount"), dict) else None,
            (item.get("entitledAmount") or {}).get("value") if isinstance(item.get("entitledAmount"), dict) else None,
        )
        for candidate in candidates:
            try:
                if candidate is None:
                    continue
                return float(candidate)
            except (TypeError, ValueError):
                continue
        return 0.0

    def _extract_leave_type_from_item(self, item: dict[str, Any]) -> str | None:
        time_account = item.get("timeAccount") if isinstance(item.get("timeAccount"), dict) else {}
        time_account_type = time_account.get("timeAccountType") if isinstance(time_account, dict) else {}
        code_candidates = (
            item.get("leaveTypeCode"),
            item.get("leaveTypeText"),
            time_account_type,
            (time_account_type or {}).get("externalCode") if isinstance(time_account_type, dict) else None,
            (time_account_type or {}).get("externalName") if isinstance(time_account_type, dict) else None,
            item.get("timeAccountType"),
            item.get("timeAccountTypeName"),
            item.get("timeType"),
            item.get("timeTypeName"),
            item.get("timeTypeExternalCode"),
            item.get("accountType"),
            item.get("leaveType"),
            item.get("leaveTypeName"),
            item.get("absenceType"),
            item.get("absenceTypeName"),
            item.get("externalCode"),
            item.get("code"),
            item.get("name"),
        )
        for candidate in code_candidates:
            leave_type = self._map_leave_type(self._stringify(candidate))
            if leave_type:
                return leave_type
        return None

    # ── public methods ────────────────────────────────────────────────────────

    def get_leave_balance(self, user_email: str, agent_id: str | None = None, session_id: str | None = None) -> dict[str, Any]:
        start = time.monotonic()
        try:
            from app.services.sap_user_service import sap_user_service

            payload = sap_user_service.get_leave_balance(user_email=user_email)
            logger.debug("SAP leave balance payload fetched for user=%s", user_email)
            if not payload:
                logger.warning("SAP leave balance request failed for user=%s", user_email)
                _track_sf_api_call(
                    api_name="leave_balance",
                    url=os.getenv("SAP_LEAVE_BALANCE_API_URL"),
                    agent_id=agent_id,
                    session_id=session_id,
                    status="error",
                    duration_ms=int((time.monotonic() - start) * 1000),
                )
                return {}
            items = self._extract_items(payload)
            logger.debug("SAP leave balance items for user=%s: %s", user_email, items)
        except Exception as exc:
            logger.warning("SAP leave balance fetch failed for user=%s: %s", user_email, exc)
            _track_sf_api_call(
                api_name="leave_balance",
                url=os.getenv("SAP_LEAVE_BALANCE_API_URL"),
                agent_id=agent_id,
                session_id=session_id,
                status="exception",
                duration_ms=int((time.monotonic() - start) * 1000),
            )
            return {}

        # If API already gives summary balances, use them directly.
        if isinstance(payload, dict):
            direct = payload.get("balances") if isinstance(payload.get("balances"), dict) else payload
            if isinstance(direct, dict):
                annual = direct.get("annual")
                sick = direct.get("sick")
                casual = direct.get("casual")
                if annual is not None or sick is not None or casual is not None:
                    try:
                        return {
                            "annual": int(float(annual or 0)),
                            "sick": int(float(sick or 0)),
                            "casual": int(float(casual or 0)),
                        }
                    except (TypeError, ValueError):
                        pass

                def _pick(d: dict[str, Any], keys: tuple[str, ...]) -> int | None:
                    for key in keys:
                        if key in d and d.get(key) is not None:
                            try:
                                return int(float(d.get(key)))
                            except (TypeError, ValueError):
                                continue
                    return None

                annual_alt = _pick(
                    direct,
                    (
                        "privilege",
                        "privilage",
                        "prvielage",
                        "privelege",
                        "earned",
                        "annual_leave",
                        "el",
                        "pl",
                    ),
                )
                sick_alt = _pick(direct, ("sick_leave", "sl", "medical", "mcl"))
                casual_alt = _pick(direct, ("casual_leave", "cl", "ccl"))
                if annual_alt is not None or sick_alt is not None or casual_alt is not None:
                    return {
                        "annual": annual_alt or 0,
                        "sick": sick_alt or 0,
                        "casual": casual_alt or 0,
                    }

        result: dict[str, Any] = {"annual": 0, "sick": 0, "casual": 0, "comp_off": 0}
        for item in items:
            leave_type = self._extract_leave_type_from_item(item)
            balance = self._extract_balance_value(item)
            if leave_type:
                result[leave_type] += int(balance)
        logger.info("SAP leave balance payload keys for user=%s: %s", user_email, list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__)
        logger.warning("SAP leave balance for user=%s: %s", user_email, result)
        _track_sf_api_call(
            api_name="leave_balance",
            url=os.getenv("SAP_LEAVE_BALANCE_API_URL"),
            agent_id=agent_id,
            session_id=session_id,
            status="success",
            duration_ms=int((time.monotonic() - start) * 1000),
        )
        return result

    def get_leave_requests(self, user_id: str) -> list[dict[str, Any]]:
        """
        Leave history endpoint is not integrated yet in current SAP adapter.
        Return empty list so leave-balance/read flows continue without API URL errors.
        """
        logger.info("SAP leave requests not configured; returning empty list for user=%s", user_id)
        return []

    def create_leave_request(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Placeholder for SAP leave-apply integration.
        Returns a synthetic pending response (no local JSON write) until endpoint mapping is finalized.
        """
        request_id = f"SAP-LR-{int(datetime.now().timestamp())}"
        logger.info("SAP leave apply placeholder used for user=%s request_id=%s", user_id, request_id)
        return {
            "id": request_id,
            "user_id": user_id,
            "status": "pending",
            **payload,
        }

    def get_holiday_type(self, agent_id: str | None = None, session_id: str | None = None) -> str:
        """Determine holiday type from SAP holiday item."""
        url = os.getenv("HOLIDAY_TYPE_API_URL", "")
        if not url:
                logger.warning("HOLIDAY_TYPE_API_URL not configured — returning empty holidays")
                return []

        start = time.monotonic()
        try:
            user_key = os.getenv("SAP_USER_KEY", "")
            token = self._get_token()
            querystring = {"$filter":"userId eq '84377'","$format":"json","$select":"holidayCalendarCode"}
            headers = {"authorization": "Bearer " + token, "accept": "application/json","user_key":user_key}
            
            response = requests.get(url, headers=headers, params=querystring)
         
            response.raise_for_status()
            items = self._extract_items(response.json())
            if items:
                _track_sf_api_call(
                    api_name="holiday_type",
                    url=url,
                    agent_id=agent_id,
                    session_id=session_id,
                    status="success",
                    duration_ms=int((time.monotonic() - start) * 1000),
                )
                return items[0]['holidayCalendarCode']

        except Exception as exc:
            logger.warning("SAP holiday type fetch failed: %s", exc)
            _track_sf_api_call(
                api_name="holiday_type",
                url=url,
                agent_id=agent_id,
                session_id=session_id,
                status="exception",
                duration_ms=int((time.monotonic() - start) * 1000),
            )
            return ""

    def get_holidays(self, location: str | None = None, agent_id: str | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
            url = os.getenv("HOLIDAY_DATA_BY_TYPE_API_URL", "")
            holiday_type = self.get_holiday_type(agent_id=agent_id, session_id=session_id)

            if not url:
                logger.warning("HOLIDAY_DATA_BY_TYPE_API_URL not configured — returning empty holidays")
                return []
            start = time.monotonic()
            try:
                token = self._get_token()
                querystring = {"$format":"json","$filter":"HolidayCalendar_externalCode eq '"+holiday_type+"' and date ge datetime'2025-12-31T00:00:00' and date lt datetime'2027-01-01T00:00:00'","$expand":"holidayNav","$select":"date,holidayNav/name_defaultValue,HolidayCalendar_externalCode"}
                resp = requests.get(
                    url, headers=self._headers(token), params=querystring, timeout=60, verify=True
                )
                resp.raise_for_status()
                items = self._extract_items(resp.json())
               
            except Exception as exc:
                logger.warning("SAP holiday fetch failed: %s", exc)
                _track_sf_api_call(
                    api_name="holiday_data",
                    url=url,
                    agent_id=agent_id,
                    session_id=session_id,
                    status="exception",
                    duration_ms=int((time.monotonic() - start) * 1000),
                )
                return []
    
            holidays: list[dict[str, Any]] = []
            for item in items:
                date = str(item.get("date"))
                if not date:
                    continue
                # Strip time component if present
                if "T" in date:
                    date = date.split("T")[0]
                name = str(
                    item.get("holidayNav").get("name_defaultValue")
                )
                holidays.append({
                    "date": datetime.fromtimestamp(int(date[6:-2]) / 1000).strftime("%Y-%m-%d"),
                    "name": name,
                    # "location":"All",
                    # "type": "mandatory",
                })
            _track_sf_api_call(
                api_name="holiday_data",
                url=url,
                agent_id=agent_id,
                session_id=session_id,
                status="success",
                duration_ms=int((time.monotonic() - start) * 1000),
            )
            return sorted(holidays, key=lambda h: h["date"])
        

class HrDataService:
    def __init__(self) -> None:
        self._sap = SapHrDataAdapter()

    @property
    def backend(self) -> str:
        if settings.use_sap_hr_data:
            return "sap"
        if settings.use_hr_data_api:
            return "api"
        return "sap"

    def _api_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if settings.hr_data_api_key:
            headers["Authorization"] = f"Bearer {settings.hr_data_api_key}"
        return headers

    def _api_url(self, path: str) -> str:
        base = settings.hr_data_api_base_url.rstrip("/")
        if not base or not base.startswith(("http://", "https://")):
            raise HRDataUnavailableError(
                "hr_data",
                "HR data API base URL is not configured.",
            )
        return f"{base}{path}"

    def _api_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        try:
            response = requests.request(
                method,
                self._api_url(path),
                headers=self._api_headers(),
                params=params,
                json=json_body,
                timeout=settings.hr_data_api_timeout,
            )
            response.raise_for_status()
            if response.status_code == 204 or not response.content:
                return None
            return response.json()
        except HRDataUnavailableError:
            raise
        except requests.RequestException as exc:
            logger.exception("HR data API %s %s failed", method, path)
            raise HRDataUnavailableError("hr_data", f"HR data API error: {exc}") from exc

    # --- Leave ---

    def get_leave_balance(self, user_email: str, user_id: str, agent_id: str | None = None, session_id: str | None = None) -> dict[str, Any]:
        if self.backend == "sap":
            return self._sap.get_leave_balance(user_email, agent_id=agent_id, session_id=session_id)
        data = self._api_request("GET", f"/leave/balance/{user_id}")
        return data if isinstance(data, dict) else {}

    def get_leave_requests(self, user_id: str) -> list[dict[str, Any]]:
        if self.backend == "sap":
            return self._sap.get_leave_requests(user_id)
        data = self._api_request("GET", f"/leave/requests/{user_id}")
        return data if isinstance(data, list) else []

    def create_leave_request(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.backend == "sap":
            return self._sap.create_leave_request(user_id, payload)
        data = self._api_request(
            "POST",
            "/leave/requests",
            json_body={"user_id": user_id, **payload},
        )
        return data if isinstance(data, dict) else {}

    # --- Holiday ---

    def get_holidays(self, location: str | None = None, agent_id: str | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
        if self.backend == "sap":
            return self._sap.get_holidays(location, agent_id=agent_id, session_id=session_id)
        params = {"location": location} if location else None
        data = self._api_request("GET", "/holidays", params=params)
        return data if isinstance(data, list) else []

    # --- SLT ---

    @staticmethod
    def _map_sap_slt_nominee(item: dict[str, Any]) -> dict[str, Any]:
        nominee_id = item.get("nomineeID") or item.get("nomineeId") or item.get("id") or ""
        dob = str(item.get("dateOfBirth") or item.get("dob") or item.get("date_of_birth") or "")
        if "T" in dob:
            dob = dob.split("T", 1)[0]

        first = str(item.get("firstName") or "").strip()
        last = str(item.get("lastName") or "").strip()
        full_name = " ".join(part for part in [first, last] if part).strip()
        if not full_name:
            full_name = str(item.get("name") or "").strip()

        status = str(item.get("StatusName") or item.get("status") or "").strip() or "Active"

        return {
            "id": str(nominee_id),
            "name": full_name,
            "relationship": str(item.get("relationship") or "").strip(),
            "date_of_birth": dob,
            "status": status.lower(),
        }

    def _get_sap_slt_profile(self, user_id: str) -> dict[str, Any]:
        from app.services.sap_user_service import sap_user_service

        result = sap_user_service.get_slt_nominee(user_id)
        if not isinstance(result, dict) or result.get("status") != "success":
            logger.warning("SAP SLT nominee fetch failed for user=%s", user_id)
            return {"nominees": [], "max_nominees": 6}

        payload = result.get("data") if isinstance(result.get("data"), dict) else {}
        nominees_raw = payload.get("nominees") if isinstance(payload.get("nominees"), list) else []
        nominees = [self._map_sap_slt_nominee(item) for item in nominees_raw if isinstance(item, dict)]
        configured_max = int(os.getenv("SLT_MAX_NOMINEES", "6") or "6")
        return {"nominees": nominees, "max_nominees": max(configured_max, len(nominees))}

    def get_slt_nominees(self, user_id: str) -> list[dict[str, Any]]:
        if self.backend == "sap":
            return self._get_sap_slt_profile(user_id).get("nominees", [])
        data = self._api_request("GET", f"/slt/nominees/{user_id}")
        return data if isinstance(data, list) else []

    def get_slt_profile(self, user_id: str) -> dict[str, Any]:
        if self.backend == "sap":
            return self._get_sap_slt_profile(user_id)
        data = self._api_request("GET", f"/slt/profile/{user_id}")
        return data if isinstance(data, dict) else {"nominees": [], "max_nominees": 6}

    def add_slt_nominee(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.backend == "sap":
            logger.info("SLT add nominee not mapped to SAP in hr_data; returning not-configured response")
            return {"status": "not_configured", "message": "SLT SAP integration not configured"}
        data = self._api_request(
            "POST",
            "/slt/nominees",
            json_body={"user_id": user_id, **payload},
        )
        return data if isinstance(data, dict) else {}

    def update_slt_nominee(
        self, user_id: str, nominee_id: str, updates: dict[str, Any]
    ) -> dict[str, Any] | None:
        if self.backend == "sap":
            logger.info("SLT update nominee not mapped to SAP in hr_data; returning None")
            return None
        data = self._api_request(
            "PATCH",
            f"/slt/nominees/{user_id}/{nominee_id}",
            json_body=updates,
        )
        return data if isinstance(data, dict) else None

    def delete_slt_nominee(self, user_id: str, nominee_id: str) -> bool:
        if self.backend == "sap":
            from app.services.sap_user_service import sap_user_service

            result = sap_user_service.remove_slt_nominee(user_id, nominee_id)
            return isinstance(result, dict) and result.get("status") == "success"
        self._api_request("DELETE", f"/slt/nominees/{user_id}/{nominee_id}")
        return True

    # --- ServiceNow ---

    def get_tickets(self, user_id: str) -> list[dict[str, Any]]:
        # if self.backend == "sap":
        #     logger.info("ServiceNow tickets not mapped to SAP in hr_data; returning empty for user=%s", user_id)
        #     return []
        try:
            data = self._api_request("GET", f"/servicenow/tickets/{user_id}")
        except HRDataUnavailableError as exc:
            raise HRDataUnavailableError(
                "servicenow",
                "ServiceNow is temporarily unavailable. Please try again after some time.",
            ) from exc
        return data if isinstance(data, list) else []

    def create_ticket(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.backend == "sap":
            logger.info("ServiceNow create ticket not mapped to SAP in hr_data; returning not-configured response")
            return {"status": "not_configured", "message": "ServiceNow SAP integration not configured"}
        data = self._api_request(
            "POST",
            "/servicenow/tickets",
            json_body={"user_id": user_id, **payload},
        )
        return data if isinstance(data, dict) else {}


hr_data = HrDataService()
