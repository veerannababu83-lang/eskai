import json
from pathlib import Path
from typing import Any

from app.config import DATA_DIR


class DataService:
    """
    Dummy JSON data layer.
    Swap implementations later (e.g. MCP server) without changing agents.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or DATA_DIR

    def _read(self, filename: str) -> dict[str, Any]:
        path = self._data_dir / filename
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, filename: str, data: dict[str, Any]) -> dict[str, Any]:
        path = self._data_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def get_user_by_iga(self, iga: str) -> dict[str, Any] | None:
        data = self._read("users.json")
        return data.get(iga)

    def get_leave_balance(self, user_id: str) -> dict[str, Any]:
        data = self._read("leaves.json")
        return data.get("balances", {}).get(user_id, {})

    def get_leave_requests(self, user_id: str) -> list[dict[str, Any]]:
        data = self._read("leaves.json")
        return [r for r in data.get("requests", []) if r.get("user_id") == user_id]

    def create_leave_request(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._read("leaves.json")
        requests = data.setdefault("requests", [])
        new_request = {
            "id": f"LR-{len(requests) + 1:04d}",
            "user_id": user_id,
            "status": "pending",
            **payload,
        }
        requests.append(new_request)

        # Reserve balance for pending sick/annual/casual leave
        leave_type = payload.get("type")
        days = int(payload.get("days", 1))
        balances = data.setdefault("balances", {}).setdefault(user_id, {})
        if leave_type in balances and days > 0:
            balances[leave_type] = max(0, int(balances[leave_type]) - days)

        self._write("leaves.json", data)
        return new_request

    # --- Holiday ---

    def get_holidays(self, location: str | None = None) -> list[dict[str, Any]]:
        data = self._read("holidays.json")
        holidays = data.get("holidays", [])
        if location:
            return [h for h in holidays if h.get("location") in (location, "All")]
        return holidays

    # --- SLT (Staff Leisure Travel) ---

    def get_slt_nominees(self, user_id: str) -> list[dict[str, Any]]:
        data = self._read("slt.json")
        return list(data.get("nominees", {}).get(user_id, []))

    def get_slt_profile(self, user_id: str) -> dict[str, Any]:
        data = self._read("slt.json")
        return {
            "nominees": self.get_slt_nominees(user_id),
            "max_nominees": data.get("limits", {}).get("max_nominees_per_employee", 4),
        }

    def add_slt_nominee(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._read("slt.json")
        user_nominees = data.setdefault("nominees", {}).setdefault(user_id, [])
        nominee = {
            "id": f"NOM-{len(user_nominees) + 1:03d}",
            "status": "active",
            **payload,
        }
        user_nominees.append(nominee)
        self._write("slt.json", data)
        return nominee

    def update_slt_nominee(
        self, user_id: str, nominee_id: str, updates: dict[str, Any]
    ) -> dict[str, Any] | None:
        data = self._read("slt.json")
        nominees = data.get("nominees", {}).get(user_id, [])
        for nominee in nominees:
            if nominee.get("id") == nominee_id:
                nominee.update(updates)
                self._write("slt.json", data)
                return nominee
        return None

    def delete_slt_nominee(self, user_id: str, nominee_id: str) -> bool:
        data = self._read("slt.json")
        nominees = data.get("nominees", {}).get(user_id, [])
        filtered = [n for n in nominees if n.get("id") != nominee_id]
        if len(filtered) == len(nominees):
            return False
        data.setdefault("nominees", {})[user_id] = filtered
        self._write("slt.json", data)
        return True

    # --- ServiceNow ---

    def get_tickets(self, user_id: str) -> list[dict[str, Any]]:
        data = self._read("servicenow.json")
        return [t for t in data.get("tickets", []) if t.get("user_id") == user_id]

    def create_ticket(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._read("servicenow.json")
        tickets = data.setdefault("tickets", [])
        new_ticket = {
            "id": f"INC-{len(tickets) + 1:05d}",
            "user_id": user_id,
            "status": "open",
            **payload,
        }
        tickets.append(new_ticket)
        self._write("servicenow.json", data)
        return new_ticket

    # --- Policy ---

    def search_policies(self, query: str = "") -> list[dict[str, Any]]:
        data = self._read("policies.json")
        policies = data.get("policies", [])
        if not query:
            return policies
        q = query.lower()
        return [
            p
            for p in policies
            if q in p.get("title", "").lower() or q in p.get("summary", "").lower()
        ]

    def get_policy(self, policy_id: str) -> dict[str, Any] | None:
        data = self._read("policies.json")
        for policy in data.get("policies", []):
            if policy.get("id") == policy_id:
                return policy
        return None


data_service = DataService()
