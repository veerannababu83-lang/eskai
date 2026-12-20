import json

from datetime import datetime

from semantic_kernel.functions import kernel_function

from app.services.data_service import data_service
from app.services.hr_data import hr_data
from app.services.servicenow_service import get_servicenow_service


class LeavePlugin:
    """Semantic Kernel plugin for leave data — swap DataService for MCP later."""

    @kernel_function(description="Get leave balance for an employee")
    def get_balance(self, user_id: str) -> str:
        return json.dumps(hr_data.get_leave_balance(user_id))

    @kernel_function(description="Get leave requests for an employee")
    def get_requests(self, user_id: str) -> str:
        return json.dumps(hr_data.get_leave_requests(user_id))

    @kernel_function(
        description=(
            "Submit a leave request. Use ISO dates (YYYY-MM-DD). "
            "leave_type must be annual, sick, or casual."
        )
    )
    def apply_leave(
        self,
        user_id: str,
        leave_type: str,
        from_date: str,
        to_date: str,
        reason: str = "",
    ) -> str:
        try:
            start = datetime.fromisoformat(from_date)
            end = datetime.fromisoformat(to_date)
            days = (end - start).days + 1
            if days < 1:
                return json.dumps({"error": "to_date must be on or after from_date"})
        except ValueError:
            return json.dumps({"error": "Dates must be YYYY-MM-DD"})

        request = hr_data.create_leave_request(
            user_id,
            {
                "type": leave_type.lower(),
                "from_date": from_date,
                "to_date": to_date,
                "days": days,
                "reason": reason,
            },
        )
        balance = hr_data.get_leave_balance(user_id)
        return json.dumps({"request": request, "updated_balance": balance})


class HolidayPlugin:
    @kernel_function(description="Get company holidays, optionally filtered by location")
    def get_holidays(self, location: str = "") -> str:
        loc = location if location else None
        return json.dumps(hr_data.get_holidays(loc))


class SLTPlugin:
    @kernel_function(description="Get Staff Leisure Travel nominees for an employee")
    def get_nominees(self, user_id: str) -> str:
        return json.dumps(hr_data.get_slt_profile(user_id))

    @kernel_function(description="Add a Staff Leisure Travel nominee")
    def add_nominee(
        self,
        user_id: str,
        name: str,
        relationship: str,
        date_of_birth: str,
        passport_number: str = "",
    ) -> str:
        nominee = hr_data.add_slt_nominee(
            user_id,
            {
                "name": name,
                "relationship": relationship,
                "date_of_birth": date_of_birth,
                "passport_number": passport_number,
            },
        )
        return json.dumps({"nominee": nominee, "all_nominees": hr_data.get_slt_nominees(user_id)})

    @kernel_function(description="Update a Staff Leisure Travel nominee by ID")
    def update_nominee(self, user_id: str, nominee_id: str, field: str, value: str) -> str:
        updated = hr_data.update_slt_nominee(user_id, nominee_id, {field: value})
        if not updated:
            return json.dumps({"error": f"Nominee {nominee_id} not found"})
        return json.dumps({"nominee": updated, "all_nominees": hr_data.get_slt_nominees(user_id)})

    @kernel_function(description="Delete a Staff Leisure Travel nominee by ID")
    def delete_nominee(self, user_id: str, nominee_id: str) -> str:
        deleted = hr_data.delete_slt_nominee(user_id, nominee_id)
        if not deleted:
            return json.dumps({"error": f"Nominee {nominee_id} not found"})
        return json.dumps({"all_nominees": hr_data.get_slt_nominees(user_id)})


class ServiceNowPlugin:
    @kernel_function(
        description="Get details/status of a ServiceNow HR case by its ticket number, e.g. 'HRC0057993'"
    )
    def get_hr_case_details(self, ticket_number: str) -> str:
        return json.dumps(get_servicenow_service().get_hr_case_details(ticket_number))


class PolicyPlugin:
    @kernel_function(description="Search HR policies by keyword")
    def search(self, query: str = "") -> str:
        return json.dumps(data_service.search_policies(query))
