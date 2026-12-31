from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    MeetingRepository,
)
from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)


class MeetingHandoffService:
    """Coordinates customer acceptance and sales meeting requests."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.conversation_repository = ConversationRepository(session)
        self.meeting_repository = MeetingRepository(session)
        self.meeting_service = MeetingManagementService(session)

    async def request_sales_consultation(
        self,
        *,
        conversation_id: UUID,
        customer_id: UUID,
        lead_id: UUID | None = None,
        preferred_datetime: datetime,
        meeting_method: str,
        timezone_name: str = "Asia/Dubai",
        duration_minutes: int = 30,
        customer_notes: str | None = None,
    ) -> Meeting:

        conversation = await self.conversation_repository.get_by_id(
            conversation_id
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        if conversation.status != "active":
            raise ValueError(
                "Conversation does not exist or is not active."
            )

        if meeting_method not in {"phone", "google_meet"}:
            raise ValueError("Invalid meeting method.")

        # Find existing meeting requests for this conversation.
        meetings = await self.meeting_repository.get_by_conversation(
            conversation_id
        )

        active_statuses = {
            "requested",
            "confirmed",
            "rescheduled",
        }

        active_meeting = next(
            (
                meeting
                for meeting in meetings
                if meeting.status in active_statuses
            ),
            None,
        )
        if active_meeting is not None:
            if active_meeting.customer_id != customer_id:
                raise ValueError(
                    "Existing meeting does not belong to this customer."
                )

            if (
                lead_id is not None
                and active_meeting.lead_id != lead_id
            ):
                raise ValueError(
                    "Existing meeting does not belong to this lead."
                )
        if active_meeting is not None:

            same_datetime = (
                active_meeting.preferred_datetime == preferred_datetime
            )

            same_method = (
                active_meeting.meeting_method == meeting_method
            )

            same_timezone = (
                active_meeting.timezone == timezone_name
            )

            # No change: return the existing meeting.
            if same_datetime and same_method and same_timezone:
                meeting = active_meeting

            else:
                # Update the existing meeting rather than creating
                # another meeting record.
                meeting = await self.meeting_service.reschedule_meeting(
                    meeting_id=active_meeting.id,
                    new_datetime=preferred_datetime,
                    meeting_method=meeting_method,
                    timezone_name=timezone_name,
                )

        else:
            # No active meeting: create the first request.
            meeting = await self.meeting_service.request_meeting(
                customer_id=customer_id,
                lead_id=lead_id,
                conversation_id=conversation_id,
                preferred_datetime=preferred_datetime,
                meeting_method=meeting_method,
                timezone_name=timezone_name,
                duration_minutes=duration_minutes,
                customer_notes=(
                    customer_notes
                    or "Consultation requested through the InZone assistant."
                ),
            )

        # Use meeting_state as the single canonical metadata key.
        metadata = dict(conversation.metadata_json or {})
        meeting_state = dict(metadata.get("meeting_state", {}))

        meeting_state.update(
            {
                "consultation_accepted": True,
                "consultation_rejected": False,
                "consultation_offer_pending": False,
                "handoff_in_progress": False,
                "meeting_requested": True,
                "meeting_id": str(meeting.id),
                "meeting_status": meeting.status,
                "meeting_method": meeting.meeting_method,
                "preferred_datetime": meeting.preferred_datetime.isoformat(),
                "timezone_name": meeting.timezone,
            }
        )

        metadata["meeting_state"] = meeting_state

        # Migrate any old sales_handoff information, then remove
        # the duplicate state key.
        metadata.pop("sales_handoff", None)

        await self.conversation_repository.update_metadata(
            conversation_id,
            metadata,
        )

        await self.conversation_repository.update_stage(
            conversation_id,
            "meeting_requested",
        )

        await self.session.flush()

        return meeting