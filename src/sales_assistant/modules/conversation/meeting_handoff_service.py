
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
        preferred_datetime: datetime,
        meeting_method: str,
        lead_id: UUID | None = None,
        timezone_name: str = "Asia/Dubai",
        duration_minutes: int = 30,
        customer_notes: str | None = None,
    ):
        """
        Create a meeting after the customer explicitly accepts
        a sales consultation and provides the required details.
        """

        conversation = await self.conversation_repository.get_active(
            conversation_id
        )

        if conversation is None:
            raise ValueError(
                "Conversation does not exist or is not active."
            )

        metadata = dict(conversation.metadata_json or {})
        handoff = dict(metadata.get("sales_handoff", {}))

        if handoff.get("meeting_requested"):
            existing_meetings = (
                await self.meeting_repository.get_by_conversation(
                    conversation_id
                )
            )

            active_meeting = next(
                (
                    meeting
                    for meeting in existing_meetings
                    if meeting.status in {
                        "requested",
                        "confirmed",
                        "rescheduled",
                    }
                ),
                None,
            )

            if active_meeting is not None:
                raise ValueError(
                    "A meeting request already exists for this conversation."
                )

        meeting = await self.meeting_service.request_meeting(
            customer_id=customer_id,
            lead_id=lead_id,
            conversation_id=conversation_id,
            preferred_datetime=preferred_datetime,
            meeting_method=meeting_method,
            timezone_name=timezone_name,
            duration_minutes=duration_minutes,
            customer_notes=customer_notes,
        )

        handoff.update(
            {
                "consultation_accepted": True,
                "meeting_requested": True,
                "meeting_id": str(meeting.id),
                "meeting_status": "requested",
            }
        )

        metadata["sales_handoff"] = handoff

        await self.conversation_repository.update_metadata(
            conversation_id,
            metadata,
        )

        await self.conversation_repository.update_stage(
            conversation_id,
            "meeting_requested",
        )

        return meeting
