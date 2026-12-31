from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.meeting import Meeting
from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    CustomerRepository,
    LeadQualificationRepository,
    LeadRepository,
    MeetingRepository,
)

class MeetingManagementService:
    """Business logic for managing customer meetings."""

    RESCHEDULABLE_STATUSES = {
        "requested",
        "confirmed",
        "rescheduled",
    }

    CANCELLABLE_STATUSES = {
        "requested",
        "confirmed",
        "rescheduled",
    }

    COMPLETABLE_STATUSES = {
        "confirmed",
        "rescheduled",
    }

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

        self.meeting_repository = MeetingRepository(session)
        self.customer_repository = CustomerRepository(session)
        self.lead_repository = LeadRepository(session)
        self.conversation_repository = ConversationRepository(session)
        self.lead_qualification_repository = LeadQualificationRepository(session)
    async def _get_post_cancellation_lead_status(
        self,
        lead_id: UUID,
    ) -> str:
        """Determine whether a cancelled meeting's lead is qualified."""

        qualifications = await self.lead_qualification_repository.get_all(lead_id)

        required_topics = {
            "budget",
            "business_activity",
            "license_type",
            "jurisdiction",
            "incorporation_location",
            "start_timeline",
        }

        completed_topics = {
            qualification.topic
            for qualification in qualifications
            if qualification.status in {"provided", "confirmed"}
        }

        if required_topics.issubset(completed_topics):
            return "qualified"

        return "qualifying"
    async def _update_lead_status(
        self,
        meeting: Meeting,
        status: str,
    ) -> None:
        """Update the associated lead status when a meeting changes."""

        if meeting.lead_id is None:
            return

        lead = await self.lead_repository.get_by_id(meeting.lead_id)

        if lead is None:
            raise ValueError("Meeting references a lead that does not exist.")

        await self.lead_repository.update_status(
            lead.id,
            status,
        )
    
    async def _sync_conversation_meeting_state(
        self,
        meeting: Meeting,
        *,
        meeting_requested: bool,
        meeting_status: str,
        conversation_stage: str,
    ) -> None:
        """Keep conversation metadata synchronised with the meeting record."""

        if meeting.conversation_id is None:
            return

        conversation = await self.conversation_repository.get_by_id(
            meeting.conversation_id
        )

        if conversation is None:
            return

        metadata = dict(conversation.metadata_json or {})
        meeting_state = dict(metadata.get("meeting_state", {}))

        meeting_state.update(
            {
                "meeting_requested": meeting_requested,
                "meeting_status": meeting_status,
                "meeting_id": str(meeting.id),
                "meeting_method": meeting.meeting_method,
                "preferred_datetime": (
                    meeting.preferred_datetime.isoformat()
                    if meeting.preferred_datetime
                    else None
                ),
                "timezone_name": meeting.timezone,
                "handoff_in_progress": False,
            }
        )

        metadata["meeting_state"] = meeting_state
        metadata.pop("sales_handoff", None)

        await self.conversation_repository.update_metadata(
            meeting.conversation_id,
            metadata,
        )

        await self.conversation_repository.update_stage(
            meeting.conversation_id,
            conversation_stage,
        )

        
    # --------------------------------------------------
    # REQUEST MEETING
    # --------------------------------------------------

    async def request_meeting(
        self,
        *,
        customer_id: UUID,
        preferred_datetime: datetime,
        meeting_method: str,
        lead_id: UUID | None = None,
        conversation_id: UUID | None = None,
        timezone_name: str = "Asia/Dubai",
        duration_minutes: int = 30,
        customer_notes: str | None = None,
    ) -> Meeting:
        """
        Create a meeting request after validating its CRM references.
        """

        self._validate_datetime(preferred_datetime)

        customer = await self.customer_repository.get_by_id(customer_id)

        if customer is None:
            raise ValueError("Customer not found.")

        if lead_id is not None:
            lead = await self.lead_repository.get_by_id(lead_id)

            if lead is None:
                raise ValueError("Lead not found.")

            if lead.customer_id != customer_id:
                raise ValueError("Lead does not belong to the specified customer.")

        if conversation_id is not None:
            conversation = await self.conversation_repository.get_by_id(conversation_id)

            if conversation is None:
                raise ValueError("Conversation not found.")

            if conversation.customer_id is not None and conversation.customer_id != customer_id:
                raise ValueError("Conversation does not belong to the specified customer.")

            if (
                conversation.lead_id is not None
                and lead_id is not None
                and conversation.lead_id != lead_id
            ):
                raise ValueError("Conversation does not belong to the specified lead.")

        return await self.meeting_repository.create(
            customer_id=customer_id,
            lead_id=lead_id,
            conversation_id=conversation_id,
            preferred_datetime=preferred_datetime,
            meeting_method=meeting_method,
            timezone=timezone_name,
            duration_minutes=duration_minutes,
            status="requested",
            customer_notes=customer_notes,
        )

    # --------------------------------------------------
    # RETRIEVE MEETING
    # --------------------------------------------------

    async def get_meeting(
        self,
        meeting_id: UUID,
    ) -> Meeting:
        meeting = await self.meeting_repository.get_by_id(meeting_id)

        if meeting is None:
            raise ValueError("Meeting not found.")

        return meeting

    async def get_customer_meetings(
        self,
        customer_id: UUID,
    ) -> list[Meeting]:

        customer = await self.customer_repository.get_by_id(customer_id)

        if customer is None:
            raise ValueError("Customer not found.")

        return await self.meeting_repository.get_by_customer(customer_id)

    # --------------------------------------------------
    # CONFIRM MEETING
    # --------------------------------------------------

    async def confirm_meeting(
        self,
        *,
        meeting_id: UUID,
        scheduled_datetime: datetime,
        executive_name: str | None = None,
        executive_email: str | None = None,
        meeting_link: str | None = None,
    ) -> Meeting:
        meeting = await self.get_meeting(meeting_id)

        if meeting.status not in {"requested", "rescheduled"}:
            raise ValueError("Only requested or rescheduled meetings can be confirmed.")

        self._validate_datetime(scheduled_datetime)

        if (
            meeting.meeting_method == "google_meet"
            and meeting_link is not None
            and not meeting_link.strip()
        ):
            raise ValueError("Meeting link cannot be empty.")

        updates = {
            "scheduled_datetime": scheduled_datetime,
            "executive_name": executive_name,
            "executive_email": executive_email,
            "meeting_link": meeting_link,
        }

        await self.meeting_repository.update(
            meeting_id,
            **updates,
        )

        confirmed = await self.meeting_repository.update_status(
            meeting_id,
            "confirmed",
        )

        if confirmed is None:
            raise ValueError("Meeting not found.")

        await self._update_lead_status(
            confirmed,
            "meeting_scheduled",
        )

        await self._sync_conversation_meeting_state(
            confirmed,
            meeting_requested=True,
            meeting_status="confirmed",
            conversation_stage="meeting_confirmed",
        )

        return confirmed

    # --------------------------------------------------
    # RESCHEDULE MEETING
    # --------------------------------------------------

    async def reschedule_meeting(
        self,
        *,
        meeting_id: UUID,
        new_datetime: datetime,
        meeting_link: str | None = None,
        meeting_method: str | None = None,
        timezone_name: str | None = None,
    ) -> Meeting:

        meeting = await self.get_meeting(meeting_id)

        if meeting.status not in self.RESCHEDULABLE_STATUSES:
            raise ValueError(
                "This meeting cannot be rescheduled in its current status."
            )

        self._validate_datetime(new_datetime)

        if meeting_method is not None and meeting_method not in {
            "phone",
            "google_meet",
        }:
            raise ValueError("Invalid meeting method.")

        updates = {
            "preferred_datetime": new_datetime,
            "scheduled_datetime": None,
        }

        if meeting_method is not None:
            updates["meeting_method"] = meeting_method

        if timezone_name is not None:
            updates["timezone"] = timezone_name

        if meeting_link is not None:
            updates["meeting_link"] = meeting_link

        await self.meeting_repository.update(
            meeting_id,
            **updates,
        )

        updated = await self.meeting_repository.update_status(
            meeting_id,
            "rescheduled",
        )

        if updated is None:
            raise ValueError("Meeting not found.")

        await self._update_lead_status(
            updated,
            "meeting_scheduled",
        )

        await self._sync_conversation_meeting_state(
            updated,
            meeting_requested=True,
            meeting_status="rescheduled",
            conversation_stage="meeting_rescheduled",
        )

        return updated

    # --------------------------------------------------
    # CANCEL MEETING
    # --------------------------------------------------

    async def cancel_meeting(
        self,
        meeting_id: UUID,
        internal_notes: str | None = None,
    ) -> Meeting:

        meeting = await self.get_meeting(meeting_id)

        if meeting.status not in self.CANCELLABLE_STATUSES:
            raise ValueError("This meeting cannot be cancelled in its current status.")

        if internal_notes is not None:
            await self.meeting_repository.update(
                meeting_id,
                internal_notes=internal_notes,
            )

        cancelled = await self.meeting_repository.update_status(
            meeting_id,
            "cancelled",
        )

        if cancelled is None:
            raise ValueError("Meeting not found.")

        if cancelled.lead_id is not None:
            lead_status = await self._get_post_cancellation_lead_status(
                cancelled.lead_id
            )

            await self.lead_repository.update_status(
                cancelled.lead_id,
                lead_status,
            )

        await self._sync_conversation_meeting_state(
            cancelled,
            meeting_requested=False,
            meeting_status="cancelled",
            conversation_stage="meeting_cancelled",
        )

        return cancelled

    # --------------------------------------------------
    # COMPLETE MEETING
    # --------------------------------------------------

    async def complete_meeting(
        self,
        meeting_id: UUID,
        internal_notes: str | None = None,
    ) -> Meeting:
        meeting = await self.get_meeting(meeting_id)

        if meeting.status not in self.COMPLETABLE_STATUSES:
            raise ValueError(
                "Only confirmed or rescheduled meetings can be completed."
            )

        if internal_notes is not None:
            await self.meeting_repository.update(
                meeting_id,
                internal_notes=internal_notes,
            )

        completed = await self.meeting_repository.update_status(
            meeting_id,
            "completed",
        )

        if completed is None:
            raise ValueError("Meeting not found.")

        # Keep the conversation lifecycle aligned with the meeting.
        await self._sync_conversation_meeting_state(
            completed,
            meeting_requested=True,
            meeting_status="completed",
            conversation_stage="meeting_completed",
        )

        return completed


    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_datetime(value: datetime) -> None:
        if not isinstance(value, datetime):
            raise ValueError("Meeting date/time must be a datetime value.")

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Meeting date/time must include timezone information.")

        if value <= datetime.now(UTC):
            raise ValueError("Meeting date/time must be in the future.")
