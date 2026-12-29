
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.meeting import Meeting


class MeetingRepository:
    VALID_STATUSES = {
        "requested",
        "confirmed",
        "rescheduled",
        "completed",
        "cancelled",
    }

    VALID_METHODS = {
        "phone",
        "google_meet",
    }

    ALLOWED_UPDATE_FIELDS = {
        "meeting_method",
        "preferred_datetime",
        "scheduled_datetime",
        "timezone",
        "duration_minutes",
        "executive_name",
        "executive_email",
        "meeting_link",
        "customer_notes",
        "internal_notes",
        "metadata_json",
    }

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # --------------------------------------------------
    # CREATE
    # --------------------------------------------------

    async def create(
        self,
        customer_id: UUID,
        preferred_datetime: datetime,
        meeting_method: str,
        lead_id: UUID | None = None,
        conversation_id: UUID | None = None,
        timezone: str = "Asia/Dubai",
        duration_minutes: int = 30,
        status: str = "requested",
        executive_name: str | None = None,
        executive_email: str | None = None,
        customer_notes: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Meeting:

        self._validate_status(status)
        self._validate_method(meeting_method)
        self._validate_duration(duration_minutes)

        meeting = Meeting(
            customer_id=customer_id,
            lead_id=lead_id,
            conversation_id=conversation_id,
            meeting_method=meeting_method,
            preferred_datetime=preferred_datetime,
            timezone=timezone,
            duration_minutes=duration_minutes,
            status=status,
            executive_name=executive_name,
            executive_email=executive_email,
            customer_notes=customer_notes,
            metadata_json=metadata_json or {},
        )

        self.session.add(meeting)
        await self.session.flush()

        return meeting

    # --------------------------------------------------
    # RETRIEVE
    # --------------------------------------------------

    async def get_by_id(
        self,
        meeting_id: UUID,
    ) -> Meeting | None:

        result = await self.session.execute(
            select(Meeting).where(Meeting.id == meeting_id)
        )

        return result.scalar_one_or_none()

    async def get_by_customer(
        self,
        customer_id: UUID,
    ) -> list[Meeting]:

        result = await self.session.execute(
            select(Meeting)
            .where(Meeting.customer_id == customer_id)
            .order_by(Meeting.created_at.desc())
        )

        return list(result.scalars().all())

    async def get_by_lead(
        self,
        lead_id: UUID,
    ) -> list[Meeting]:

        result = await self.session.execute(
            select(Meeting)
            .where(Meeting.lead_id == lead_id)
            .order_by(Meeting.created_at.desc())
        )

        return list(result.scalars().all())

    async def get_by_conversation(
        self,
        conversation_id: UUID,
    ) -> list[Meeting]:

        result = await self.session.execute(
            select(Meeting)
            .where(Meeting.conversation_id == conversation_id)
            .order_by(Meeting.created_at.desc())
        )

        return list(result.scalars().all())

    async def get_by_status(
        self,
        status: str,
        limit: int = 50,
    ) -> list[Meeting]:

        self._validate_status(status)

        if limit < 1:
            raise ValueError("Limit must be greater than zero.")

        result = await self.session.execute(
            select(Meeting)
            .where(Meeting.status == status)
            .order_by(Meeting.preferred_datetime.asc())
            .limit(limit)
        )

        return list(result.scalars().all())

    async def list_recent(
        self,
        limit: int = 50,
    ) -> list[Meeting]:

        if limit < 1:
            raise ValueError("Limit must be greater than zero.")

        result = await self.session.execute(
            select(Meeting)
            .order_by(Meeting.created_at.desc())
            .limit(limit)
        )

        return list(result.scalars().all())

    # --------------------------------------------------
    # UPDATE
    # --------------------------------------------------

    async def update(
        self,
        meeting_id: UUID,
        **updates: Any,
    ) -> Meeting | None:

        invalid_fields = set(updates) - self.ALLOWED_UPDATE_FIELDS

        if invalid_fields:
            raise ValueError(
                f"Invalid meeting update fields: {sorted(invalid_fields)}"
            )

        meeting = await self.get_by_id(meeting_id)

        if meeting is None:
            return None

        if "meeting_method" in updates:
            self._validate_method(updates["meeting_method"])

        if "duration_minutes" in updates:
            self._validate_duration(updates["duration_minutes"])

        for field, value in updates.items():
            setattr(meeting, field, value)

        await self.session.flush()

        return meeting

    # --------------------------------------------------
    # STATUS UPDATE
    # --------------------------------------------------

    async def update_status(
        self,
        meeting_id: UUID,
        status: str,
    ) -> Meeting | None:

        self._validate_status(status)

        meeting = await self.get_by_id(meeting_id)

        if meeting is None:
            return None

        meeting.status = status

        await self.session.flush()

        return meeting

    # --------------------------------------------------
    # DELETE
    # --------------------------------------------------

    async def delete(
        self,
        meeting_id: UUID,
    ) -> bool:

        meeting = await self.get_by_id(meeting_id)

        if meeting is None:
            return False

        await self.session.delete(meeting)
        await self.session.flush()

        return True

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    @classmethod
    def _validate_status(cls, status: str) -> None:

        if status not in cls.VALID_STATUSES:
            raise ValueError(
                f"Invalid meeting status: {status}"
            )

    @classmethod
    def _validate_method(cls, method: str) -> None:

        if method not in cls.VALID_METHODS:
            raise ValueError(
                f"Invalid meeting method: {method}"
            )

    @staticmethod
    def _validate_duration(duration: int) -> None:

        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("Meeting duration must be an integer.")

        if not 15 <= duration <= 240:
            raise ValueError(
                "Meeting duration must be between 15 and 240 minutes."
            )
