from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

MeetingMethod = Literal["phone", "google_meet"]

MeetingStatus = Literal[
    "requested",
    "confirmed",
    "rescheduled",
    "completed",
    "cancelled",
]


class MeetingBaseSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------
# CREATE MEETING
# --------------------------------------------------


class MeetingCreateRequest(BaseModel):
    customer_id: UUID
    lead_id: UUID | None = None
    conversation_id: UUID | None = None

    meeting_method: MeetingMethod
    preferred_datetime: AwareDatetime

    timezone: str = Field(
        default="Asia/Dubai",
        min_length=1,
        max_length=100,
    )

    duration_minutes: int = Field(
        default=30,
        ge=15,
        le=240,
    )

    customer_notes: str | None = Field(
        default=None,
        max_length=5000,
    )


# --------------------------------------------------
# CONFIRM MEETING
# --------------------------------------------------


class MeetingConfirmRequest(BaseModel):
    scheduled_datetime: AwareDatetime

    executive_name: str | None = Field(
        default=None,
        max_length=255,
    )

    executive_email: str | None = Field(
        default=None,
        max_length=255,
    )

    meeting_link: str | None = None


# --------------------------------------------------
# RESCHEDULE MEETING
# --------------------------------------------------


class MeetingRescheduleRequest(BaseModel):
    new_datetime: AwareDatetime
    meeting_link: str | None = None


# --------------------------------------------------
# CANCEL / COMPLETE MEETING
# --------------------------------------------------


class MeetingActionRequest(BaseModel):
    internal_notes: str | None = Field(
        default=None,
        max_length=5000,
    )


# --------------------------------------------------
# MEETING RESPONSE
# --------------------------------------------------


class MeetingResponse(MeetingBaseSchema):
    id: UUID

    customer_id: UUID
    lead_id: UUID | None
    conversation_id: UUID | None

    meeting_method: MeetingMethod

    preferred_datetime: datetime
    scheduled_datetime: datetime | None

    timezone: str
    duration_minutes: int

    status: MeetingStatus

    executive_name: str | None
    executive_email: str | None

    meeting_link: str | None

    customer_notes: str | None
    internal_notes: str | None

    metadata_json: dict[str, Any]

    created_at: datetime
    updated_at: datetime
