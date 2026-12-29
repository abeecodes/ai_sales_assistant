
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

MeetingIntent = Literal[
    "none",
    "consultation_interest",
    "consultation_acceptance",
    "consultation_rejection",
    "meeting_cancellation",
]


MeetingMethod = Literal[
    "phone",
    "google_meet",
]


class MeetingIntentData(BaseModel):
    """
    Structured meeting-related information extracted
    from the latest customer message.
    """

    intent: MeetingIntent

    meeting_method: MeetingMethod | None = None

    # Preserve the customer's date/time expression or
    # an ISO-8601 datetime with timezone if confidently resolved.
    preferred_datetime: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    timezone_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    is_correction: bool = False

    
    @model_validator(mode="after")
    def validate_meeting_details(self):
        if self.preferred_datetime is not None:
            self.preferred_datetime = self.preferred_datetime.strip()

            if not self.preferred_datetime:
                raise ValueError(
                    "Preferred meeting datetime cannot be empty."
                )

        if self.timezone_name is not None:
            self.timezone_name = self.timezone_name.strip()

            if not self.timezone_name:
                raise ValueError(
                    "Timezone name cannot be empty."
                )

        return self

