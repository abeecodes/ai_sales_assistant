from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------
# TYPES
# ---------------------------------------------------------

MemoryMessageRole = Literal[
    "customer",
    "assistant",
    "system",
]

MemoryQualificationStatus = Literal[
    "missing",
    "provided",
    "unclear",
    "confirmed",
]

MemoryConversationStatus = Literal[
    "active",
    "completed",
    "handed_off",
    "archived",
]

MemoryQualificationTopic = Literal[
    "budget",
    "business_activity",
    "license_requirement",
    "jurisdiction",
    "incorporation_location",
    "expected_start_timeline",
]


# ---------------------------------------------------------
# SHARED VALIDATION
# ---------------------------------------------------------


def validate_aware_datetime(value: datetime) -> datetime:
    """Ensure that a datetime contains timezone information."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Datetime must be timezone-aware.")

    return value.astimezone(UTC)


# ---------------------------------------------------------
# MESSAGE MEMORY
# ---------------------------------------------------------


class MemoryMessage(BaseModel):
    """Represents a single message stored in Redis conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: MemoryMessageRole

    content: str = Field(
        min_length=1,
        max_length=10000,
    )

    message_id: UUID | None = None

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    message_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        return validate_aware_datetime(value)


# ---------------------------------------------------------
# QUALIFICATION MEMORY
# ---------------------------------------------------------


class MemoryQualification(BaseModel):
    """Cached qualification information extracted from the conversation."""

    model_config = ConfigDict(extra="forbid")

    topic: MemoryQualificationTopic

    value: Any | None = None

    status: MemoryQualificationStatus = "missing"

    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
    )

    source_message_id: UUID | None = None

    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("updated_at")
    @classmethod
    def validate_updated_at(cls, value: datetime) -> datetime:
        return validate_aware_datetime(value)


# ---------------------------------------------------------
# COMPLETE CONVERSATION MEMORY
# ---------------------------------------------------------


class ConversationMemory(BaseModel):
    """
    Complete short-term conversation memory stored in Redis.

    PostgreSQL remains the permanent source of truth.
    Redis stores a temporary representation of recent messages
    and the latest qualification state.
    """

    model_config = ConfigDict(extra="forbid")

    conversation_id: UUID

    status: MemoryConversationStatus = "active"

    current_stage: str = "initial"

    messages: list[MemoryMessage] = Field(default_factory=list)

    qualifications: list[MemoryQualification] = Field(default_factory=list)

    missing_topics: list[MemoryQualificationTopic] = Field(default_factory=list)

    completed_topics: list[MemoryQualificationTopic] = Field(default_factory=list)

    completion_percentage: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
    )

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    last_activity_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator(
        "created_at",
        "updated_at",
        "last_activity_at",
    )
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        return validate_aware_datetime(value)

    @model_validator(mode="after")
    def validate_unique_topics(self) -> ConversationMemory:
        """Prevent duplicate qualification and progress topics."""

        qualification_topics = [item.topic for item in self.qualifications]

        if len(qualification_topics) != len(set(qualification_topics)):
            raise ValueError("Duplicate qualification topics are not allowed.")

        if len(self.missing_topics) != len(set(self.missing_topics)):
            raise ValueError("Duplicate missing topics are not allowed.")

        if len(self.completed_topics) != len(set(self.completed_topics)):
            raise ValueError("Duplicate completed topics are not allowed.")

        overlap = set(self.missing_topics) & set(self.completed_topics)

        if overlap:
            raise ValueError("A topic cannot be both missing and completed.")

        return self

    @property
    def message_count(self) -> int:
        return len(self.messages)

    def trim_history(self, limit: int = 20) -> None:
        """Keep only the latest N messages in Redis memory."""

        if limit < 1:
            raise ValueError("History limit must be at least 1.")

        self.messages = self.messages[-limit:]

    def refresh_activity(self) -> None:
        """Update activity timestamps."""

        now = datetime.now(UTC)

        self.updated_at = now
        self.last_activity_at = now
