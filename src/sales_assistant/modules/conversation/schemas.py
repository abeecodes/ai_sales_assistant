from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

CustomerInformationField = Literal[
    "full_name",
    "company_name",
    "preferred_contact_method",
    "email",
    "phone",
]

ConversationStatus = Literal[
    "active",
    "completed",
    "handed_off",
    "archived",
]

MessageRole = Literal[
    "customer",
    "assistant",
    "system",
]

QualificationStatus = Literal[
    "missing",
    "provided",
    "unclear",
    "confirmed",
]

QualificationTopic = Literal[
    "budget",
    "business_activity",
    "license_requirement",
    "jurisdiction",
    "incorporation_location",
    "expected_start_timeline",
]


class CustomerInformationData(BaseModel):
    field_name: CustomerInformationField
    value: str = Field(min_length=1, max_length=255)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    is_correction: bool = False


class ConversationCreateRequest(BaseModel):
    channel: str = Field(default="web", min_length=1, max_length=50)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationMessageRequest(BaseModel):
    conversation_id: UUID | None = None
    message: str = Field(min_length=1, max_length=10000)
    channel: str = Field(default="web", min_length=1, max_length=50)


class QualificationData(BaseModel):
    topic: QualificationTopic
    value: Any | None = None
    status: QualificationStatus = "provided"
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    source_message_id: UUID | None = None
    is_correction: bool = False


class ConversationMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: MessageRole
    content: str
    created_at: datetime
    message_metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationQualificationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    topic: QualificationTopic
    value: Any | None = None
    status: QualificationStatus
    confidence_score: float | None = None
    source_message_id: UUID | None = None


class ConversationStateResponse(BaseModel):
    conversation_id: UUID
    status: ConversationStatus
    current_stage: str
    customer_id: UUID | None = None
    lead_id: UUID | None = None
    qualifications: list[ConversationQualificationResponse] = Field(default_factory=list)

    missing_topics: list[QualificationTopic] = Field(default_factory=list)

    completion_percentage: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
    )


class ConversationResponse(BaseModel):
    conversation_id: UUID
    customer_message: ConversationMessageResponse
    assistant_message: ConversationMessageResponse
    state: ConversationStateResponse


class ConversationHistoryResponse(BaseModel):
    conversation_id: UUID
    status: ConversationStatus
    current_stage: str
    customer_id: UUID | None = None
    lead_id: UUID | None = None
    messages: list[ConversationMessageResponse] = Field(default_factory=list)

    qualifications: list[ConversationQualificationResponse] = Field(default_factory=list)

    created_at: datetime
    updated_at: datetime
