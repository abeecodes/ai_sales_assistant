
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class Conversation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "conversations"

    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'completed', 'handed_off', 'archived')",
            name="valid_status",
        ),
        Index("ix_conversations_status", "status"),
        Index("ix_conversations_created_at", "created_at"),
    )

    channel: Mapped[str] = mapped_column(
        String(50),
        default="web",
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="active",
        nullable=False,
    )

    current_stage: Mapped[str] = mapped_column(
        String(100),
        default="initial",
        nullable=False,
    )

    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    messages: Mapped[list[ConversationMessage]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationMessage.created_at",
    )

    qualifications: Mapped[list[ConversationQualification]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )


class ConversationMessage(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "conversation_messages"

    __table_args__ = (
        CheckConstraint(
            "role IN ('customer', 'assistant', 'system')",
            name="valid_role",
        ),
        Index(
            "ix_conversation_messages_conversation_created",
            "conversation_id",
            "created_at",
        ),
    )

    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    message_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    conversation: Mapped[Conversation] = relationship(
        back_populates="messages",
    )

    extracted_qualifications: Mapped[list[ConversationQualification]] = (
        relationship(
            back_populates="source_message",
            foreign_keys="ConversationQualification.source_message_id",
        )
    )


class ConversationQualification(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "conversation_qualifications"

    __table_args__ = (
        UniqueConstraint(
            "conversation_id",
            "topic",
            name="uq_conversation_qualification_topic",
        ),
        CheckConstraint(
            "topic IN ("
            "'budget', "
            "'business_activity', "
            "'license_requirement', "
            "'jurisdiction', "
            "'incorporation_location', "
            "'expected_start_timeline'"
            ")",
            name="valid_topic",
        ),
        CheckConstraint(
            "status IN ('missing', 'provided', 'unclear', 'confirmed')",
            name="valid_status",
        ),
        CheckConstraint(
            "confidence_score IS NULL OR "
            "(confidence_score >= 0 AND confidence_score <= 1)",
            name="confidence_between_zero_and_one",
        ),
        Index(
            "ix_conversation_qualifications_topic_status",
            "topic",
            "status",
        ),
    )

    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    topic: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
    )

    value: Mapped[Any | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="missing",
        nullable=False,
    )

    confidence_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    source_message_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("conversation_messages.id", ondelete="SET NULL"),
        nullable=True,
    )

    conversation: Mapped[Conversation] = relationship(
        back_populates="qualifications",
    )

    source_message: Mapped[ConversationMessage | None] = relationship(
        back_populates="extracted_qualifications",
        foreign_keys=[source_message_id],
    )
