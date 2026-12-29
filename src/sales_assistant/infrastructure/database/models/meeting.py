
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from sales_assistant.infrastructure.database.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class Meeting(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "meetings"

    __table_args__ = (
        CheckConstraint(
            "status IN "
            "('requested', 'confirmed', 'rescheduled', "
            "'completed', 'cancelled')",
            name="valid_status",
        ),
        CheckConstraint(
            "meeting_method IN ('phone', 'google_meet')",
            name="valid_meeting_method",
        ),
        CheckConstraint(
            "duration_minutes BETWEEN 15 AND 240",
            name="valid_duration",
        ),
        Index("ix_meetings_customer_id", "customer_id"),
        Index("ix_meetings_lead_id", "lead_id"),
        Index("ix_meetings_conversation_id", "conversation_id"),
        Index("ix_meetings_status", "status"),
        Index("ix_meetings_preferred_datetime", "preferred_datetime"),
    )

    # --------------------------------------------------
    # CUSTOMER AND CRM REFERENCES
    # --------------------------------------------------

    customer_id: Mapped[UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )

    lead_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("leads.id", ondelete="SET NULL"),
        nullable=True,
    )

    conversation_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )

    # --------------------------------------------------
    # MEETING DETAILS
    # --------------------------------------------------

    meeting_method: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    preferred_datetime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    scheduled_datetime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    timezone: Mapped[str] = mapped_column(
        String(100),
        default="Asia/Dubai",
        nullable=False,
    )

    duration_minutes: Mapped[int] = mapped_column(
        Integer,
        default=30,
        nullable=False,
    )

    # --------------------------------------------------
    # MEETING STATUS
    # --------------------------------------------------

    status: Mapped[str] = mapped_column(
        String(30),
        default="requested",
        nullable=False,
    )

    # --------------------------------------------------
    # SALES EXECUTIVE DETAILS
    # --------------------------------------------------

    executive_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    executive_email: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    # --------------------------------------------------
    # MEETING INFORMATION
    # --------------------------------------------------

    meeting_link: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    customer_notes: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    internal_notes: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
