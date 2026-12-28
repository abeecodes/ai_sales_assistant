from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Numeric,
    String,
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

if TYPE_CHECKING:
    from sales_assistant.infrastructure.database.models.lead import Lead


class LeadQualification(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "lead_qualifications"

    __table_args__ = (
        UniqueConstraint(
            "lead_id",
            "topic",
            name="uq_lead_qualifications_lead_topic",
        ),
        CheckConstraint(
            "topic IN ("
            "'budget', 'business_activity', 'license_type', "
            "'jurisdiction', 'incorporation_location', 'start_timeline'"
            ")",
            name="valid_topic",
        ),
        CheckConstraint(
            "status IN ('missing', 'provided', 'unclear', 'confirmed')",
            name="valid_status",
        ),
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)",
            name="valid_confidence_score",
        ),
        Index("ix_lead_qualifications_lead_id", "lead_id"),
    )

    lead_id: Mapped[UUID] = mapped_column(
        ForeignKey("leads.id", ondelete="CASCADE"),
        nullable=False,
    )

    topic: Mapped[str] = mapped_column(
        String(100),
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

    confidence_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 4),
        nullable=True,
    )

    source: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    is_correction: Mapped[bool] = mapped_column(
        default=False,
        nullable=False,
    )

    lead: Mapped[Lead] = relationship(
        back_populates="qualifications",
    )

    history: Mapped[list[LeadQualificationHistory]] = relationship(
        back_populates="qualification",
        cascade="all, delete-orphan",
    )


class LeadQualificationHistory(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "lead_qualification_history"

    __table_args__ = (
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)",
            name="valid_confidence_score",
        ),
        Index(
            "ix_lead_qualification_history_lead_id",
            "lead_id",
        ),
        Index(
            "ix_lead_qualification_history_qualification_id",
            "qualification_id",
        ),
    )

    lead_id: Mapped[UUID] = mapped_column(
        ForeignKey("leads.id", ondelete="CASCADE"),
        nullable=False,
    )

    qualification_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("lead_qualifications.id", ondelete="SET NULL"),
        nullable=True,
    )

    previous_value: Mapped[Any | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    new_value: Mapped[Any | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    previous_status: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    new_status: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    confidence_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 4),
        nullable=True,
    )

    is_correction: Mapped[bool] = mapped_column(
        default=False,
        nullable=False,
    )

    source: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    qualification: Mapped[LeadQualification | None] = relationship(
        back_populates="history",
    )
