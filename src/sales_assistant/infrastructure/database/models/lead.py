from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Numeric,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)

if TYPE_CHECKING:
    from sales_assistant.infrastructure.database.models.customer import Customer
    from sales_assistant.infrastructure.database.models.lead_qualification import (
        LeadQualification,
    )


class Lead(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "leads"

    __table_args__ = (
        CheckConstraint(
            "status IN ("
            "'new', 'qualifying', 'qualified', "
            "'meeting_scheduled', 'converted', 'lost', 'on_hold'"
            ")",
            name="valid_status",
        ),
        CheckConstraint(
            "jurisdiction IS NULL OR jurisdiction IN "
            "('mainland', 'freezone', 'offshore', 'undecided')",
            name="valid_jurisdiction",
        ),
        Index("ix_leads_customer_id", "customer_id"),
        Index("ix_leads_status", "status"),
    )

    customer_id: Mapped[UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )

    opportunity_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    business_activity: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    license_type: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )

    jurisdiction: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )
    qualifications: Mapped[list[LeadQualification]] = relationship(
        back_populates="lead",
        cascade="all, delete-orphan",
    )

    budget_amount: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 2),
        nullable=True,
    )

    budget_currency: Mapped[str] = mapped_column(
        String(3),
        default="AED",
        nullable=False,
    )

    expected_start_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    expected_start_timeline: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="new",
        nullable=False,
    )

    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    customer: Mapped[Customer] = relationship(
        back_populates="leads",
    )
