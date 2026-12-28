from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    text,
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


class Customer(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "customers"

    __table_args__ = (
        Index("ix_customers_full_name", "full_name"),
        Index("ix_customers_company_name", "company_name"),
    )

    full_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    company_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    preferred_contact_method: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    contacts: Mapped[list[CustomerContact]] = relationship(
        back_populates="customer",
        cascade="all, delete-orphan",
    )

    leads: Mapped[list[Lead]] = relationship(
        back_populates="customer",
    )


class CustomerContact(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "customer_contacts"

    __table_args__ = (
        CheckConstraint(
            "contact_type IN ('email', 'phone')",
            name="valid_contact_type",
        ),
        UniqueConstraint(
            "customer_id",
            "contact_type",
            "normalized_value",
            name="uq_customer_contact_normalized",
        ),
        Index(
            "uq_customer_primary_contact",
            "customer_id",
            "contact_type",
            unique=True,
            postgresql_where=text("is_primary = true"),
        ),
        Index(
            "ix_customer_contacts_normalized",
            "contact_type",
            "normalized_value",
        ),
    )

    customer_id: Mapped[UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
    )

    contact_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    contact_value: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    normalized_value: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    is_primary: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    is_verified: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    customer: Mapped[Customer] = relationship(
        back_populates="contacts",
    )
