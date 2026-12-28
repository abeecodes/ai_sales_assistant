from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from sales_assistant.infrastructure.database.base import (
    Base,
    UUIDPrimaryKeyMixin,
)


class CustomerInformationHistory(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "customer_information_history"

    __table_args__ = (
        CheckConstraint(
            "field_name IN ("
            "'full_name', 'company_name', 'preferred_contact_method', "
            "'email', 'phone'"
            ")",
            name="valid_field_name",
        ),
        Index(
            "ix_customer_information_history_customer_id",
            "customer_id",
        ),
        Index(
            "ix_customer_information_history_contact_id",
            "contact_id",
        ),
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)",
            name="valid_confidence_score",
        ),
    )

    customer_id: Mapped[UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
    )

    contact_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("customer_contacts.id", ondelete="SET NULL"),
        nullable=True,
    )

    field_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    previous_value: Mapped[Any | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    new_value: Mapped[Any | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    source: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    confidence_score: Mapped[float | None] = mapped_column(
        nullable=True,
    )

    is_correction: Mapped[bool] = mapped_column(
        default=False,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    customer: Mapped[Customer] = relationship()

    contact: Mapped[CustomerContact | None] = relationship()


# TYPE_CHECKING imports avoid runtime circular imports.
if TYPE_CHECKING:
    from sales_assistant.infrastructure.database.models.customer import (
        Customer,
        CustomerContact,
    )
