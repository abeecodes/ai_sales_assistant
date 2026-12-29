
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.customer_information_history import (
    CustomerInformationHistory,
)

CUSTOMER_INFORMATION_FIELDS = (
    "full_name",
    "company_name",
    "preferred_contact_method",
    "email",
    "phone",
)


class CustomerInformationHistoryRepository:
    """Repository for auditing customer information changes."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        customer_id: UUID,
        field_name: str,
        previous_value: Any = None,
        new_value: Any = None,
        contact_id: UUID | None = None,
        source: str | None = None,
        confidence_score: float | None = None,
        is_correction: bool = False,
    ) -> CustomerInformationHistory:
        """Create an immutable customer information history record."""

        self._validate_field_name(field_name)

        if confidence_score is not None and not 0 <= confidence_score <= 1:
            raise ValueError("confidence_score must be between 0 and 1")

        if field_name in {"email", "phone"} and contact_id is None:
            raise ValueError(
                f"contact_id is required for {field_name} history."
            )

        history = CustomerInformationHistory(
            customer_id=customer_id,
            contact_id=contact_id,
            field_name=field_name,
            previous_value=previous_value,
            new_value=new_value,
            source=source,
            confidence_score=confidence_score,
            is_correction=is_correction,
        )

        self.session.add(history)
        await self.session.flush()

        return history

    async def get_by_id(
        self,
        history_id: UUID,
    ) -> CustomerInformationHistory | None:
        result = await self.session.execute(
            select(CustomerInformationHistory).where(
                CustomerInformationHistory.id == history_id
            )
        )

        return result.scalar_one_or_none()

    async def get_by_customer(
        self,
        customer_id: UUID,
        limit: int | None = None,
    ) -> list[CustomerInformationHistory]:
        statement = (
            select(CustomerInformationHistory)
            .where(
                CustomerInformationHistory.customer_id == customer_id
            )
            .order_by(
                CustomerInformationHistory.created_at.asc(),
                CustomerInformationHistory.id.asc(),
            )
        )

        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be greater than zero")

            # Retrieve the latest records, then return chronologically.
            statement = (
                select(CustomerInformationHistory)
                .where(
                    CustomerInformationHistory.customer_id == customer_id
                )
                .order_by(
                    CustomerInformationHistory.created_at.desc(),
                    CustomerInformationHistory.id.desc(),
                )
                .limit(limit)
            )

            result = await self.session.execute(statement)
            history = list(result.scalars().all())
            return list(reversed(history))

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_by_contact(
        self,
        contact_id: UUID,
    ) -> list[CustomerInformationHistory]:
        statement = (
            select(CustomerInformationHistory)
            .where(
                CustomerInformationHistory.contact_id == contact_id
            )
            .order_by(
                CustomerInformationHistory.created_at.asc(),
                CustomerInformationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_by_field(
        self,
        customer_id: UUID,
        field_name: str,
    ) -> list[CustomerInformationHistory]:
        self._validate_field_name(field_name)

        statement = (
            select(CustomerInformationHistory)
            .where(
                CustomerInformationHistory.customer_id == customer_id,
                CustomerInformationHistory.field_name == field_name,
            )
            .order_by(
                CustomerInformationHistory.created_at.asc(),
                CustomerInformationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_corrections(
        self,
        customer_id: UUID,
    ) -> list[CustomerInformationHistory]:
        statement = (
            select(CustomerInformationHistory)
            .where(
                CustomerInformationHistory.customer_id == customer_id,
                CustomerInformationHistory.is_correction.is_(True),
            )
            .order_by(
                CustomerInformationHistory.created_at.asc(),
                CustomerInformationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    @staticmethod
    def _validate_field_name(field_name: str) -> None:
        if field_name not in CUSTOMER_INFORMATION_FIELDS:
            raise ValueError(
                f"Unsupported customer information field: {field_name}"
            )
