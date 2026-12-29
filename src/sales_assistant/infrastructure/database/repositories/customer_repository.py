from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.customer import Customer


class CustomerRepository:
    """Repository for customer records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        full_name: str | None = None,
        company_name: str | None = None,
        preferred_contact_method: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Customer:
        customer = Customer(
            full_name=full_name,
            company_name=company_name,
            preferred_contact_method=preferred_contact_method,
            metadata_json=metadata_json or {},
        )

        self.session.add(customer)
        await self.session.flush()

        return customer

    async def get_by_id(
        self,
        customer_id: UUID,
    ) -> Customer | None:
        result = await self.session.execute(select(Customer).where(Customer.id == customer_id))
        return result.scalar_one_or_none()

    async def get_by_name(
        self,
        full_name: str,
    ) -> list[Customer]:
        result = await self.session.execute(
            select(Customer)
            .where(Customer.full_name.ilike(full_name.strip()))
            .order_by(Customer.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_by_company_name(
        self,
        company_name: str,
    ) -> list[Customer]:
        result = await self.session.execute(
            select(Customer)
            .where(Customer.company_name.ilike(company_name.strip()))
            .order_by(Customer.created_at.desc())
        )
        return list(result.scalars().all())

    async def search(
        self,
        query: str,
        limit: int = 20,
    ) -> list[Customer]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        search_term = f"%{query.strip()}%"

        statement = (
            select(Customer)
            .where(Customer.full_name.ilike(search_term) | Customer.company_name.ilike(search_term))
            .order_by(Customer.updated_at.desc())
            .limit(limit)
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def update(
        self,
        customer_id: UUID,
        updates: dict[str, Any],
    ) -> Customer | None:
        allowed_fields = {
            "full_name",
            "company_name",
            "preferred_contact_method",
            "metadata_json",
        }

        invalid_fields = set(updates) - allowed_fields

        if invalid_fields:
            raise ValueError(f"Unsupported customer fields: {', '.join(sorted(invalid_fields))}")

        customer = await self.get_by_id(customer_id)

        if customer is None:
            return None

        for field, value in updates.items():
            setattr(customer, field, value)

        await self.session.flush()
        return customer
