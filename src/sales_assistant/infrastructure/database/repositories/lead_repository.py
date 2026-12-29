
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.lead import Lead

LEAD_STATUSES = (
    "new",
    "qualifying",
    "qualified",
    "meeting_scheduled",
    "converted",
    "lost",
    "on_hold",
)

LEAD_JURISDICTIONS = (
    "mainland",
    "freezone",
    "offshore",
    "undecided",
)


class LeadRepository:
    """Repository for lead and business opportunity records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        customer_id: UUID,
        opportunity_name: str | None = None,
        business_activity: str | None = None,
        license_type: str | None = None,
        jurisdiction: str | None = None,
        budget_amount: Decimal | None = None,
        budget_currency: str = "AED",
        expected_start_date: date | None = None,
        expected_start_timeline: str | None = None,
        status: str = "new",
        metadata_json: dict[str, Any] | None = None,
    ) -> Lead:
        self._validate_status(status)
        self._validate_jurisdiction(jurisdiction)

        if budget_amount is not None and budget_amount < 0:
            raise ValueError("budget_amount cannot be negative")

        if len(budget_currency) != 3:
            raise ValueError("budget_currency must be a 3-character currency code")

        lead = Lead(
            customer_id=customer_id,
            opportunity_name=opportunity_name,
            business_activity=business_activity,
            license_type=license_type,
            jurisdiction=jurisdiction,
            budget_amount=budget_amount,
            budget_currency=budget_currency.upper(),
            expected_start_date=expected_start_date,
            expected_start_timeline=expected_start_timeline,
            status=status,
            metadata_json=metadata_json or {},
        )

        self.session.add(lead)
        await self.session.flush()

        return lead

    async def get_by_id(
        self,
        lead_id: UUID,
    ) -> Lead | None:
        result = await self.session.execute(
            select(Lead).where(Lead.id == lead_id)
        )
        return result.scalar_one_or_none()

    async def get_by_customer(
        self,
        customer_id: UUID,
    ) -> list[Lead]:
        result = await self.session.execute(
            select(Lead)
            .where(Lead.customer_id == customer_id)
            .order_by(Lead.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_by_status(
        self,
        status: str,
        limit: int = 50,
    ) -> list[Lead]:
        self._validate_status(status)

        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        result = await self.session.execute(
            select(Lead)
            .where(Lead.status == status)
            .order_by(Lead.updated_at.desc())
            .limit(limit)
        )

        return list(result.scalars().all())

    async def list_recent(
        self,
        limit: int = 50,
    ) -> list[Lead]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        result = await self.session.execute(
            select(Lead)
            .order_by(Lead.created_at.desc())
            .limit(limit)
        )

        return list(result.scalars().all())

    async def update(
        self,
        lead_id: UUID,
        updates: dict[str, Any],
    ) -> Lead | None:
        allowed_fields = {
            "opportunity_name",
            "business_activity",
            "license_type",
            "jurisdiction",
            "budget_amount",
            "budget_currency",
            "expected_start_date",
            "expected_start_timeline",
            "status",
            "metadata_json",
        }

        invalid_fields = set(updates) - allowed_fields

        if invalid_fields:
            raise ValueError(
                f"Unsupported lead fields: {', '.join(sorted(invalid_fields))}"
            )

        if "status" in updates:
            self._validate_status(updates["status"])

        if "jurisdiction" in updates:
            self._validate_jurisdiction(updates["jurisdiction"])

        if updates.get("budget_amount") is not None:
            if updates["budget_amount"] < 0:
                raise ValueError("budget_amount cannot be negative")

        if "budget_currency" in updates:
            currency = updates["budget_currency"]

            if not isinstance(currency, str) or len(currency) != 3:
                raise ValueError(
                    "budget_currency must be a 3-character currency code"
                )

            updates["budget_currency"] = currency.upper()

        lead = await self.get_by_id(lead_id)

        if lead is None:
            return None

        for field, value in updates.items():
            setattr(lead, field, value)

        await self.session.flush()
        return lead

    async def update_status(
        self,
        lead_id: UUID,
        status: str,
    ) -> Lead | None:
        self._validate_status(status)

        return await self.update(
            lead_id,
            {"status": status},
        )

    async def delete(
        self,
        lead_id: UUID,
    ) -> bool:
        lead = await self.get_by_id(lead_id)

        if lead is None:
            return False

        await self.session.delete(lead)
        await self.session.flush()

        return True

    @staticmethod
    def _validate_status(status: str) -> None:
        if status not in LEAD_STATUSES:
            raise ValueError(f"Unsupported lead status: {status}")

    @staticmethod
    def _validate_jurisdiction(jurisdiction: str | None) -> None:
        if (
            jurisdiction is not None
            and jurisdiction not in LEAD_JURISDICTIONS
        ):
            raise ValueError(
                f"Unsupported jurisdiction: {jurisdiction}"
            )
