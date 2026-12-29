
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.lead_qualification import (
    LeadQualificationHistory,
)


class LeadQualificationHistoryRepository:
    """Repository for lead qualification audit history."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        lead_id: UUID,
        qualification_id: UUID | None = None,
        previous_value: Any = None,
        new_value: Any = None,
        previous_status: str | None = None,
        new_status: str | None = None,
        confidence_score: float | None = None,
        is_correction: bool = False,
        source: str | None = None,
    ) -> LeadQualificationHistory:
        """Create an immutable lead qualification history record."""

        if confidence_score is not None and not 0 <= confidence_score <= 1:
            raise ValueError("confidence_score must be between 0 and 1")

        history = LeadQualificationHistory(
            lead_id=lead_id,
            qualification_id=qualification_id,
            previous_value=previous_value,
            new_value=new_value,
            previous_status=previous_status,
            new_status=new_status,
            confidence_score=confidence_score,
            is_correction=is_correction,
            source=source,
        )

        self.session.add(history)
        await self.session.flush()

        return history

    async def get_by_id(
        self,
        history_id: UUID,
    ) -> LeadQualificationHistory | None:
        result = await self.session.execute(
            select(LeadQualificationHistory).where(
                LeadQualificationHistory.id == history_id
            )
        )

        return result.scalar_one_or_none()

    async def get_by_lead(
        self,
        lead_id: UUID,
        limit: int | None = None,
    ) -> list[LeadQualificationHistory]:
        statement = (
            select(LeadQualificationHistory)
            .where(LeadQualificationHistory.lead_id == lead_id)
            .order_by(
                LeadQualificationHistory.created_at.asc(),
                LeadQualificationHistory.id.asc(),
            )
        )

        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be greater than zero")

            statement = (
                select(LeadQualificationHistory)
                .where(LeadQualificationHistory.lead_id == lead_id)
                .order_by(
                    LeadQualificationHistory.created_at.desc(),
                    LeadQualificationHistory.id.desc(),
                )
                .limit(limit)
            )

            result = await self.session.execute(statement)
            history = list(result.scalars().all())

            return list(reversed(history))

        result = await self.session.execute(statement)

        return list(result.scalars().all())

    async def get_by_qualification(
        self,
        qualification_id: UUID,
    ) -> list[LeadQualificationHistory]:
        statement = (
            select(LeadQualificationHistory)
            .where(
                LeadQualificationHistory.qualification_id == qualification_id
            )
            .order_by(
                LeadQualificationHistory.created_at.asc(),
                LeadQualificationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())

    async def get_corrections(
        self,
        lead_id: UUID,
    ) -> list[LeadQualificationHistory]:
        statement = (
            select(LeadQualificationHistory)
            .where(
                LeadQualificationHistory.lead_id == lead_id,
                LeadQualificationHistory.is_correction.is_(True),
            )
            .order_by(
                LeadQualificationHistory.created_at.asc(),
                LeadQualificationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())
