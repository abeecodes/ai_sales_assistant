from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.conversation import (
    QualificationHistory,
)


class QualificationHistoryRepository:
    """Repository for qualification audit history."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        qualification_id: UUID | None,
        conversation_id: UUID,
        source_message_id: UUID | None,
        previous_value: Any | None,
        new_value: Any | None,
        previous_status: str | None,
        new_status: str,
        confidence_score: float,
        is_correction: bool,
    ) -> QualificationHistory:
        """Create an immutable qualification history record."""

        history = QualificationHistory(
            qualification_id=qualification_id,
            conversation_id=conversation_id,
            source_message_id=source_message_id,
            previous_value=previous_value,
            new_value=new_value,
            previous_status=previous_status,
            new_status=new_status,
            confidence_score=confidence_score,
            is_correction=is_correction,
        )

        self.session.add(history)

        # Flush to obtain the generated ID without committing
        # the surrounding transaction.
        await self.session.flush()

        return history

    async def get_by_conversation(
        self,
        conversation_id: UUID,
    ) -> list[QualificationHistory]:
        """Retrieve qualification history for a conversation."""

        statement = (
            select(QualificationHistory)
            .where(QualificationHistory.conversation_id == conversation_id)
            .order_by(QualificationHistory.created_at.asc())
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())

    async def get_by_qualification(
        self,
        qualification_id: UUID,
    ) -> list[QualificationHistory]:
        """Retrieve history for a specific qualification."""

        statement = (
            select(QualificationHistory)
            .where(QualificationHistory.qualification_id == qualification_id)
            .order_by(
                QualificationHistory.created_at.asc(),
                QualificationHistory.id.asc(),
            )
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())
