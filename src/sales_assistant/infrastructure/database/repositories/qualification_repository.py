from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.conversation import (
    ConversationQualification,
)

QUALIFICATION_TOPICS = (
    "budget",
    "business_activity",
    "license_requirement",
    "jurisdiction",
    "incorporation_location",
    "expected_start_timeline",
)

QUALIFICATION_STATUSES = (
    "missing",
    "provided",
    "unclear",
    "confirmed",
)


class QualificationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_topic(
        self,
        conversation_id: UUID,
        topic: str,
    ) -> ConversationQualification | None:
        result = await self.session.execute(
            select(ConversationQualification).where(
                ConversationQualification.conversation_id == conversation_id,
                ConversationQualification.topic == topic,
            )
        )
        return result.scalar_one_or_none()

    async def get_all(
        self,
        conversation_id: UUID,
    ) -> list[ConversationQualification]:
        result = await self.session.execute(
            select(ConversationQualification)
            .where(ConversationQualification.conversation_id == conversation_id)
            .order_by(ConversationQualification.topic.asc())
        )
        return list(result.scalars().all())

    async def upsert(
        self,
        conversation_id: UUID,
        topic: str,
        value: Any = None,
        status: str = "provided",
        confidence_score: float | None = None,
        source_message_id: UUID | None = None,
        allow_confirmed_correction: bool = False,
    ) -> ConversationQualification:
        if topic not in QUALIFICATION_TOPICS:
            raise ValueError(f"Unsupported qualification topic: {topic}")

        if status not in QUALIFICATION_STATUSES:
            raise ValueError(f"Unsupported qualification status: {status}")

        if confidence_score is not None and not 0 <= confidence_score <= 1:
            raise ValueError("confidence_score must be between 0 and 1")

        qualification = await self.get_by_topic(
            conversation_id=conversation_id,
            topic=topic,
        )
        if (
            qualification is not None
            and qualification.status == "confirmed"
            and not allow_confirmed_correction
        ):
            if value != qualification.value or status != "confirmed":
                raise ValueError(
                    f"Cannot overwrite confirmed qualification: {topic}. "
                    "An explicit correction must be approved first."
                )

        if qualification is None:
            qualification = ConversationQualification(
                conversation_id=conversation_id,
                topic=topic,
                value=value,
                status=status,
                confidence_score=confidence_score,
                source_message_id=source_message_id,
            )
            self.session.add(qualification)
        else:
            qualification.value = value
            qualification.status = status
            qualification.confidence_score = confidence_score
            qualification.source_message_id = source_message_id

        await self.session.flush()
        return qualification

    async def get_missing(
        self,
        conversation_id: UUID,
    ) -> list[str]:
        qualifications = await self.get_all(conversation_id)

        existing_topics = {
            item.topic for item in qualifications if item.status in {"provided", "confirmed"}
        }

        return [topic for topic in QUALIFICATION_TOPICS if topic not in existing_topics]

    async def get_by_status(
        self,
        conversation_id: UUID,
        status: str,
    ) -> list[ConversationQualification]:
        if status not in QUALIFICATION_STATUSES:
            raise ValueError(f"Unsupported qualification status: {status}")

        result = await self.session.execute(
            select(ConversationQualification)
            .where(
                ConversationQualification.conversation_id == conversation_id,
                ConversationQualification.status == status,
            )
            .order_by(ConversationQualification.topic.asc())
        )
        return list(result.scalars().all())

    async def initialize_defaults(
        self,
        conversation_id: UUID,
    ) -> list[ConversationQualification]:
        qualifications = []

        for topic in QUALIFICATION_TOPICS:
            qualification = await self.get_by_topic(
                conversation_id=conversation_id,
                topic=topic,
            )

            if qualification is None:
                qualification = ConversationQualification(
                    conversation_id=conversation_id,
                    topic=topic,
                    value=None,
                    status="missing",
                )
                self.session.add(qualification)

            qualifications.append(qualification)

        await self.session.flush()
        return qualifications
