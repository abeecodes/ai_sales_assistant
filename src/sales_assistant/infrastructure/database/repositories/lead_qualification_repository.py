
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.lead_qualification import (
    LeadQualification,
)

LEAD_QUALIFICATION_TOPICS = (
    "budget",
    "business_activity",
    "license_type",
    "jurisdiction",
    "incorporation_location",
    "start_timeline",
)

LEAD_QUALIFICATION_STATUSES = (
    "missing",
    "provided",
    "unclear",
    "confirmed",
)


class LeadQualificationRepository:
    """Repository for lead qualification records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(
        self,
        qualification_id: UUID,
    ) -> LeadQualification | None:
        result = await self.session.execute(
            select(LeadQualification).where(
                LeadQualification.id == qualification_id
            )
        )
        return result.scalar_one_or_none()

    async def get_by_topic(
        self,
        lead_id: UUID,
        topic: str,
    ) -> LeadQualification | None:
        self._validate_topic(topic)

        result = await self.session.execute(
            select(LeadQualification).where(
                LeadQualification.lead_id == lead_id,
                LeadQualification.topic == topic,
            )
        )
        return result.scalar_one_or_none()

    async def get_all(
        self,
        lead_id: UUID,
    ) -> list[LeadQualification]:
        result = await self.session.execute(
            select(LeadQualification)
            .where(LeadQualification.lead_id == lead_id)
            .order_by(LeadQualification.topic.asc())
        )

        return list(result.scalars().all())

    async def get_by_status(
        self,
        lead_id: UUID,
        status: str,
    ) -> list[LeadQualification]:
        self._validate_status(status)

        result = await self.session.execute(
            select(LeadQualification)
            .where(
                LeadQualification.lead_id == lead_id,
                LeadQualification.status == status,
            )
            .order_by(LeadQualification.topic.asc())
        )

        return list(result.scalars().all())

    async def upsert(
        self,
        *,
        lead_id: UUID,
        topic: str,
        value: Any = None,
        status: str = "provided",
        confidence_score: float | None = None,
        source: str | None = None,
        is_correction: bool = False,
        allow_confirmed_correction: bool = False,
    ) -> LeadQualification:
        self._validate_topic(topic)
        self._validate_status(status)

        if confidence_score is not None and not 0 <= confidence_score <= 1:
            raise ValueError("confidence_score must be between 0 and 1")

        qualification = await self.get_by_topic(
            lead_id=lead_id,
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
            qualification = LeadQualification(
                lead_id=lead_id,
                topic=topic,
                value=value,
                status=status,
                confidence_score=confidence_score,
                source=source,
                is_correction=is_correction,
            )
            self.session.add(qualification)
        else:
            qualification.value = value
            qualification.status = status
            qualification.confidence_score = confidence_score
            qualification.source = source
            qualification.is_correction = is_correction

        await self.session.flush()

        return qualification

    async def get_missing(
        self,
        lead_id: UUID,
    ) -> list[str]:
        qualifications = await self.get_all(lead_id)

        existing_topics = {
            qualification.topic
            for qualification in qualifications
            if qualification.status in {"provided", "confirmed"}
        }

        return [
            topic
            for topic in LEAD_QUALIFICATION_TOPICS
            if topic not in existing_topics
        ]

    async def initialize_defaults(
        self,
        lead_id: UUID,
    ) -> list[LeadQualification]:
        qualifications = []

        for topic in LEAD_QUALIFICATION_TOPICS:
            qualification = await self.get_by_topic(
                lead_id=lead_id,
                topic=topic,
            )

            if qualification is None:
                qualification = LeadQualification(
                    lead_id=lead_id,
                    topic=topic,
                    value=None,
                    status="missing",
                    confidence_score=None,
                    source=None,
                    is_correction=False,
                )

                self.session.add(qualification)

            qualifications.append(qualification)

        await self.session.flush()

        return qualifications

    @staticmethod
    def _validate_topic(topic: str) -> None:
        if topic not in LEAD_QUALIFICATION_TOPICS:
            raise ValueError(
                f"Unsupported lead qualification topic: {topic}"
            )

    @staticmethod
    def _validate_status(status: str) -> None:
        if status not in LEAD_QUALIFICATION_STATUSES:
            raise ValueError(
                f"Unsupported lead qualification status: {status}"
            )
