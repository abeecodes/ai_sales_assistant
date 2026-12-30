from __future__ import annotations

import logging
import re
from decimal import Decimal, InvalidOperation
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    LeadQualificationHistoryRepository,
    LeadQualificationRepository,
    LeadRepository,
    QualificationRepository,
)
from sales_assistant.infrastructure.database.repositories.qualification_history_repository import (
    QualificationHistoryRepository,
)

logger = logging.getLogger(__name__)


CONVERSATION_TO_LEAD_TOPIC = {
    "budget": "budget",
    "business_activity": "business_activity",
    "license_requirement": "license_type",
    "jurisdiction": "jurisdiction",
    "incorporation_location": "incorporation_location",
    "expected_start_timeline": "start_timeline",
}

COMPLETED_STATUSES = {"provided", "confirmed"}


class LeadManagementService:
    """Manages lead creation and synchronisation with conversation qualifications."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

        self.conversation_repository = ConversationRepository(session)
        self.conversation_qualification_repository = QualificationRepository(session)

        self.lead_repository = LeadRepository(session)
        self.lead_qualification_repository = LeadQualificationRepository(session)
        self.lead_history_repository = LeadQualificationHistoryRepository(session)
        self.conversation_qualification_history_repository = QualificationHistoryRepository(session)

    async def ensure_lead(
        self,
        conversation_id: UUID,
    ) -> Lead | None:
        """Retrieve or create the lead associated with a conversation."""

        conversation = await self.conversation_repository.get_by_id(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        if conversation.lead_id is not None:
            lead = await self.lead_repository.get_by_id(conversation.lead_id)

            if lead is None:
                raise ValueError("Conversation references a lead that does not exist.")

            return lead

        if conversation.customer_id is None:
            logger.info(
                "Cannot create lead before customer identification. conversation_id=%s",
                conversation_id,
            )
            return None

        lead = await self.lead_repository.create(
            customer_id=conversation.customer_id,
            status="qualifying",
        )
        await self.lead_qualification_repository.initialize_defaults(lead.id)
        conversation.lead_id = lead.id

        await self.session.flush()

        return lead

    async def _is_approved_correction(
        self,
        conversation_qualification,
    ) -> bool:
        """Check whether the latest qualification change is an approved correction."""

        history_records = (
            await self.conversation_qualification_history_repository.get_by_qualification(
                conversation_qualification.id
            )
        )

        if history_records is None or len(history_records) == 0:
            return False

        latest_history = max(
            history_records,
            key=lambda item: (item.created_at, str(item.id)),
        )

        if not latest_history.is_correction:
            return False

        if latest_history.new_value != conversation_qualification.value:
            return False

        if latest_history.new_status != conversation_qualification.status:
            return False

        confidence = (
            float(latest_history.confidence_score)
            if latest_history.confidence_score is not None
            else 0.0
        )

        return confidence >= 0.85

    async def sync_conversation_qualifications(
        self,
        conversation_id: UUID,
    ) -> Lead | None:
        """
        Synchronise persisted conversation qualifications into lead
        qualifications and maintain audit history.

        The caller owns the transaction.
        """

        lead = await self.ensure_lead(conversation_id)

        if lead is None:
            return None

        conversation_qualifications = await self.conversation_qualification_repository.get_all(
            conversation_id
        )

        for conversation_qualification in conversation_qualifications:
            lead_topic = CONVERSATION_TO_LEAD_TOPIC.get(conversation_qualification.topic)

            if lead_topic is None:
                continue

            await self._sync_qualification(
                lead=lead,
                conversation_qualification=conversation_qualification,
                topic=lead_topic,
                value=conversation_qualification.value,
                status=conversation_qualification.status,
                confidence_score=(
                    float(conversation_qualification.confidence_score)
                    if conversation_qualification.confidence_score is not None
                    else None
                ),
                source="conversation",
            )

        await self._update_lead_fields(lead)

        await self.session.flush()

        return lead

    async def _sync_qualification(
        self,
        *,
        lead: Lead,
        conversation_qualification,
        topic: str,
        value,
        status: str,
        confidence_score: float | None,
        source: str,
    ) -> None:
        """Upsert a lead qualification and record actual changes."""

        existing = await self.lead_qualification_repository.get_by_topic(
            lead_id=lead.id,
            topic=topic,
        )

        previous_value = existing.value if existing is not None else None
        previous_status = existing.status if existing is not None else None

        changed = (
            existing is None
            or previous_value != value
            or previous_status != status
            or (existing.confidence_score is None and confidence_score is not None)
            or (
                existing.confidence_score is not None
                and confidence_score is not None
                and float(existing.confidence_score) != confidence_score
            )
        )

        if not changed:
            return

        # Verify whether the conversation history approves this correction.
        is_correction = await self._is_approved_correction(conversation_qualification)

        # Do not overwrite a confirmed lead qualification without approval.
        if (
            existing is not None
            and existing.status == "confirmed"
            and value != previous_value
            and not is_correction
        ):
            raise ValueError(
                f"Cannot overwrite confirmed lead qualification: {topic}. "
                "The correction must first be approved."
            )

        qualification = await self.lead_qualification_repository.upsert(
            lead_id=lead.id,
            topic=topic,
            value=value,
            status=status,
            confidence_score=confidence_score,
            source=source,
            is_correction=is_correction,
            allow_confirmed_correction=is_correction,
        )

        # Record the actual lead qualification change.
        await self.lead_history_repository.create(
            lead_id=lead.id,
            qualification_id=qualification.id,
            previous_value=previous_value,
            new_value=value,
            previous_status=previous_status,
            new_status=status,
            confidence_score=confidence_score,
            is_correction=is_correction,
            source=source,
        )

    async def _update_lead_fields(
        self,
        lead: Lead,
    ) -> None:
        """Synchronise supported qualification values into Lead columns."""

        qualifications = await self.lead_qualification_repository.get_all(lead.id)
        updates = {}

        for qualification in qualifications:
            if qualification.status not in COMPLETED_STATUSES:
                continue

            value = qualification.value

            if value is None:
                continue

            if qualification.topic == "business_activity":
                if isinstance(value, str):
                    updates["business_activity"] = value

            elif qualification.topic == "license_type":
                if isinstance(value, str):
                    updates["license_type"] = value

            elif qualification.topic == "jurisdiction":
                if isinstance(value, str):
                    normalized = value.strip().lower()

                    if normalized in {
                        "mainland",
                        "freezone",
                        "offshore",
                        "undecided",
                    }:
                        updates["jurisdiction"] = normalized

            elif qualification.topic == "start_timeline":
                if isinstance(value, str):
                    updates["expected_start_timeline"] = value

            elif qualification.topic == "budget":
                parsed_budget = self._parse_budget(value)

                if parsed_budget is not None:
                    amount, currency = parsed_budget
                    updates["budget_amount"] = amount

                    if currency is not None:
                        updates["budget_currency"] = currency

        if updates:
            await self.lead_repository.update(
                lead.id,
                updates,
            )

    @staticmethod
    def _parse_budget(
        value,
    ) -> tuple[Decimal, str | None] | None:
        """
        Parse a numeric budget and optional three-letter currency code.

        Examples:
            AED 50,000 -> (Decimal("50000"), "AED")
            50000 AED  -> (Decimal("50000"), "AED")
            50000      -> (Decimal("50000"), None)

        Ambiguous formats are retained in LeadQualification.value
        but are not copied into the numeric Lead budget column.
        """

        if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
            try:
                amount = Decimal(str(value))
            except InvalidOperation:
                return None

            return (amount, None) if amount >= 0 else None

        if not isinstance(value, str):
            return None

        cleaned = value.strip().upper().replace(",", "")

        pattern = (
            r"^(?:(AED|USD|EUR|GBP|INR)\s*)?"
            r"(\d+(?:\.\d{1,2})?)"
            r"(?:\s*(AED|USD|EUR|GBP|INR))?$"
        )

        match = re.fullmatch(pattern, cleaned)

        if match is None:
            return None

        prefix_currency, amount_text, suffix_currency = match.groups()

        if prefix_currency and suffix_currency:
            if prefix_currency != suffix_currency:
                return None

        currency = prefix_currency or suffix_currency

        try:
            amount = Decimal(amount_text)
        except InvalidOperation:
            return None

        return amount, currency
