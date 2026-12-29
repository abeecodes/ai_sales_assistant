
from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.customer import (
    Customer,
    CustomerContact,
)
from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    CustomerContactRepository,
    CustomerInformationHistoryRepository,
    CustomerRepository,
)
from sales_assistant.modules.conversation.schemas import (
    CustomerInformationData,
)

logger = logging.getLogger(__name__)


class CustomerInformationService:
    """Persists extracted customer information and maintains its audit trail."""

    MIN_CONFIDENCE = 0.70
    MIN_CORRECTION_CONFIDENCE = 0.85

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

        self.customer_repository = CustomerRepository(session)
        self.contact_repository = CustomerContactRepository(session)
        self.history_repository = CustomerInformationHistoryRepository(session)
        self.conversation_repository = ConversationRepository(session)


    async def process_information(
        self,
        conversation_id: UUID,
        information: list[CustomerInformationData],
        source: str = "conversation_extraction",
    ) -> Customer | None:
        conversation = await self.conversation_repository.get_by_id(
            conversation_id
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        eligible_information = [
            item
            for item in information
            if item.confidence_score >= (
                self.MIN_CORRECTION_CONFIDENCE
                if item.is_correction
                else self.MIN_CONFIDENCE
            )
        ]

        if not eligible_information:
            return None

        customer = await self._resolve_customer(
            conversation=conversation,
            information=eligible_information,
        )

        if customer is None:
            raise ValueError("Could not resolve customer.")

        # Persist the customer-to-conversation relationship immediately.
        # This prevents a new customer being created on the next message.
        if conversation.customer_id is None:
            conversation.customer_id = customer.id
            await self.session.flush()

        for item in eligible_information:
            if item.field_name in {"email", "phone"}:
                await self._process_contact(
                    customer=customer,
                    field_name=item.field_name,
                    new_value=item.value,
                    confidence_score=item.confidence_score,
                    is_correction=item.is_correction,
                    source=source,
                )
            else:
                await self._process_customer_field(
                    customer=customer,
                    field_name=item.field_name,
                    new_value=item.value,
                    confidence_score=item.confidence_score,
                    is_correction=item.is_correction,
                    source=source,
                )

        return customer

    async def _resolve_customer(
        self,
        *,
        conversation,
        information: list[CustomerInformationData],
    ) -> Customer | None:
        """
        Resolve an existing customer using the conversation link or
        uniquely matching email/phone contacts.
        """

        if conversation.customer_id is not None:
            customer = await self.customer_repository.get_by_id(
                conversation.customer_id
            )

            if customer is None:
                raise ValueError(
                    "Conversation references a customer that does not exist."
                )

            return customer

        candidate_customer_ids: set[UUID] = set()

        for item in information:
            if item.field_name not in {"email", "phone"}:
                continue

            matches = await self.contact_repository.get_by_value(
                contact_type=item.field_name,
                contact_value=item.value,
            )

            candidate_customer_ids.update(
                contact.customer_id for contact in matches
            )

        if len(candidate_customer_ids) > 1:
            raise ValueError(
                "Customer identity is ambiguous: the supplied email and "
                "phone match different existing customers."
            )

        if len(candidate_customer_ids) == 1:
            customer_id = next(iter(candidate_customer_ids))

            return await self.customer_repository.get_by_id(customer_id)

        # No existing customer match. Create a new customer.
        return await self.customer_repository.create()

    async def _process_customer_field(
        self,
        *,
        customer: Customer,
        field_name: str,
        new_value: str,
        confidence_score: float,
        is_correction: bool,
        source: str,
    ) -> None:
        """Update a customer profile field and record its history."""

        allowed_fields = {
            "full_name",
            "company_name",
            "preferred_contact_method",
        }

        if field_name not in allowed_fields:
            raise ValueError(
                f"Unsupported customer profile field: {field_name}"
            )

        previous_value = getattr(customer, field_name)

        if previous_value == new_value:
            return

        # Never overwrite existing information without an explicit correction.
        if previous_value is not None and not is_correction:
            logger.info(
                "Preserving existing customer information. "
                "customer_id=%s field=%s",
                customer.id,
                field_name,
            )
            return

        await self.customer_repository.update(
            customer.id,
            {field_name: new_value},
        )

        await self.history_repository.create(
            customer_id=customer.id,
            field_name=field_name,
            previous_value=previous_value,
            new_value=new_value,
            source=source,
            confidence_score=confidence_score,
            is_correction=is_correction,
        )

    async def _process_contact(
        self,
        *,
        customer: Customer,
        field_name: str,
        new_value: str,
        confidence_score: float,
        is_correction: bool,
        source: str,
    ) -> CustomerContact:
        """Create or correct a customer email/phone contact."""

        contact_type = field_name

        normalized_value = (
            self.contact_repository.normalize_contact_value(
                contact_type,
                new_value,
            )
        )

        contacts = await self.contact_repository.get_by_customer(
            customer.id,
            contact_type=contact_type,
        )

        existing_contact = next(
            (
                contact
                for contact in contacts
                if contact.normalized_value == normalized_value
            ),
            None,
        )

        previous_primary = await self.contact_repository.get_primary_contact(
            customer.id,
            contact_type,
        )

        if existing_contact is not None:
            if not is_correction:
                return existing_contact

            if existing_contact.is_primary:
                return existing_contact

            # The same contact already exists, but the customer explicitly
            # selected it as the corrected primary contact.
            await self.contact_repository.set_primary(
                customer.id,
                existing_contact.id,
            )

            await self.history_repository.create(
                customer_id=customer.id,
                contact_id=existing_contact.id,
                field_name=field_name,
                previous_value=(
                    previous_primary.contact_value
                    if previous_primary is not None
                    else None
                ),
                new_value=existing_contact.contact_value,
                source=source,
                confidence_score=confidence_score,
                is_correction=True,
            )

            return existing_contact

        # A new contact is created as primary if there is no previous
        # primary contact or if the customer explicitly corrected it.
        make_primary = previous_primary is None or is_correction

        contact = await self.contact_repository.create(
            customer_id=customer.id,
            contact_type=contact_type,
            contact_value=new_value,
            is_primary=make_primary,
            is_verified=False,
        )

        await self.history_repository.create(
            customer_id=customer.id,
            contact_id=contact.id,
            field_name=field_name,
            previous_value=(
                previous_primary.contact_value
                if previous_primary is not None
                else None
            ),
            new_value=contact.contact_value,
            source=source,
            confidence_score=confidence_score,
            is_correction=is_correction,
        )

        return contact
