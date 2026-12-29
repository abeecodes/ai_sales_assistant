import re
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.customer import (
    CustomerContact,
)

CONTACT_TYPES = ("email", "phone")


class CustomerContactRepository:
    """Repository for customer email and phone contacts."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @staticmethod
    def normalize_contact_value(
        contact_type: str,
        contact_value: str,
    ) -> str:
        if contact_type not in CONTACT_TYPES:
            raise ValueError(f"Unsupported contact type: {contact_type}")

        value = contact_value.strip()

        if not value:
            raise ValueError("contact_value cannot be empty")

        if contact_type == "email":
            return value.lower()

        # Remove common phone-number formatting characters.
        normalized = re.sub(r"[\s().-]", "", value)

        if not re.fullmatch(r"\+?\d+", normalized):
            raise ValueError("Invalid phone number format")

        return normalized

    async def create(
        self,
        *,
        customer_id: UUID,
        contact_type: str,
        contact_value: str,
        is_primary: bool = False,
        is_verified: bool = False,
    ) -> CustomerContact:
        normalized_value = self.normalize_contact_value(
            contact_type,
            contact_value,
        )

        existing = await self.get_by_customer_and_value(
            customer_id=customer_id,
            contact_type=contact_type,
            normalized_value=normalized_value,
        )

        if existing is not None:
            raise ValueError(f"This {contact_type} contact already exists for the customer.")

        if is_primary:
            await self._clear_primary_contacts(
                customer_id=customer_id,
                contact_type=contact_type,
            )

        contact = CustomerContact(
            customer_id=customer_id,
            contact_type=contact_type,
            contact_value=contact_value.strip(),
            normalized_value=normalized_value,
            is_primary=is_primary,
            is_verified=is_verified,
            verified_at=datetime.now(UTC) if is_verified else None,
        )

        self.session.add(contact)
        await self.session.flush()

        return contact

    async def get_by_id(
        self,
        contact_id: UUID,
    ) -> CustomerContact | None:
        result = await self.session.execute(
            select(CustomerContact).where(CustomerContact.id == contact_id)
        )
        return result.scalar_one_or_none()

    async def get_by_value(
        self,
        contact_type: str,
        contact_value: str,
    ) -> list[CustomerContact]:
        normalized_value = self.normalize_contact_value(
            contact_type,
            contact_value,
        )

        result = await self.session.execute(
            select(CustomerContact)
            .where(
                CustomerContact.contact_type == contact_type,
                CustomerContact.normalized_value == normalized_value,
            )
            .order_by(CustomerContact.created_at.desc())
        )

        return list(result.scalars().all())

    async def get_by_customer_and_value(
        self,
        *,
        customer_id: UUID,
        contact_type: str,
        normalized_value: str,
    ) -> CustomerContact | None:
        result = await self.session.execute(
            select(CustomerContact).where(
                CustomerContact.customer_id == customer_id,
                CustomerContact.contact_type == contact_type,
                CustomerContact.normalized_value == normalized_value,
            )
        )

        return result.scalar_one_or_none()

    async def get_by_customer(
        self,
        customer_id: UUID,
        contact_type: str | None = None,
    ) -> list[CustomerContact]:
        statement = select(CustomerContact).where(CustomerContact.customer_id == customer_id)

        if contact_type is not None:
            if contact_type not in CONTACT_TYPES:
                raise ValueError(f"Unsupported contact type: {contact_type}")

            statement = statement.where(CustomerContact.contact_type == contact_type)

        statement = statement.order_by(
            CustomerContact.contact_type.asc(),
            CustomerContact.is_primary.desc(),
            CustomerContact.created_at.asc(),
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_primary_contact(
        self,
        customer_id: UUID,
        contact_type: str,
    ) -> CustomerContact | None:
        if contact_type not in CONTACT_TYPES:
            raise ValueError(f"Unsupported contact type: {contact_type}")

        result = await self.session.execute(
            select(CustomerContact).where(
                CustomerContact.customer_id == customer_id,
                CustomerContact.contact_type == contact_type,
                CustomerContact.is_primary.is_(True),
            )
        )

        return result.scalar_one_or_none()

    async def set_primary(
        self,
        customer_id: UUID,
        contact_id: UUID,
    ) -> CustomerContact | None:
        contact = await self.get_by_id(contact_id)

        if contact is None:
            return None

        if contact.customer_id != customer_id:
            raise ValueError("Contact does not belong to the specified customer.")

        if contact.is_primary:
            return contact

        await self._clear_primary_contacts(
            customer_id=customer_id,
            contact_type=contact.contact_type,
        )

        # Flush the removal of the previous primary before setting
        # the new one because of the partial unique database index.
        await self.session.flush()

        contact.is_primary = True

        await self.session.flush()
        return contact

    async def mark_verified(
        self,
        contact_id: UUID,
    ) -> CustomerContact | None:
        contact = await self.get_by_id(contact_id)

        if contact is None:
            return None

        contact.is_verified = True
        contact.verified_at = datetime.now(UTC)

        await self.session.flush()
        return contact

    async def mark_unverified(
        self,
        contact_id: UUID,
    ) -> CustomerContact | None:
        contact = await self.get_by_id(contact_id)

        if contact is None:
            return None

        contact.is_verified = False
        contact.verified_at = None

        await self.session.flush()
        return contact

    async def _clear_primary_contacts(
        self,
        *,
        customer_id: UUID,
        contact_type: str,
    ) -> None:
        result = await self.session.execute(
            select(CustomerContact).where(
                CustomerContact.customer_id == customer_id,
                CustomerContact.contact_type == contact_type,
                CustomerContact.is_primary.is_(True),
            )
        )

        contacts = list(result.scalars().all())

        for contact in contacts:
            contact.is_primary = False

        await self.session.flush()
