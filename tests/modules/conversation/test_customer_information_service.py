
from uuid import uuid4

import pytest

from sales_assistant.infrastructure.database.models.conversation import Conversation
from sales_assistant.infrastructure.database.models.customer import (
    Customer,
    CustomerContact,
)
from sales_assistant.modules.conversation.customer_information_service import (
    CustomerInformationService,
)
from sales_assistant.modules.conversation.schemas import CustomerInformationData


async def create_conversation(session, customer_id=None):
    conversation = Conversation(
        channel="web",
        customer_id=customer_id,
        status="active",
        current_stage="initial",
        metadata_json={},
    )
    session.add(conversation)
    await session.flush()
    return conversation


@pytest.mark.asyncio
async def test_creates_customer_and_links_conversation(db_session):
    conversation = await create_conversation(db_session)
    service = CustomerInformationService(db_session)

    information = [
        CustomerInformationData(
            field_name="full_name",
            value="John Smith",
            confidence_score=0.95,
        ),
        CustomerInformationData(
            field_name="company_name",
            value="Smith Technologies",
            confidence_score=0.90,
        ),
        CustomerInformationData(
            field_name="email",
            value="john@example.com",
            confidence_score=0.95,
        ),
    ]

    customer = await service.process_information(
        conversation.id,
        information,
    )

    assert customer is not None
    assert customer.full_name == "John Smith"
    assert customer.company_name == "Smith Technologies"
    assert conversation.customer_id == customer.id

    contacts = await service.contact_repository.get_by_customer(customer.id)
    assert len(contacts) == 1
    assert contacts[0].normalized_value == "john@example.com"
    assert contacts[0].is_primary is True

    history = await service.history_repository.get_by_customer(customer.id)
    assert len(history) == 3


@pytest.mark.asyncio
async def test_reuses_customer_matching_existing_email(db_session):
    customer = Customer(
        full_name="Existing Customer",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    contact = CustomerContact(
        customer_id=customer.id,
        contact_type="email",
        contact_value="existing@example.com",
        normalized_value="existing@example.com",
        is_primary=True,
        is_verified=False,
    )
    db_session.add(contact)
    await db_session.flush()

    conversation = await create_conversation(db_session)
    service = CustomerInformationService(db_session)

    result = await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="email",
                value="EXISTING@example.com",
                confidence_score=0.95,
            ),
            CustomerInformationData(
                field_name="company_name",
                value="Existing Technologies",
                confidence_score=0.95,
            ),
        ],
    )

    assert result is not None
    assert result.id == customer.id
    assert conversation.customer_id == customer.id
    assert result.company_name == "Existing Technologies"

    contacts = await service.contact_repository.get_by_customer(customer.id)
    assert len(contacts) == 1


@pytest.mark.asyncio
async def test_rejects_ambiguous_customer_identity(db_session):
    customer_one = Customer(full_name="Customer One", metadata_json={})
    customer_two = Customer(full_name="Customer Two", metadata_json={})

    db_session.add_all([customer_one, customer_two])
    await db_session.flush()

    db_session.add_all(
        [
            CustomerContact(
                customer_id=customer_one.id,
                contact_type="email",
                contact_value="one@example.com",
                normalized_value="one@example.com",
                is_primary=True,
            ),
            CustomerContact(
                customer_id=customer_two.id,
                contact_type="phone",
                contact_value="+919876543210",
                normalized_value="+919876543210",
                is_primary=True,
            ),
        ]
    )
    await db_session.flush()

    conversation = await create_conversation(db_session)
    service = CustomerInformationService(db_session)

    with pytest.raises(ValueError, match="ambiguous"):
        await service.process_information(
            conversation.id,
            [
                CustomerInformationData(
                    field_name="email",
                    value="one@example.com",
                    confidence_score=0.95,
                ),
                CustomerInformationData(
                    field_name="phone",
                    value="+919876543210",
                    confidence_score=0.95,
                ),
            ],
        )


@pytest.mark.asyncio
async def test_ignores_information_below_confidence_threshold(db_session):
    conversation = await create_conversation(db_session)
    service = CustomerInformationService(db_session)

    result = await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="full_name",
                value="Uncertain Customer",
                confidence_score=0.60,
            ),
        ],
    )

    assert result is None
    assert conversation.customer_id is None


@pytest.mark.asyncio
async def test_does_not_overwrite_existing_information_without_correction(db_session):
    customer = Customer(
        full_name="Original Name",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    conversation = await create_conversation(db_session, customer.id)
    service = CustomerInformationService(db_session)

    result = await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="full_name",
                value="Different Name",
                confidence_score=0.95,
            ),
        ],
    )

    assert result is not None
    assert result.full_name == "Original Name"

    history = await service.history_repository.get_by_customer(customer.id)
    assert history == []


@pytest.mark.asyncio
async def test_explicit_correction_updates_customer_and_creates_history(db_session):
    customer = Customer(
        full_name="Original Name",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    conversation = await create_conversation(db_session, customer.id)
    service = CustomerInformationService(db_session)

    await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="full_name",
                value="Corrected Name",
                confidence_score=0.95,
                is_correction=True,
            ),
        ],
    )

    assert customer.full_name == "Corrected Name"

    history = await service.history_repository.get_by_customer(customer.id)
    assert len(history) == 1
    assert history[0].field_name == "full_name"
    assert history[0].previous_value == "Original Name"
    assert history[0].new_value == "Corrected Name"
    assert history[0].is_correction is True


@pytest.mark.asyncio
async def test_rejects_low_confidence_correction(db_session):
    customer = Customer(
        full_name="Original Name",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    conversation = await create_conversation(db_session, customer.id)
    service = CustomerInformationService(db_session)

    await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="full_name",
                value="Uncertain Correction",
                confidence_score=0.80,
                is_correction=True,
            ),
        ],
    )

    assert customer.full_name == "Original Name"

    history = await service.history_repository.get_by_customer(customer.id)
    assert history == []


@pytest.mark.asyncio
async def test_reuses_customer_linked_to_conversation(db_session):
    customer = Customer(
        full_name="Linked Customer",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    conversation = await create_conversation(db_session, customer.id)
    service = CustomerInformationService(db_session)

    result = await service.process_information(
        conversation.id,
        [
            CustomerInformationData(
                field_name="company_name",
                value="Linked Company",
                confidence_score=0.95,
            ),
        ],
    )

    assert result is not None
    assert result.id == customer.id
    assert result.company_name == "Linked Company"
    assert conversation.customer_id == customer.id


@pytest.mark.asyncio
async def test_raises_error_for_nonexistent_conversation(db_session):
    service = CustomerInformationService(db_session)

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.process_information(
            uuid4(),
            [
                CustomerInformationData(
                    field_name="full_name",
                    value="John Smith",
                    confidence_score=0.95,
                ),
            ],
        )
