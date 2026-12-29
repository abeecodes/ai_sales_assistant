
from decimal import Decimal

import pytest
from sqlalchemy import func, select

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
    ConversationQualification,
)
from sales_assistant.infrastructure.database.models.customer import (
    Customer,
    CustomerContact,
)
from sales_assistant.infrastructure.database.models.customer_information_history import (
    CustomerInformationHistory,
)
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.infrastructure.database.models.lead_qualification import (
    LeadQualification,
    LeadQualificationHistory,
)
from sales_assistant.modules.conversation.customer_information_service import (
    CustomerInformationService,
)
from sales_assistant.modules.conversation.lead_management_service import (
    LeadManagementService,
)
from sales_assistant.modules.conversation.schemas import (
    CustomerInformationData,
)


@pytest.fixture
async def customer_conversation(db_session):
    """Create a customer and an active conversation."""

    customer = Customer(
        full_name="Integration Test Customer",
        company_name="Integration Test LLC",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    conversation = Conversation(
        customer_id=customer.id,
        channel="web",
        status="active",
        current_stage="discovery",
        metadata_json={},
    )
    db_session.add(conversation)
    await db_session.commit()

    return customer, conversation


@pytest.fixture
def lead_service(db_session):
    """Create the real lead management service."""

    return LeadManagementService(db_session)

@pytest.fixture
def customer_information_service(db_session):
    return CustomerInformationService(db_session)


@pytest.fixture
async def unidentified_conversation(db_session):
    """Create a conversation without an associated customer."""

    conversation = Conversation(
        customer_id=None,
        lead_id=None,
        channel="web",
        status="active",
        current_stage="discovery",
        metadata_json={},
    )

    db_session.add(conversation)
    await db_session.commit()

    return conversation


async def add_conversation_qualification(
    db_session,
    conversation_id,
    topic,
    value,
    status="provided",
    confidence_score=0.95,
):
    qualification = ConversationQualification(
        conversation_id=conversation_id,
        topic=topic,
        value=value,
        status=status,
        confidence_score=confidence_score,
    )

    db_session.add(qualification)
    await db_session.flush()

    return qualification


# ---------------------------------------------------------
# Customer -> Lead creation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_customer_conversation_creates_and_links_lead(
    db_session,
    customer_conversation,
    lead_service,
):
    customer, conversation = customer_conversation

    lead = await lead_service.ensure_lead(conversation.id)

    assert lead is not None
    assert lead.customer_id == customer.id
    assert lead.status == "qualifying"

    await db_session.commit()

    refreshed_conversation = await db_session.get(
        Conversation,
        conversation.id,
    )
    persisted_lead = await db_session.get(Lead, lead.id)

    assert refreshed_conversation.lead_id == lead.id
    assert persisted_lead is not None
    assert persisted_lead.customer_id == customer.id


@pytest.mark.asyncio
async def test_existing_lead_is_reused(
    db_session,
    customer_conversation,
    lead_service,
):
    customer, conversation = customer_conversation

    existing_lead = Lead(
        customer_id=customer.id,
        status="qualifying",
    )
    db_session.add(existing_lead)
    await db_session.flush()

    conversation.lead_id = existing_lead.id
    await db_session.commit()

    lead = await lead_service.ensure_lead(conversation.id)

    assert lead.id == existing_lead.id

    result = await db_session.execute(
        select(func.count())
        .select_from(Lead)
        .where(Lead.customer_id == customer.id)
    )

    assert result.scalar_one() == 1


# ---------------------------------------------------------
# Qualification synchronisation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_conversation_qualification_creates_lead_qualification_and_history(
    db_session,
    customer_conversation,
    lead_service,
):
    customer, conversation = customer_conversation

    await add_conversation_qualification(
        db_session,
        conversation.id,
        topic="business_activity",
        value="Management Consultancy",
    )
    await db_session.commit()

    lead = await lead_service.sync_conversation_qualifications(
        conversation.id
    )

    await db_session.commit()

    assert lead is not None
    assert lead.customer_id == customer.id

    qualification_result = await db_session.execute(
        select(LeadQualification).where(
            LeadQualification.lead_id == lead.id,
            LeadQualification.topic == "business_activity",
        )
    )
    qualification = qualification_result.scalar_one()

    assert qualification.value == "Management Consultancy"
    assert qualification.status == "provided"
    assert qualification.source == "conversation"

    history_result = await db_session.execute(
        select(LeadQualificationHistory).where(
            LeadQualificationHistory.lead_id == lead.id
        )
    )
    history = history_result.scalars().all()

    assert len(history) == 1
    assert history[0].qualification_id == qualification.id
    assert history[0].previous_value is None
    assert history[0].new_value == "Management Consultancy"
    assert history[0].is_correction is False


@pytest.mark.asyncio
async def test_all_supported_qualifications_sync_to_lead(
    db_session,
    customer_conversation,
    lead_service,
):
    _, conversation = customer_conversation

    qualifications = [
        ("business_activity", "Consulting", "confirmed"),
        ("license_requirement", "Professional", "provided"),
        ("jurisdiction", "Mainland", "confirmed"),
        ("expected_start_timeline", "Within 30 days", "provided"),
        ("budget", "AED 50000", "confirmed"),
        ("incorporation_location", "Dubai", "provided"),
    ]

    for topic, value, status in qualifications:
        await add_conversation_qualification(
            db_session,
            conversation.id,
            topic,
            value,
            status,
        )

    await db_session.commit()

    lead = await lead_service.sync_conversation_qualifications(
        conversation.id
    )

    await db_session.commit()
    await db_session.refresh(lead)

    assert lead.business_activity == "Consulting"
    assert lead.license_type == "Professional"
    assert lead.jurisdiction == "mainland"
    assert lead.expected_start_timeline == "Within 30 days"
    assert lead.budget_amount == Decimal("50000")
    assert lead.budget_currency == "AED"

    result = await db_session.execute(
        select(LeadQualification).where(
            LeadQualification.lead_id == lead.id
        )
    )

    persisted_qualifications = result.scalars().all()

    assert len(persisted_qualifications) == 6


# ---------------------------------------------------------
# Qualification history and duplicate prevention
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_unchanged_qualification_does_not_create_duplicate_history(
    db_session,
    customer_conversation,
    lead_service,
):
    _, conversation = customer_conversation

    await add_conversation_qualification(
        db_session,
        conversation.id,
        "business_activity",
        "Consulting",
    )
    await db_session.commit()

    lead = await lead_service.sync_conversation_qualifications(
        conversation.id
    )
    await db_session.commit()

    first_count = await db_session.scalar(
        select(func.count())
        .select_from(LeadQualificationHistory)
        .where(LeadQualificationHistory.lead_id == lead.id)
    )

    await lead_service.sync_conversation_qualifications(
        conversation.id
    )
    await db_session.commit()

    second_count = await db_session.scalar(
        select(func.count())
        .select_from(LeadQualificationHistory)
        .where(LeadQualificationHistory.lead_id == lead.id)
    )

    assert first_count == 1
    assert second_count == 1


# ---------------------------------------------------------
# Confirmed qualification protection
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_unapproved_change_cannot_overwrite_confirmed_qualification(
    db_session,
    customer_conversation,
    lead_service,
):
    customer, conversation = customer_conversation

    lead = Lead(
        customer_id=customer.id,
        status="qualifying",
    )
    db_session.add(lead)
    await db_session.flush()

    conversation.lead_id = lead.id

    existing = LeadQualification(
        lead_id=lead.id,
        topic="business_activity",
        value="Consulting",
        status="confirmed",
        confidence_score=0.95,
        source="conversation",
        is_correction=False,
    )
    db_session.add(existing)
    await db_session.flush()

    existing_id = existing.id

    await add_conversation_qualification(
        db_session,
        conversation.id,
        "business_activity",
        "Restaurant",
        status="provided",
    )

    await db_session.commit()

    with pytest.raises(
        ValueError,
        match="Cannot overwrite confirmed lead qualification",
    ):
        await lead_service.sync_conversation_qualifications(
            conversation.id
        )

    await db_session.rollback()

    persisted = await db_session.get(
        LeadQualification,
        existing_id,
    )

    assert persisted is not None
    assert persisted.value == "Consulting"
    assert persisted.status == "confirmed"


# ---------------------------------------------------------
# Customer information -> PostgreSQL persistence
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_customer_is_created_from_unidentified_conversation(
    db_session,
    unidentified_conversation,
    customer_information_service,
):
    information = [
        CustomerInformationData(
            field_name="full_name",
            value="John Smith",
            confidence_score=0.95,
            is_correction=False,
        ),
        CustomerInformationData(
            field_name="company_name",
            value="Smith Consulting LLC",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    await db_session.commit()

    assert customer is not None
    assert customer.full_name == "John Smith"
    assert customer.company_name == "Smith Consulting LLC"

    await db_session.refresh(unidentified_conversation)

    assert unidentified_conversation.customer_id == customer.id

    persisted_customer = await db_session.get(Customer, customer.id)

    assert persisted_customer is not None
    assert persisted_customer.full_name == "John Smith"


@pytest.mark.asyncio
async def test_customer_contacts_are_persisted(
    db_session,
    unidentified_conversation,
    customer_information_service,
):
    information = [
        CustomerInformationData(
            field_name="email",
            value="John.Smith@example.com",
            confidence_score=0.95,
            is_correction=False,
        ),
        CustomerInformationData(
            field_name="phone",
            value="+971501234567",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    await db_session.commit()

    result = await db_session.execute(
        select(CustomerContact).where(
            CustomerContact.customer_id == customer.id
        )
    )

    contacts = result.scalars().all()

    assert len(contacts) == 2

    email = next(contact for contact in contacts if contact.contact_type == "email")
    phone = next(contact for contact in contacts if contact.contact_type == "phone")

    assert email.contact_value == "John.Smith@example.com"
    assert email.is_primary is True
    assert email.is_verified is False

    assert phone.contact_value == "+971501234567"
    assert phone.is_primary is True
    assert phone.is_verified is False


@pytest.mark.asyncio
async def test_repeated_information_does_not_create_duplicate_contacts(
    db_session,
    unidentified_conversation,
    customer_information_service,
):
    information = [
        CustomerInformationData(
            field_name="email",
            value="john@example.com",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    first_customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    await db_session.commit()

    second_customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    await db_session.commit()

    assert first_customer.id == second_customer.id

    result = await db_session.execute(
        select(CustomerContact).where(
            CustomerContact.customer_id == first_customer.id,
            CustomerContact.contact_type == "email",
        )
    )

    contacts = result.scalars().all()

    assert len(contacts) == 1


@pytest.mark.asyncio
async def test_customer_information_history_is_persisted(
    db_session,
    unidentified_conversation,
    customer_information_service,
):
    information = [
        CustomerInformationData(
            field_name="full_name",
            value="John Smith",
            confidence_score=0.95,
            is_correction=False,
        ),
        CustomerInformationData(
            field_name="email",
            value="john@example.com",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
        source="integration_test",
    )

    await db_session.commit()

    result = await db_session.execute(
        select(CustomerInformationHistory).where(
            CustomerInformationHistory.customer_id == customer.id
        )
    )

    history = result.scalars().all()

    assert len(history) == 2

    full_name_history = next(
        item for item in history if item.field_name == "full_name"
    )

    assert full_name_history.previous_value is None
    assert full_name_history.new_value == "John Smith"
    assert full_name_history.source == "integration_test"


@pytest.mark.asyncio
async def test_existing_customer_information_is_not_overwritten_without_correction(
    db_session,
    customer_conversation,
    customer_information_service,
):
    customer, conversation = customer_conversation

    original_name = customer.full_name

    information = [
        CustomerInformationData(
            field_name="full_name",
            value="Different Name",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    result = await customer_information_service.process_information(
        conversation_id=conversation.id,
        information=information,
    )

    await db_session.commit()
    await db_session.refresh(customer)

    assert result.id == customer.id
    assert customer.full_name == original_name


@pytest.mark.asyncio
async def test_customer_information_can_be_updated_with_approved_correction(
    db_session,
    customer_conversation,
    customer_information_service,
):
    customer, conversation = customer_conversation

    information = [
        CustomerInformationData(
            field_name="full_name",
            value="Updated Customer Name",
            confidence_score=0.95,
            is_correction=True,
        ),
    ]

    await customer_information_service.process_information(
        conversation_id=conversation.id,
        information=information,
    )

    await db_session.commit()
    await db_session.refresh(customer)

    assert customer.full_name == "Updated Customer Name"

    result = await db_session.execute(
        select(CustomerInformationHistory).where(
            CustomerInformationHistory.customer_id == customer.id,
            CustomerInformationHistory.field_name == "full_name",
        )
    )

    history = result.scalars().all()

    assert len(history) == 1
    assert history[0].previous_value == "Integration Test Customer"
    assert history[0].new_value == "Updated Customer Name"
    assert history[0].is_correction is True


@pytest.mark.asyncio
async def test_low_confidence_information_is_not_persisted(
    db_session,
    unidentified_conversation,
    customer_information_service,
):
    information = [
        CustomerInformationData(
            field_name="full_name",
            value="Uncertain Customer",
            confidence_score=0.50,
            is_correction=False,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    assert customer is None

    await db_session.refresh(unidentified_conversation)

    assert unidentified_conversation.customer_id is None


@pytest.mark.asyncio
async def test_customer_can_be_linked_to_lead_after_identification(
    db_session,
    unidentified_conversation,
    customer_information_service,
    lead_service,
):
    information = [
        CustomerInformationData(
            field_name="full_name",
            value="John Smith",
            confidence_score=0.95,
            is_correction=False,
        ),
        CustomerInformationData(
            field_name="email",
            value="john@example.com",
            confidence_score=0.95,
            is_correction=False,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=unidentified_conversation.id,
        information=information,
    )

    await db_session.commit()

    assert customer is not None

    lead = await lead_service.ensure_lead(
        unidentified_conversation.id
    )

    await db_session.commit()

    assert lead is not None
    assert lead.customer_id == customer.id

    await db_session.refresh(unidentified_conversation)

    assert unidentified_conversation.customer_id == customer.id
    assert unidentified_conversation.lead_id == lead.id
