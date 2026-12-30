from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.lead_management_service import (
    LeadManagementService,
)


@pytest.fixture
def service():
    instance = LeadManagementService.__new__(LeadManagementService)

    instance.session = SimpleNamespace(flush=AsyncMock())

    instance.conversation_repository = SimpleNamespace(get_by_id=AsyncMock())
    instance.conversation_qualification_repository = SimpleNamespace(get_all=AsyncMock())
    instance.lead_repository = SimpleNamespace(
        create=AsyncMock(),
        get_by_id=AsyncMock(),
        update=AsyncMock(),
    )
    instance.lead_qualification_repository = SimpleNamespace(
        get_by_topic=AsyncMock(),
        get_all=AsyncMock(),
        upsert=AsyncMock(),
        initialize_defaults=AsyncMock(),
    )
    instance.lead_history_repository = SimpleNamespace(create=AsyncMock())
    instance.conversation_qualification_history_repository = SimpleNamespace(
        get_by_qualification=AsyncMock(return_value=[])
    )

    return instance


def make_conversation(
    customer_id=None,
    lead_id=None,
):
    return SimpleNamespace(
        id=uuid4(),
        customer_id=customer_id,
        lead_id=lead_id,
    )


def make_qualification(
    topic,
    value,
    status="provided",
    confidence_score=0.90,
):
    return SimpleNamespace(
        id=uuid4(),
        topic=topic,
        value=value,
        status=status,
        confidence_score=confidence_score,
    )


def make_lead():
    return SimpleNamespace(
        id=uuid4(),
        customer_id=uuid4(),
    )


# ---------------------------------------------------------
# ensure_lead
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_lead_creates_lead_for_identified_customer(service):
    customer_id = uuid4()
    conversation = make_conversation(customer_id=customer_id)
    lead = make_lead()

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead

    result = await service.ensure_lead(conversation.id)

    assert result == lead
    assert conversation.lead_id == lead.id

    service.lead_repository.create.assert_awaited_once_with(
        customer_id=customer_id,
        status="qualifying",
    )
    service.session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_lead_does_not_create_lead_without_customer(service):
    conversation = make_conversation()

    service.conversation_repository.get_by_id.return_value = conversation

    result = await service.ensure_lead(conversation.id)

    assert result is None
    service.lead_repository.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_lead_reuses_existing_lead(service):
    lead_id = uuid4()
    conversation = make_conversation(
        customer_id=uuid4(),
        lead_id=lead_id,
    )
    lead = make_lead()

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.get_by_id.return_value = lead

    result = await service.ensure_lead(conversation.id)

    assert result == lead
    service.lead_repository.create.assert_not_awaited()
    service.lead_repository.get_by_id.assert_awaited_once_with(lead_id)


@pytest.mark.asyncio
async def test_ensure_lead_raises_for_missing_conversation(service):
    service.conversation_repository.get_by_id.return_value = None

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.ensure_lead(uuid4())


@pytest.mark.asyncio
async def test_ensure_lead_raises_when_linked_lead_is_missing(service):
    conversation = make_conversation(
        customer_id=uuid4(),
        lead_id=uuid4(),
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.get_by_id.return_value = None

    with pytest.raises(ValueError, match="lead that does not exist"):
        await service.ensure_lead(conversation.id)


# ---------------------------------------------------------
# Budget parsing
# ---------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("AED 50,000", (Decimal("50000"), "AED")),
        ("50000 AED", (Decimal("50000"), "AED")),
        ("USD 1200", (Decimal("1200"), "USD")),
        ("INR 250000", (Decimal("250000"), "INR")),
        ("50000", (Decimal("50000"), None)),
        (50000, (Decimal("50000"), None)),
        (50000.50, (Decimal("50000.50"), None)),
        ("2500.75 EUR", (Decimal("2500.75"), "EUR")),
    ],
)
def test_parse_budget_valid_values(service, value, expected):
    assert service._parse_budget(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "AED 50,000 USD",
        "around 50000 AED",
        "50k AED",
        "AED -500",
        "AED 50,000 per year",
        None,
        True,
        "",
    ],
)
def test_parse_budget_rejects_ambiguous_or_invalid_values(service, value):
    assert service._parse_budget(value) is None


# ---------------------------------------------------------
# Qualification synchronisation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_returns_none_when_customer_is_not_identified(service):
    conversation = make_conversation()

    service.conversation_repository.get_by_id.return_value = conversation

    result = await service.sync_conversation_qualifications(conversation.id)

    assert result is None
    service.lead_qualification_repository.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_copies_conversation_qualification_to_lead(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualification = make_qualification(
        topic="business_activity",
        value="Restaurant",
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = [qualification]
    service.lead_qualification_repository.get_by_topic.return_value = None

    lead_qualification = SimpleNamespace(id=uuid4())

    service.lead_qualification_repository.upsert.return_value = lead_qualification
    service.lead_qualification_repository.get_all.return_value = []

    result = await service.sync_conversation_qualifications(conversation.id)

    assert result == lead

    service.lead_qualification_repository.upsert.assert_awaited_once_with(
        lead_id=lead.id,
        topic="business_activity",
        value="Restaurant",
        status="provided",
        confidence_score=0.90,
        source="conversation",
        is_correction=False,
        allow_confirmed_correction=False,
    )

    service.lead_history_repository.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_sync_ignores_unmapped_qualification_topics(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualification = make_qualification(
        topic="unknown_topic",
        value="Some value",
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = [qualification]
    service.lead_qualification_repository.get_all.return_value = []

    await service.sync_conversation_qualifications(conversation.id)

    service.lead_qualification_repository.upsert.assert_not_awaited()
    service.lead_history_repository.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_updates_lead_fields_from_completed_qualifications(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualifications = [
        make_qualification("business_activity", "Consulting", "confirmed"),
        make_qualification("license_type", "Professional", "provided"),
        make_qualification("jurisdiction", "Mainland", "confirmed"),
        make_qualification("start_timeline", "Within 30 days", "provided"),
        make_qualification("budget", "AED 50000", "confirmed"),
    ]

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = qualifications
    service.lead_qualification_repository.get_by_topic.return_value = None
    service.lead_qualification_repository.upsert.return_value = SimpleNamespace(id=uuid4())
    service.lead_qualification_repository.get_all.return_value = [
        SimpleNamespace(
            topic="business_activity",
            value="Consulting",
            status="confirmed",
        ),
        SimpleNamespace(
            topic="license_type",
            value="Professional",
            status="provided",
        ),
        SimpleNamespace(
            topic="jurisdiction",
            value="mainland",
            status="confirmed",
        ),
        SimpleNamespace(
            topic="start_timeline",
            value="Within 30 days",
            status="provided",
        ),
        SimpleNamespace(
            topic="budget",
            value="AED 50000",
            status="confirmed",
        ),
    ]

    await service.sync_conversation_qualifications(conversation.id)

    service.lead_repository.update.assert_awaited_once_with(
        lead.id,
        {
            "business_activity": "Consulting",
            "license_type": "Professional",
            "jurisdiction": "mainland",
            "expected_start_timeline": "Within 30 days",
            "budget_amount": Decimal("50000"),
            "budget_currency": "AED",
        },
    )


@pytest.mark.asyncio
async def test_sync_does_not_duplicate_unchanged_qualification(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualification = make_qualification(
        topic="business_activity",
        value="Consulting",
    )

    existing = SimpleNamespace(
        value="Consulting",
        status="provided",
        confidence_score=0.90,
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = [qualification]
    service.lead_qualification_repository.get_by_topic.return_value = existing
    service.lead_qualification_repository.get_all.return_value = []

    await service.sync_conversation_qualifications(conversation.id)

    service.lead_qualification_repository.upsert.assert_not_awaited()
    service.lead_history_repository.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_rejects_unapproved_confirmed_qualification_change(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualification = make_qualification(
        topic="business_activity",
        value="New activity",
    )

    existing = SimpleNamespace(
        value="Old activity",
        status="confirmed",
        confidence_score=0.90,
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = [qualification]
    service.lead_qualification_repository.get_by_topic.return_value = existing

    with pytest.raises(
        ValueError,
        match="Cannot overwrite confirmed lead qualification",
    ):
        await service.sync_conversation_qualifications(conversation.id)

    service.lead_qualification_repository.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_accepts_approved_correction(service):
    conversation = make_conversation(customer_id=uuid4())
    lead = make_lead()

    qualification = make_qualification(
        topic="business_activity",
        value="Updated activity",
        status="confirmed",
    )

    existing = SimpleNamespace(
        value="Old activity",
        status="provided",
        confidence_score=0.70,
    )

    history = SimpleNamespace(
        created_at=1,
        id=uuid4(),
        is_correction=True,
        new_value="Updated activity",
        new_status="confirmed",
        confidence_score=0.95,
    )

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.conversation_qualification_repository.get_all.return_value = [qualification]
    service.lead_qualification_repository.get_by_topic.return_value = existing
    service.conversation_qualification_history_repository.get_by_qualification.return_value = [
        history
    ]
    service.lead_qualification_repository.upsert.return_value = SimpleNamespace(id=uuid4())
    service.lead_qualification_repository.get_all.return_value = []

    await service.sync_conversation_qualifications(conversation.id)

    service.lead_qualification_repository.upsert.assert_awaited_once()

    call_kwargs = service.lead_qualification_repository.upsert.await_args.kwargs

    assert call_kwargs["is_correction"] is True
    service.lead_history_repository.create.assert_awaited_once()
@pytest.mark.asyncio
async def test_ensure_lead_initializes_default_qualifications(service):
    conversation = make_conversation(customer_id=1)
    lead = make_lead()
    lead.id = 10
    lead.customer_id = 1

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.create.return_value = lead
    service.lead_qualification_repository.initialize_defaults = AsyncMock()

    result = await service.ensure_lead(conversation.id)

    assert result == lead
    service.lead_qualification_repository.initialize_defaults.assert_awaited_once_with(
        lead.id
    )


@pytest.mark.asyncio
async def test_ensure_lead_does_not_initialize_defaults_for_existing_lead(service):
    lead = make_lead()
    lead.id = 10
    lead.customer_id = 1

    conversation = make_conversation(customer_id=1, lead_id=lead.id)

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_repository.get_by_id.return_value = lead
    service.lead_qualification_repository.initialize_defaults = AsyncMock()

    result = await service.ensure_lead(conversation.id)

    assert result == lead
    service.lead_qualification_repository.initialize_defaults.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_lead_does_not_initialize_defaults_without_customer(service):
    conversation = make_conversation(customer_id=None)

    service.conversation_repository.get_by_id.return_value = conversation
    service.lead_qualification_repository.initialize_defaults = AsyncMock()

    result = await service.ensure_lead(conversation.id)

    assert result is None
    service.lead_qualification_repository.initialize_defaults.assert_not_awaited()