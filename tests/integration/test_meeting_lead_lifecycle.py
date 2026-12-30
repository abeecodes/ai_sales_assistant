
from datetime import UTC, datetime, timedelta

import pytest
from sales_assistant.infrastructure.database.models.lead_qualification import (
    LeadQualification,
)
from sales_assistant.infrastructure.database.models.conversation import Conversation
from sales_assistant.infrastructure.database.models.customer import Customer
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)
from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)
@pytest.fixture
async def sales_context(db_session):
    customer = Customer(
        full_name="Lifecycle Test Customer",
        company_name="Lifecycle Test LLC",
        metadata_json={},
    )
    db_session.add(customer)
    await db_session.flush()

    lead = Lead(
        customer_id=customer.id,
        opportunity_name="Dubai Company Formation",
        business_activity="Management Consultancy",
        jurisdiction="mainland",
        status="qualifying",
    )
    db_session.add(lead)
    await db_session.flush()

    conversation = Conversation(
        customer_id=customer.id,
        lead_id=lead.id,
        channel="web",
        status="active",
        current_stage="discovery",
        metadata_json={},
    )
    db_session.add(conversation)

    await db_session.commit()

    return customer, lead, conversation

@pytest.mark.asyncio
async def test_confirmed_meeting_updates_lead_status(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="google_meet",
    )

    await management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=datetime.now(UTC) + timedelta(days=4),
    )

    await db_session.refresh(lead)

    assert lead.status == "meeting_scheduled"


@pytest.mark.asyncio
async def test_rescheduled_meeting_keeps_lead_scheduled(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="phone",
    )

    await management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=datetime.now(UTC) + timedelta(days=4),
    )

    await management_service.reschedule_meeting(
        meeting_id=meeting.id,
        new_datetime=datetime.now(UTC) + timedelta(days=5),
    )

    await db_session.refresh(lead)

    assert lead.status == "meeting_scheduled"


@pytest.mark.asyncio
async def test_completed_meeting_does_not_automatically_convert_lead(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="google_meet",
    )

    await management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=datetime.now(UTC) + timedelta(days=4),
    )

    await management_service.complete_meeting(meeting.id)

    await db_session.refresh(lead)

    assert lead.status != "converted"
@pytest.mark.asyncio
async def test_cancelling_meeting_returns_incomplete_lead_to_qualifying(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="google_meet",
    )

    await management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=datetime.now(UTC) + timedelta(days=4),
    )

    await management_service.cancel_meeting(
        meeting_id=meeting.id,
        internal_notes="Customer requested cancellation.",
    )

    await db_session.refresh(lead)

    assert lead.status == "qualifying"
@pytest.mark.asyncio
async def test_cancelling_meeting_returns_complete_lead_to_qualified(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    topics = [
        "budget",
        "business_activity",
        "license_type",
        "jurisdiction",
        "incorporation_location",
        "start_timeline",
    ]

    for topic in topics:
        db_session.add(
            LeadQualification(
                lead_id=lead.id,
                topic=topic,
                value=f"Test {topic}",
                status="provided",
                confidence_score=0.95,
                source="conversation",
                is_correction=False,
            )
        )

    await db_session.flush()

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="phone",
    )

    await management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=datetime.now(UTC) + timedelta(days=4),
    )

    await management_service.cancel_meeting(
        meeting_id=meeting.id,
        internal_notes="Customer requested cancellation.",
    )

    await db_session.refresh(lead)

    assert lead.status == "qualified"