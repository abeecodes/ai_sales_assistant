
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
)
from sales_assistant.infrastructure.database.models.customer import Customer
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.infrastructure.database.models.meeting import Meeting
from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)


@pytest.fixture
async def sales_context(db_session):
    """Create a customer, lead and active conversation."""

    customer = Customer(
        full_name="Meeting Integration Customer",
        company_name="Integration Trading LLC",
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


@pytest.fixture
def meeting_handoff_service(db_session):
    return MeetingHandoffService(db_session)


def future_meeting_datetime():
    """Return a timezone-aware datetime in the future."""

    return datetime.now(UTC) + timedelta(days=3)


# ---------------------------------------------------------
# Meeting request creation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_customer_acceptance_creates_meeting(
    db_session,
    sales_context,
    meeting_handoff_service,
):
    customer, lead, conversation = sales_context

    meeting = await meeting_handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=future_meeting_datetime(),
        meeting_method="google_meet",
        timezone_name="Asia/Dubai",
        duration_minutes=30,
        customer_notes="Discuss mainland company formation.",
    )

    await db_session.commit()

    assert meeting is not None
    assert meeting.customer_id == customer.id
    assert meeting.lead_id == lead.id
    assert meeting.conversation_id == conversation.id
    assert meeting.meeting_method == "google_meet"
    assert meeting.status == "requested"
    assert meeting.timezone == "Asia/Dubai"
    assert meeting.duration_minutes == 30

    persisted = await db_session.get(Meeting, meeting.id)

    assert persisted is not None
    assert persisted.customer_notes == (
        "Discuss mainland company formation."
    )


@pytest.mark.asyncio
async def test_meeting_request_updates_conversation_handoff_metadata(
    db_session,
    sales_context,
    meeting_handoff_service,
):
    customer, lead, conversation = sales_context

    meeting = await meeting_handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=future_meeting_datetime(),
        meeting_method="phone",
    )

    await db_session.commit()
    await db_session.refresh(conversation)

    handoff = conversation.metadata_json["sales_handoff"]

    assert handoff["consultation_accepted"] is True
    assert handoff["meeting_requested"] is True
    assert handoff["meeting_id"] == str(meeting.id)
    assert handoff["meeting_status"] == "requested"

    assert conversation.current_stage == "meeting_requested"


# ---------------------------------------------------------
# Duplicate request prevention
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_duplicate_active_meeting_request_is_rejected(
    db_session,
    sales_context,
    meeting_handoff_service,
):
    customer, lead, conversation = sales_context

    first_meeting = (
        await meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=future_meeting_datetime(),
            meeting_method="google_meet",
        )
    )

    await db_session.commit()

    with pytest.raises(
        ValueError,
        match="A meeting request already exists",
    ):
        await meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=future_meeting_datetime(),
            meeting_method="phone",
        )

    result = await db_session.execute(
        select(func.count())
        .select_from(Meeting)
        .where(Meeting.conversation_id == conversation.id)
    )

    assert result.scalar_one() == 1
    assert first_meeting.status == "requested"


# ---------------------------------------------------------
# Cancellation and retry
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_new_meeting_can_be_requested_after_cancellation(
    db_session,
    sales_context,
    meeting_handoff_service,
):
    customer, lead, conversation = sales_context

    first_meeting = (
        await meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=future_meeting_datetime(),
            meeting_method="google_meet",
        )
    )

    await db_session.commit()

    first_meeting.status = "cancelled"
    await db_session.commit()

    second_meeting = (
        await meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=future_meeting_datetime(),
            meeting_method="phone",
        )
    )

    await db_session.commit()

    assert second_meeting.id != first_meeting.id
    assert second_meeting.status == "requested"
    assert second_meeting.meeting_method == "phone"

    result = await db_session.execute(
        select(func.count())
        .select_from(Meeting)
        .where(Meeting.conversation_id == conversation.id)
    )

    assert result.scalar_one() == 2


# ---------------------------------------------------------
# Invalid conversation protection
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_meeting_cannot_be_requested_for_inactive_conversation(
    db_session,
    sales_context,
    meeting_handoff_service,
):
    customer, lead, conversation = sales_context

    conversation.status = "completed"
    await db_session.commit()

    with pytest.raises(
        ValueError,
        match="Conversation does not exist or is not active",
    ):
        await meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=future_meeting_datetime(),
            meeting_method="google_meet",
        )

    result = await db_session.execute(
        select(func.count())
        .select_from(Meeting)
        .where(Meeting.conversation_id == conversation.id)
    )

    assert result.scalar_one() == 0
