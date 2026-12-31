
from datetime import UTC, datetime, timedelta

import pytest

from sales_assistant.infrastructure.database.models.conversation import Conversation
from sales_assistant.infrastructure.database.models.customer import Customer
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)
from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)


@pytest.fixture
async def sales_context(db_session):
    customer = Customer(
        full_name="Edge Case Customer",
        company_name="Edge Case LLC",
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


# --------------------------------------------------
# 1. Duplicate active meeting prevention
# --------------------------------------------------


@pytest.mark.asyncio
async def test_duplicate_active_meeting_request_returns_existing_meeting(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context
    handoff_service = MeetingHandoffService(db_session)

    preferred_datetime = datetime.now(UTC) + timedelta(days=3)

    first_meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
    )

    await db_session.flush()

    second_meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
    )

    assert second_meeting.id == first_meeting.id

# --------------------------------------------------
# 2. Rebooking after cancellation
# --------------------------------------------------


@pytest.mark.asyncio
async def test_new_meeting_can_be_requested_after_cancellation(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)
    management_service = MeetingManagementService(db_session)

    first_meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=3),
        meeting_method="google_meet",
    )

    await management_service.cancel_meeting(
        meeting_id=first_meeting.id,
        internal_notes="Customer requested cancellation.",
    )

    second_meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation.id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=datetime.now(UTC) + timedelta(days=5),
        meeting_method="phone",
    )

    assert second_meeting.id != first_meeting.id
    assert second_meeting.status == "requested"


# --------------------------------------------------
# 3. Inactive conversation rejection
# --------------------------------------------------


@pytest.mark.asyncio
async def test_meeting_request_rejected_for_inactive_conversation(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    conversation.status = "completed"
    await db_session.commit()

    handoff_service = MeetingHandoffService(db_session)

    with pytest.raises(ValueError):
        await handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=datetime.now(UTC) + timedelta(days=3),
            meeting_method="google_meet",
        )


# --------------------------------------------------
# 4. Customer and lead mismatch rejection
# --------------------------------------------------


@pytest.mark.asyncio
async def test_meeting_request_rejected_when_lead_belongs_to_another_customer(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    other_customer = Customer(
        full_name="Other Customer",
        company_name="Other Company",
        metadata_json={},
    )
    db_session.add(other_customer)
    await db_session.flush()

    other_lead = Lead(
        customer_id=other_customer.id,
        opportunity_name="Other Opportunity",
        status="qualifying",
    )
    db_session.add(other_lead)
    await db_session.commit()

    handoff_service = MeetingHandoffService(db_session)

    with pytest.raises(ValueError):
        await handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=other_lead.id,
            preferred_datetime=datetime.now(UTC) + timedelta(days=3),
            meeting_method="google_meet",
        )


# --------------------------------------------------
# 5. Past meeting date rejection
# --------------------------------------------------


@pytest.mark.asyncio
async def test_meeting_request_rejects_past_datetime(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)

    with pytest.raises(ValueError):
        await handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=datetime.now(UTC) - timedelta(days=1),
            meeting_method="google_meet",
        )


# --------------------------------------------------
# 6. Timezone-naive datetime rejection
# --------------------------------------------------


@pytest.mark.asyncio
async def test_meeting_request_rejects_timezone_naive_datetime(
    db_session,
    sales_context,
):
    customer, lead, conversation = sales_context

    handoff_service = MeetingHandoffService(db_session)

    naive_datetime = datetime.now() + timedelta(days=3)

    with pytest.raises(ValueError):
        await handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer.id,
            lead_id=lead.id,
            preferred_datetime=naive_datetime,
            meeting_method="google_meet",
        )


# --------------------------------------------------
# 7. Invalid meeting status transitions
# --------------------------------------------------


@pytest.mark.asyncio
async def test_cancelled_meeting_cannot_be_cancelled_again(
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

    await management_service.cancel_meeting(
        meeting_id=meeting.id,
    )

    with pytest.raises(ValueError):
        await management_service.cancel_meeting(
            meeting_id=meeting.id,
        )


@pytest.mark.asyncio
async def test_requested_meeting_cannot_be_completed_without_confirmation(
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

    with pytest.raises(ValueError):
        await management_service.complete_meeting(meeting.id)

