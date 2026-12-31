from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from types import SimpleNamespace
import pytest

from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)


@pytest.fixture
def session():
    return AsyncMock()


@pytest.fixture
def service(session):
    instance = MeetingManagementService(session)

    instance.meeting_repository = AsyncMock()
    instance.customer_repository = AsyncMock()

    instance.lead_repository = SimpleNamespace(
        get_by_id=AsyncMock(),
        update_status=AsyncMock(),
    )

    instance.lead_qualification_repository = SimpleNamespace(
        get_all=AsyncMock(return_value=[])
    )

    instance.conversation_repository = SimpleNamespace(
        get_by_id=AsyncMock(return_value=None),
        update_metadata=AsyncMock(),
    )

    return instance


@pytest.fixture
def future_datetime():
    return datetime.now(UTC) + timedelta(days=5)


@pytest.fixture
def sample_meeting():
    meeting = MagicMock()
    meeting.id = uuid4()
    meeting.customer_id = uuid4()
    meeting.lead_id = uuid4()
    meeting.conversation_id = uuid4()
    meeting.status = "requested"
    meeting.meeting_method = "google_meet"
    return meeting


# --------------------------------------------------
# REQUEST MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_request_meeting_success(
    service,
    future_datetime,
):
    customer = MagicMock()
    customer.id = uuid4()

    service.customer_repository.get_by_id.return_value = customer
    sample_meeting.lead_id = None
    expected_meeting = MagicMock()
    service.meeting_repository.create.return_value = expected_meeting

    result = await service.request_meeting(
        customer_id=customer.id,
        preferred_datetime=future_datetime,
        meeting_method="google_meet",
    )

    assert result == expected_meeting

    service.customer_repository.get_by_id.assert_awaited_once_with(customer.id)

    service.meeting_repository.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_meeting_customer_not_found(
    service,
    future_datetime,
):
    service.customer_repository.get_by_id.return_value = None
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Customer not found"):
        await service.request_meeting(
            customer_id=uuid4(),
            preferred_datetime=future_datetime,
            meeting_method="phone",
        )

    service.meeting_repository.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_meeting_lead_not_found(
    service,
    future_datetime,
):
    customer_id = uuid4()

    service.customer_repository.get_by_id.return_value = MagicMock()
    service.lead_repository.get_by_id.return_value = None
    with pytest.raises(ValueError, match="Lead not found"):
        await service.request_meeting(
            customer_id=customer_id,
            lead_id=uuid4(),
            preferred_datetime=future_datetime,
            meeting_method="phone",
        )


@pytest.mark.asyncio
async def test_request_meeting_lead_wrong_customer(
    service,
    future_datetime,
):
    customer_id = uuid4()
    lead = SimpleNamespace(
        id=uuid4(),
        customer_id=uuid4(),  # Different customer
    )

    service.customer_repository.get_by_id.return_value = MagicMock()
    service.lead_repository.get_by_id.return_value = lead

    with pytest.raises(ValueError, match="does not belong"):
        await service.request_meeting(
            customer_id=customer_id,
            lead_id=lead.id,
            preferred_datetime=future_datetime,
            meeting_method="phone",
        )

@pytest.mark.asyncio
async def test_request_meeting_conversation_not_found(
    service,
    future_datetime,
):
    service.customer_repository.get_by_id.return_value = MagicMock()
    service.conversation_repository.get_by_id.return_value = None
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Conversation not found"):
        await service.request_meeting(
            customer_id=uuid4(),
            conversation_id=uuid4(),
            preferred_datetime=future_datetime,
            meeting_method="phone",
        )


@pytest.mark.asyncio
async def test_request_meeting_conversation_wrong_customer(
    service,
    future_datetime,
):
    customer_id = uuid4()
    conversation_id = uuid4()

    conversation = SimpleNamespace(
        id=conversation_id,
        customer_id=uuid4(),  # Different customer
        metadata_json={},
    )

    service.customer_repository.get_by_id.return_value = MagicMock()
    service.conversation_repository.get_by_id.return_value = conversation

    with pytest.raises(ValueError, match="does not belong"):
        await service.request_meeting(
            customer_id=customer_id,
            conversation_id=conversation_id,
            preferred_datetime=future_datetime,
            meeting_method="phone",
        )

@pytest.mark.asyncio
async def test_request_meeting_naive_datetime(
    service,
):
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="timezone information"):
        await service.request_meeting(
            customer_id=uuid4(),
            preferred_datetime=datetime.now(),
            meeting_method="phone",
        )

    service.customer_repository.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_meeting_past_datetime(
    service,
):
    past_datetime = datetime.now(UTC) - timedelta(days=1)
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="must be in the future"):
        await service.request_meeting(
            customer_id=uuid4(),
            preferred_datetime=past_datetime,
            meeting_method="phone",
        )


# --------------------------------------------------
# RETRIEVE MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_get_meeting_success(
    service,
    sample_meeting,
):
    service.meeting_repository.get_by_id.return_value = sample_meeting
    sample_meeting.lead_id = None
    result = await service.get_meeting(sample_meeting.id)

    assert result == sample_meeting


@pytest.mark.asyncio
async def test_get_meeting_not_found(service):
    service.meeting_repository.get_by_id.return_value = None
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Meeting not found"):
        await service.get_meeting(uuid4())


@pytest.mark.asyncio
async def test_get_customer_meetings(
    service,
    sample_meeting,
):
    customer = MagicMock()
    service.customer_repository.get_by_id.return_value = customer
    sample_meeting.lead_id = None
    service.meeting_repository.get_by_customer.return_value = [sample_meeting]

    result = await service.get_customer_meetings(sample_meeting.customer_id)

    assert result == [sample_meeting]


@pytest.mark.asyncio
async def test_get_customer_meetings_customer_not_found(service):
    service.customer_repository.get_by_id.return_value = None
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Customer not found"):
        await service.get_customer_meetings(uuid4())


# --------------------------------------------------
# CONFIRM MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_confirm_meeting(
    service,
    sample_meeting,
    future_datetime,
):
    service.meeting_repository.get_by_id.return_value = sample_meeting
    service.meeting_repository.update_status.return_value = sample_meeting
    sample_meeting.lead_id = None
    result = await service.confirm_meeting(
        meeting_id=sample_meeting.id,
        scheduled_datetime=future_datetime,
        executive_name="Sales Executive",
        executive_email="sales@example.com",
        meeting_link="https://meet.google.com/abc-defg-hij",
    )

    assert result == sample_meeting

    service.meeting_repository.update.assert_awaited_once()
    service.meeting_repository.update_status.assert_awaited_once_with(
        sample_meeting.id,
        "confirmed",
    )


@pytest.mark.asyncio
async def test_confirm_meeting_invalid_status(
    service,
    sample_meeting,
    future_datetime,
):
    sample_meeting.status = "completed"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Only requested or rescheduled"):
        await service.confirm_meeting(
            meeting_id=sample_meeting.id,
            scheduled_datetime=future_datetime,
        )

    service.meeting_repository.update.assert_not_awaited()


# --------------------------------------------------
# RESCHEDULE MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_reschedule_meeting(
    service,
    sample_meeting,
    future_datetime,
):
    sample_meeting.status = "confirmed"

    service.meeting_repository.get_by_id.return_value = sample_meeting
    service.meeting_repository.update_status.return_value = sample_meeting
    sample_meeting.lead_id = None
    result = await service.reschedule_meeting(
        meeting_id=sample_meeting.id,
        new_datetime=future_datetime,
    )

    assert result == sample_meeting

    service.meeting_repository.update_status.assert_awaited_once_with(
        sample_meeting.id,
        "rescheduled",
    )


@pytest.mark.asyncio
async def test_reschedule_completed_meeting(
    service,
    sample_meeting,
    future_datetime,
):
    sample_meeting.status = "completed"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="cannot be rescheduled"):
        await service.reschedule_meeting(
            meeting_id=sample_meeting.id,
            new_datetime=future_datetime,
        )


# --------------------------------------------------
# CANCEL MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_meeting(
    service,
    sample_meeting,
):
    sample_meeting.status = "confirmed"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    service.meeting_repository.update_status.return_value = sample_meeting
    sample_meeting.lead_id = None
    sample_meeting.conversation_id = None
    result = await service.cancel_meeting(
        sample_meeting.id,
        internal_notes="Customer requested cancellation.",
    )

    assert result == sample_meeting

    service.meeting_repository.update_status.assert_awaited_once_with(
        sample_meeting.id,
        "cancelled",
    )


@pytest.mark.asyncio
async def test_cancel_completed_meeting(
    service,
    sample_meeting,
):
    sample_meeting.status = "completed"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="cannot be cancelled"):
        await service.cancel_meeting(sample_meeting.id)


# --------------------------------------------------
# COMPLETE MEETING
# --------------------------------------------------


@pytest.mark.asyncio
async def test_complete_meeting(
    service,
    sample_meeting,
):
    sample_meeting.status = "confirmed"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    service.meeting_repository.update_status.return_value = sample_meeting
    sample_meeting.lead_id = None
    result = await service.complete_meeting(
        sample_meeting.id,
        internal_notes="Meeting completed successfully.",
    )

    assert result == sample_meeting

    service.meeting_repository.update_status.assert_awaited_once_with(
        sample_meeting.id,
        "completed",
    )


@pytest.mark.asyncio
async def test_complete_meeting_syncs_conversation_state(
    service,
    sample_meeting,
):
    sample_meeting.status = "confirmed"
    
    conversation = SimpleNamespace(
        id=sample_meeting.conversation_id,
        metadata_json={
            "meeting_state": {
                "meeting_requested": True,
                "meeting_status": "confirmed",
                "meeting_id": str(sample_meeting.id),
            }
        },
    )

    service.meeting_repository.get_by_id.return_value = sample_meeting
    service.meeting_repository.update_status.return_value = sample_meeting
    service.conversation_repository.get_by_id.return_value = conversation

    service.conversation_repository.update_stage = AsyncMock()

    result = await service.complete_meeting(sample_meeting.id)

    assert result == sample_meeting

    service.conversation_repository.update_metadata.assert_awaited_once()
    metadata = service.conversation_repository.update_metadata.await_args.args[1]

    assert metadata["meeting_state"]["meeting_requested"] is True
    assert metadata["meeting_state"]["meeting_status"] == "completed"
    assert metadata["meeting_state"]["meeting_id"] == str(sample_meeting.id)

    service.conversation_repository.update_stage.assert_awaited_once_with(
        sample_meeting.conversation_id,
        "meeting_completed",
    )

@pytest.mark.asyncio
async def test_complete_requested_meeting(
    service,
    sample_meeting,
):
    sample_meeting.status = "requested"
    service.meeting_repository.get_by_id.return_value = sample_meeting
    sample_meeting.lead_id = None
    with pytest.raises(ValueError, match="Only confirmed or rescheduled"):
        await service.complete_meeting(sample_meeting.id)
