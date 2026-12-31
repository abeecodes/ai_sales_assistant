
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)


@pytest.fixture
def service():
    instance = MeetingHandoffService.__new__(MeetingHandoffService)

    instance.session = SimpleNamespace(flush=AsyncMock())

    instance.conversation_repository = SimpleNamespace(
        get_by_id=AsyncMock(),
        update_metadata=AsyncMock(),
        update_stage=AsyncMock(),
    )

    instance.meeting_repository = SimpleNamespace(
        get_by_conversation=AsyncMock(return_value=[])
    )

    instance.meeting_service = SimpleNamespace(
        request_meeting=AsyncMock(),
        reschedule_meeting=AsyncMock(),
    )

    return instance


def make_meeting(
    preferred_datetime,
    meeting_method="google_meet",
    timezone="Asia/Dubai",
    status="requested",
    customer_id=None,
    lead_id=None,
):
    return SimpleNamespace(
        id=uuid4(),
        status=status,
        preferred_datetime=preferred_datetime,
        meeting_method=meeting_method,
        timezone=timezone,
        customer_id=customer_id or uuid4(),
        lead_id=lead_id,
    )

@pytest.mark.asyncio
async def test_creates_meeting_after_acceptance(service):
    conversation_id = uuid4()
    customer_id = uuid4()
    preferred_datetime = datetime.now(UTC) + timedelta(days=2)

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )

    meeting = make_meeting(preferred_datetime)
    service.meeting_service.request_meeting.return_value = meeting

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer_id,
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
    )

    assert result is meeting
    service.meeting_service.request_meeting.assert_awaited_once()
    service.conversation_repository.update_metadata.assert_awaited_once()
    service.conversation_repository.update_stage.assert_awaited_once_with(
        conversation_id,
        "meeting_requested",
    )
    service.session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_rejects_inactive_conversation(service):
    service.conversation_repository.get_by_id.return_value = None

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.request_sales_consultation(
            conversation_id=uuid4(),
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC) + timedelta(days=2),
            meeting_method="phone",
        )

    service.meeting_service.request_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_request_returns_existing_meeting(service):
    conversation_id = uuid4()
    preferred_datetime = datetime.now(UTC) + timedelta(days=2)

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )

    customer_id = uuid4()

    existing_meeting = make_meeting(
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
        customer_id=customer_id,
    )

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer_id,
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
    )

    assert result is existing_meeting
    service.meeting_service.request_meeting.assert_not_awaited()
    service.meeting_service.reschedule_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_request_reschedules_existing_meeting(service):
    conversation_id = uuid4()
    old_datetime = datetime.now(UTC) + timedelta(days=2)
    new_datetime = old_datetime + timedelta(hours=3)

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )
    customer_id = uuid4()

    existing_meeting = make_meeting(
        old_datetime,
        customer_id=customer_id,
    )

    updated_meeting = make_meeting(
        preferred_datetime=new_datetime,
        status="rescheduled",
        customer_id=customer_id,
    )

    updated_meeting.id = existing_meeting.id

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    service.meeting_service.reschedule_meeting.return_value = updated_meeting

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer_id,
        preferred_datetime=new_datetime,
        meeting_method="google_meet",
    )

    assert result is updated_meeting
    service.meeting_service.reschedule_meeting.assert_awaited_once()
    service.meeting_service.request_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_allows_new_request_after_previous_meeting_cancelled(service):
    conversation_id = uuid4()
    preferred_datetime = datetime.now(UTC) + timedelta(days=2)

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )

    cancelled_meeting = make_meeting(
        preferred_datetime,
        status="cancelled",
    )

    new_meeting = make_meeting(preferred_datetime)

    service.meeting_repository.get_by_conversation.return_value = [
        cancelled_meeting
    ]
    service.meeting_service.request_meeting.return_value = new_meeting

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=uuid4(),
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
    )

    assert result is new_meeting
    service.meeting_service.request_meeting.assert_awaited_once()

@pytest.mark.asyncio
async def test_rejects_existing_meeting_for_different_customer(service):
    conversation_id = uuid4()
    customer_id = uuid4()

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )

    existing_meeting = make_meeting(
        preferred_datetime=datetime.now(UTC) + timedelta(days=2)
    )
    existing_meeting.customer_id = uuid4()

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    with pytest.raises(ValueError, match="different customer|does not belong"):
        await service.request_sales_consultation(
            conversation_id=conversation_id,
            customer_id=customer_id,
            preferred_datetime=existing_meeting.preferred_datetime,
            meeting_method=existing_meeting.meeting_method,
        )

    service.meeting_service.request_meeting.assert_not_awaited()
    service.meeting_service.reschedule_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_existing_meeting_for_different_lead(service):
    conversation_id = uuid4()
    customer_id = uuid4()
    lead_id = uuid4()

    service.conversation_repository.get_by_id.return_value = (
       SimpleNamespace(
            id=conversation_id,
            status="active",
            metadata_json={},
        )
    )

    existing_meeting = make_meeting(
        preferred_datetime=datetime.now(UTC) + timedelta(days=2)
    )
    existing_meeting.customer_id = customer_id
    existing_meeting.lead_id = uuid4()

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    with pytest.raises(ValueError, match="different lead|does not belong"):
        await service.request_sales_consultation(
            conversation_id=conversation_id,
            customer_id=customer_id,
            lead_id=lead_id,
            preferred_datetime=existing_meeting.preferred_datetime,
            meeting_method=existing_meeting.meeting_method,
        )

    service.meeting_service.request_meeting.assert_not_awaited()
    service.meeting_service.reschedule_meeting.assert_not_awaited()