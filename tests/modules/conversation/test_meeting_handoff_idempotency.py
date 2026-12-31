
from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)


@pytest.fixture
def setup_service():
    service = MeetingHandoffService.__new__(MeetingHandoffService)
    service.session = SimpleNamespace(
        flush=AsyncMock()
    )
    service.conversation_repository = SimpleNamespace(
        get_by_id=AsyncMock(),
        update_metadata=AsyncMock(),
        update_stage=AsyncMock(),
    )

    service.meeting_repository = SimpleNamespace(
        get_by_conversation=AsyncMock(),
    )

    service.meeting_service = SimpleNamespace(
        request_meeting=AsyncMock(),
        reschedule_meeting=AsyncMock(),
    )

    return service


@pytest.fixture
def meeting_data():
    return {
        "conversation_id": uuid4(),
        "customer_id": uuid4(),
        "lead_id": uuid4(),
        "preferred_datetime": datetime.fromisoformat(
            "2027-01-05T11:00:00+04:00"
        ),
        "meeting_method": "google_meet",
        "timezone_name": "Asia/Dubai",
    }


def make_conversation(conversation_id):
    return SimpleNamespace(
        id=conversation_id,
        metadata_json={},
    )


def make_meeting(
    meeting_id=None,
    preferred_datetime=None,
    meeting_method="google_meet",
    timezone="Asia/Dubai",
    status="requested",
):
    return SimpleNamespace(
        id=meeting_id or uuid4(),
        preferred_datetime=preferred_datetime,
        meeting_method=meeting_method,
        timezone=timezone,
        status=status,
    )


@pytest.mark.asyncio
async def test_first_request_creates_meeting(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(conversation_id)
    )
    service.meeting_repository.get_by_conversation.return_value = []

    created_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"]
    )
    service.meeting_service.request_meeting.return_value = created_meeting

    result = await service.request_sales_consultation(**meeting_data)

    assert result.id == created_meeting.id

    service.meeting_service.request_meeting.assert_awaited_once()
    service.meeting_service.reschedule_meeting.assert_not_awaited()

    service.conversation_repository.update_metadata.assert_awaited_once()
    service.conversation_repository.update_stage.assert_awaited_once()


@pytest.mark.asyncio
async def test_same_request_returns_existing_meeting(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(conversation_id)
    )

    existing_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"],
        meeting_method="google_meet",
        timezone="Asia/Dubai",
    )

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    result = await service.request_sales_consultation(**meeting_data)

    assert result.id == existing_meeting.id

    service.meeting_service.request_meeting.assert_not_awaited()
    service.meeting_service.reschedule_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_datetime_reschedules_existing_meeting(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(conversation_id)
    )

    old_datetime = datetime.fromisoformat(
        "2027-01-05T11:00:00+04:00"
    )

    new_datetime = datetime.fromisoformat(
        "2027-01-05T14:00:00+04:00"
    )

    existing_meeting = make_meeting(
        preferred_datetime=old_datetime
    )

    updated_meeting = make_meeting(
        meeting_id=existing_meeting.id,
        preferred_datetime=new_datetime,
        status="rescheduled",
    )

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    service.meeting_service.reschedule_meeting.return_value = (
        updated_meeting
    )

    updated_data = {
        **meeting_data,
        "preferred_datetime": new_datetime,
    }

    result = await service.request_sales_consultation(**updated_data)

    assert result.id == existing_meeting.id
    assert result.preferred_datetime == new_datetime
    assert result.status == "rescheduled"

    service.meeting_service.reschedule_meeting.assert_awaited_once_with(
        meeting_id=existing_meeting.id,
        new_datetime=new_datetime,
        meeting_method="google_meet",
        timezone_name="Asia/Dubai",
    )

    service.meeting_service.request_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_method_reschedules_existing_meeting(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(conversation_id)
    )

    existing_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"],
        meeting_method="phone",
    )

    updated_meeting = make_meeting(
        meeting_id=existing_meeting.id,
        preferred_datetime=meeting_data["preferred_datetime"],
        meeting_method="google_meet",
        status="rescheduled",
    )

    service.meeting_repository.get_by_conversation.return_value = [
        existing_meeting
    ]

    service.meeting_service.reschedule_meeting.return_value = (
        updated_meeting
    )

    result = await service.request_sales_consultation(**meeting_data)

    assert result.id == existing_meeting.id
    assert result.meeting_method == "google_meet"

    service.meeting_service.reschedule_meeting.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_meeting_allows_new_request(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(conversation_id)
    )

    cancelled_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"],
        status="cancelled",
    )

    new_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"],
    )

    service.meeting_repository.get_by_conversation.return_value = [
        cancelled_meeting
    ]

    service.meeting_service.request_meeting.return_value = new_meeting

    result = await service.request_sales_consultation(**meeting_data)

    assert result.id == new_meeting.id
    assert result.id != cancelled_meeting.id

    service.meeting_service.request_meeting.assert_awaited_once()
    service.meeting_service.reschedule_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_meeting_state_is_saved_without_sales_handoff(
    setup_service,
    meeting_data,
):
    service = setup_service
    conversation_id = meeting_data["conversation_id"]

    conversation = make_conversation(conversation_id)

    service.conversation_repository.get_by_id.return_value = conversation
    service.meeting_repository.get_by_conversation.return_value = []

    created_meeting = make_meeting(
        preferred_datetime=meeting_data["preferred_datetime"]
    )

    service.meeting_service.request_meeting.return_value = created_meeting

    await service.request_sales_consultation(**meeting_data)

    service.conversation_repository.update_metadata.assert_awaited_once()

    saved_metadata = (
        service.conversation_repository.update_metadata.await_args.args[1]
    )

    assert "meeting_state" in saved_metadata
    assert "sales_handoff" not in saved_metadata

    state = saved_metadata["meeting_state"]

    assert state["meeting_requested"] is True
    assert state["meeting_id"] == str(created_meeting.id)
    assert state["meeting_status"] == created_meeting.status
    assert state["meeting_method"] == "google_meet"
    assert state["timezone_name"] == "Asia/Dubai"
    assert state["handoff_in_progress"] is False


@pytest.mark.asyncio
async def test_invalid_meeting_method_is_rejected(
    setup_service,
    meeting_data,
):
    service = setup_service

    service.conversation_repository.get_by_id.return_value = (
        make_conversation(meeting_data["conversation_id"])
    )

    invalid_data = {
        **meeting_data,
        "meeting_method": "zoom",
    }

    with pytest.raises(ValueError, match="Invalid meeting method"):
        await service.request_sales_consultation(**invalid_data)

    service.meeting_service.request_meeting.assert_not_awaited()
    service.meeting_service.reschedule_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_conversation_is_rejected(
    setup_service,
    meeting_data,
):
    service = setup_service
    service.conversation_repository.get_by_id.return_value = None

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.request_sales_consultation(**meeting_data)

    service.meeting_repository.get_by_conversation.assert_not_awaited()
    service.meeting_service.request_meeting.assert_not_awaited()
