
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)


@pytest.fixture
def service():
    instance = MeetingHandoffService.__new__(MeetingHandoffService)

    instance.session = AsyncMock()
    instance.conversation_repository = MagicMock()
    instance.meeting_repository = MagicMock()
    instance.meeting_service = MagicMock()

    instance.conversation_repository.get_active = AsyncMock()
    instance.conversation_repository.update_metadata = AsyncMock()
    instance.conversation_repository.update_stage = AsyncMock()

    instance.meeting_repository.get_by_conversation = AsyncMock()

    instance.meeting_service.request_meeting = AsyncMock()

    return instance


@pytest.mark.asyncio
async def test_creates_meeting_after_acceptance(service):
    conversation_id = uuid4()
    customer_id = uuid4()
    meeting = SimpleNamespace(id=uuid4(), status="requested")

    service.conversation_repository.get_active.return_value = (
        SimpleNamespace(
            id=conversation_id,
            metadata_json={},
        )
    )

    service.meeting_service.request_meeting.return_value = meeting

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer_id,
        preferred_datetime=datetime.now(UTC)
        + timedelta(days=2),
        meeting_method="google_meet",
    )

    assert result is meeting
    service.meeting_service.request_meeting.assert_awaited_once()
    service.conversation_repository.update_metadata.assert_awaited_once()
    service.conversation_repository.update_stage.assert_awaited_once_with(
        conversation_id,
        "meeting_requested",
    )


@pytest.mark.asyncio
async def test_rejects_inactive_conversation(service):
    service.conversation_repository.get_active.return_value = None

    with pytest.raises(ValueError, match="does not exist"):
        await service.request_sales_consultation(
            conversation_id=uuid4(),
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC)
            + timedelta(days=2),
            meeting_method="phone",
        )

    service.meeting_service.request_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_prevents_duplicate_active_meeting(service):
    conversation_id = uuid4()

    service.conversation_repository.get_active.return_value = (
        SimpleNamespace(
            id=conversation_id,
            metadata_json={
                "sales_handoff": {
                    "meeting_requested": True,
                }
            },
        )
    )

    service.meeting_repository.get_by_conversation.return_value = [
        SimpleNamespace(status="requested")
    ]

    with pytest.raises(ValueError, match="already exists"):
        await service.request_sales_consultation(
            conversation_id=conversation_id,
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC)
            + timedelta(days=2),
            meeting_method="phone",
        )

    service.meeting_service.request_meeting.assert_not_awaited()


@pytest.mark.asyncio
async def test_allows_new_request_after_previous_meeting_cancelled(service):
    conversation_id = uuid4()
    meeting = SimpleNamespace(id=uuid4(), status="requested")

    service.conversation_repository.get_active.return_value = (
        SimpleNamespace(
            id=conversation_id,
            metadata_json={
                "sales_handoff": {
                    "meeting_requested": True,
                }
            },
        )
    )

    service.meeting_repository.get_by_conversation.return_value = [
        SimpleNamespace(status="cancelled")
    ]

    service.meeting_service.request_meeting.return_value = meeting

    result = await service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=uuid4(),
        preferred_datetime=datetime.now(UTC)
        + timedelta(days=2),
        meeting_method="phone",
    )

    assert result is meeting
    service.meeting_service.request_meeting.assert_awaited_once()
