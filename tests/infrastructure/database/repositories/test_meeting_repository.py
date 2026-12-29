
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from sales_assistant.infrastructure.database.models.meeting import Meeting
from sales_assistant.infrastructure.database.repositories.meeting_repository import (
    MeetingRepository,
)


@pytest.fixture
def session():
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    return mock_session


@pytest.fixture
def repository(session):
    return MeetingRepository(session)


@pytest.fixture
def sample_meeting():
    return Meeting(
        id=uuid4(),
        customer_id=uuid4(),
        meeting_method="google_meet",
        preferred_datetime=datetime(
            2027, 1, 10, 10, 0, tzinfo=UTC
        ),
        timezone="Asia/Dubai",
        duration_minutes=30,
        status="requested",
        metadata_json={},
    )


@pytest.mark.asyncio
async def test_create_meeting(repository, session):
    customer_id = uuid4()
    preferred_datetime = datetime(
        2027, 1, 10, 10, 0, tzinfo=UTC
    )

    meeting = await repository.create(
        customer_id=customer_id,
        preferred_datetime=preferred_datetime,
        meeting_method="phone",
    )

    assert isinstance(meeting, Meeting)
    assert meeting.customer_id == customer_id
    assert meeting.meeting_method == "phone"
    assert meeting.status == "requested"

    session.add.assert_called_once_with(meeting)
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_meeting_invalid_method(repository):
    with pytest.raises(ValueError, match="Invalid meeting method"):
        await repository.create(
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC),
            meeting_method="zoom",
        )


@pytest.mark.asyncio
async def test_create_meeting_invalid_status(repository):
    with pytest.raises(ValueError, match="Invalid meeting status"):
        await repository.create(
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC),
            meeting_method="phone",
            status="pending",
        )


@pytest.mark.asyncio
async def test_create_meeting_invalid_duration(repository):
    with pytest.raises(ValueError, match="between 15 and 240"):
        await repository.create(
            customer_id=uuid4(),
            preferred_datetime=datetime.now(UTC),
            meeting_method="phone",
            duration_minutes=10,
        )


@pytest.mark.asyncio
async def test_get_by_id(repository, session, sample_meeting):
    result = MagicMock()
    result.scalar_one_or_none.return_value = sample_meeting
    session.execute.return_value = result

    meeting = await repository.get_by_id(sample_meeting.id)

    assert meeting == sample_meeting
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_by_id_not_found(repository, session):
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    meeting = await repository.get_by_id(uuid4())

    assert meeting is None


@pytest.mark.asyncio
async def test_get_by_customer(repository, session, sample_meeting):
    result = MagicMock()
    result.scalars.return_value.all.return_value = [sample_meeting]
    session.execute.return_value = result

    meetings = await repository.get_by_customer(
        sample_meeting.customer_id
    )

    assert meetings == [sample_meeting]


@pytest.mark.asyncio
async def test_get_by_lead(repository, session, sample_meeting):
    lead_id = uuid4()
    result = MagicMock()
    result.scalars.return_value.all.return_value = [sample_meeting]
    session.execute.return_value = result

    meetings = await repository.get_by_lead(lead_id)

    assert meetings == [sample_meeting]


@pytest.mark.asyncio
async def test_get_by_conversation(repository, session, sample_meeting):
    conversation_id = uuid4()
    result = MagicMock()
    result.scalars.return_value.all.return_value = [sample_meeting]
    session.execute.return_value = result

    meetings = await repository.get_by_conversation(conversation_id)

    assert meetings == [sample_meeting]


@pytest.mark.asyncio
async def test_get_by_status(repository, session, sample_meeting):
    result = MagicMock()
    result.scalars.return_value.all.return_value = [sample_meeting]
    session.execute.return_value = result

    meetings = await repository.get_by_status("requested")

    assert meetings == [sample_meeting]


@pytest.mark.asyncio
async def test_get_by_status_invalid(repository):
    with pytest.raises(ValueError, match="Invalid meeting status"):
        await repository.get_by_status("unknown")


@pytest.mark.asyncio
async def test_get_by_status_invalid_limit(repository):
    with pytest.raises(ValueError, match="greater than zero"):
        await repository.get_by_status("requested", limit=0)


@pytest.mark.asyncio
async def test_list_recent(repository, session, sample_meeting):
    result = MagicMock()
    result.scalars.return_value.all.return_value = [sample_meeting]
    session.execute.return_value = result

    meetings = await repository.list_recent(limit=10)

    assert meetings == [sample_meeting]


@pytest.mark.asyncio
async def test_update_meeting(repository, sample_meeting, session):
    repository.get_by_id = AsyncMock(return_value=sample_meeting)

    updated = await repository.update(
        sample_meeting.id,
        meeting_method="phone",
        customer_notes="Please call me.",
    )

    assert updated.meeting_method == "phone"
    assert updated.customer_notes == "Please call me."
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_invalid_field(repository, sample_meeting):
    repository.get_by_id = AsyncMock(return_value=sample_meeting)

    with pytest.raises(ValueError, match="Invalid meeting update fields"):
        await repository.update(
            sample_meeting.id,
            customer_id=uuid4(),
        )


@pytest.mark.asyncio
async def test_update_not_found(repository):
    repository.get_by_id = AsyncMock(return_value=None)

    updated = await repository.update(
        uuid4(),
        meeting_method="phone",
    )

    assert updated is None


@pytest.mark.asyncio
async def test_update_status(repository, sample_meeting, session):
    repository.get_by_id = AsyncMock(return_value=sample_meeting)

    updated = await repository.update_status(
        sample_meeting.id,
        "confirmed",
    )

    assert updated.status == "confirmed"
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_status_invalid(repository):
    with pytest.raises(ValueError, match="Invalid meeting status"):
        await repository.update_status(uuid4(), "pending")


@pytest.mark.asyncio
async def test_delete_meeting(repository, sample_meeting, session):
    repository.get_by_id = AsyncMock(return_value=sample_meeting)

    deleted = await repository.delete(sample_meeting.id)

    assert deleted is True
    session.delete.assert_awaited_once_with(sample_meeting)
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_not_found(repository, session):
    repository.get_by_id = AsyncMock(return_value=None)

    deleted = await repository.delete(uuid4())

    assert deleted is False
    session.delete.assert_not_awaited()
