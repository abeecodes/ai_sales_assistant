
import pytest

from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
)


@pytest.mark.asyncio
async def test_create_conversation(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create(
        channel="web",
        current_stage="initial",
        metadata_json={"source": "website"},
    )

    assert conversation.id is not None
    assert conversation.channel == "web"
    assert conversation.status == "active"
    assert conversation.current_stage == "initial"
    assert conversation.metadata_json == {"source": "website"}


@pytest.mark.asyncio
async def test_get_conversation_by_id(db_session):
    repository = ConversationRepository(db_session)

    created = await repository.create()

    retrieved = await repository.get_by_id(created.id)

    assert retrieved is not None
    assert retrieved.id == created.id


@pytest.mark.asyncio
async def test_get_active_conversation(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    retrieved = await repository.get_active(conversation.id)

    assert retrieved is not None
    assert retrieved.status == "active"


@pytest.mark.asyncio
async def test_get_active_returns_none_for_completed_conversation(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    await repository.update_status(
        conversation.id,
        "completed",
    )

    retrieved = await repository.get_active(conversation.id)

    assert retrieved is None


@pytest.mark.asyncio
async def test_update_conversation_status(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    updated = await repository.update_status(
        conversation.id,
        "handed_off",
    )

    assert updated is not None
    assert updated.status == "handed_off"
    assert updated.ended_at is not None


@pytest.mark.asyncio
async def test_reactivate_conversation_clears_ended_at(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    await repository.update_status(
        conversation.id,
        "completed",
    )

    updated = await repository.update_status(
        conversation.id,
        "active",
    )

    assert updated is not None
    assert updated.status == "active"
    assert updated.ended_at is None


@pytest.mark.asyncio
async def test_update_conversation_stage(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    updated = await repository.update_stage(
        conversation.id,
        "qualification",
    )

    assert updated is not None
    assert updated.current_stage == "qualification"


@pytest.mark.asyncio
async def test_update_conversation_metadata(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    updated = await repository.update_metadata(
        conversation.id,
        {"customer_type": "startup"},
    )

    assert updated is not None
    assert updated.metadata_json == {"customer_type": "startup"}


@pytest.mark.asyncio
async def test_touch_updates_last_message_at(db_session):
    repository = ConversationRepository(db_session)

    conversation = await repository.create()

    updated = await repository.touch(conversation.id)

    assert updated is not None
    assert updated.last_message_at is not None


@pytest.mark.asyncio
async def test_missing_conversation_returns_none(db_session):
    from uuid import uuid4

    repository = ConversationRepository(db_session)

    assert await repository.get_by_id(uuid4()) is None
    assert await repository.update_stage(uuid4(), "qualification") is None
