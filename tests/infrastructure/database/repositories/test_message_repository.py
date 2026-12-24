
from datetime import datetime, timedelta, timezone

import pytest

from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    MessageRepository,
)


@pytest.mark.asyncio
async def test_create_customer_message(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    message = await message_repository.create(
        conversation_id=conversation.id,
        role="customer",
        content="I want to start a consultancy in Dubai.",
    )

    assert message.id is not None
    assert message.conversation_id == conversation.id
    assert message.role == "customer"
    assert message.content == "I want to start a consultancy in Dubai."


@pytest.mark.asyncio
async def test_create_message_with_metadata(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    message = await message_repository.create(
        conversation_id=conversation.id,
        role="assistant",
        content="What is your estimated budget?",
        message_metadata={"stage": "qualification"},
    )

    assert message.message_metadata == {"stage": "qualification"}


@pytest.mark.asyncio
async def test_get_message_by_id(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    created = await message_repository.create(
        conversation_id=conversation.id,
        role="customer",
        content="My budget is AED 50,000.",
    )

    retrieved = await message_repository.get_by_id(created.id)

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.content == "My budget is AED 50,000."


@pytest.mark.asyncio
async def test_get_conversation_history(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    first = await message_repository.create(
        conversation_id=conversation.id,
        role="customer",
        content="Hello.",
    )

    second = await message_repository.create(
        conversation_id=conversation.id,
        role="assistant",
        content="How can I help?",
    )

    third = await message_repository.create(
        conversation_id=conversation.id,
        role="customer",
        content="I need a business license.",
    )

    # Explicit timestamps avoid ambiguity from PostgreSQL's
    # transaction-level now() timestamp default.
    base_time = datetime.now(timezone.utc)

    first.created_at = base_time
    second.created_at = base_time + timedelta(seconds=1)
    third.created_at = base_time + timedelta(seconds=2)

    await db_session.flush()

    history = await message_repository.get_history(conversation.id)

    assert len(history) == 3
    assert [message.id for message in history] == [
        first.id,
        second.id,
        third.id,
    ]


@pytest.mark.asyncio
async def test_get_history_with_limit_returns_latest_messages(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    messages = []

    for index in range(4):
        message = await message_repository.create(
            conversation_id=conversation.id,
            role="customer",
            content=f"Message {index + 1}",
        )
        messages.append(message)

    base_time = datetime.now(timezone.utc)

    for index, message in enumerate(messages):
        message.created_at = base_time + timedelta(seconds=index)

    await db_session.flush()

    history = await message_repository.get_history(
        conversation.id,
        limit=2,
    )

    assert len(history) == 2
    assert [message.content for message in history] == [
        "Message 3",
        "Message 4",
    ]


@pytest.mark.asyncio
async def test_get_latest_message(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    first = await message_repository.create(
        conversation.id,
        "customer",
        "Hello",
    )

    second = await message_repository.create(
        conversation.id,
        "assistant",
        "Welcome",
    )

    base_time = datetime.now(timezone.utc)
    first.created_at = base_time
    second.created_at = base_time + timedelta(seconds=1)

    await db_session.flush()

    latest = await message_repository.get_latest(conversation.id)

    assert latest is not None
    assert latest.id == second.id


@pytest.mark.asyncio
async def test_count_messages(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    await message_repository.create(
        conversation.id,
        "customer",
        "Hello",
    )

    await message_repository.create(
        conversation.id,
        "assistant",
        "Hi",
    )

    count = await message_repository.count(conversation.id)

    assert count == 2


@pytest.mark.asyncio
async def test_empty_conversation_history(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)

    conversation = await conversation_repository.create()

    history = await message_repository.get_history(conversation.id)
    latest = await message_repository.get_latest(conversation.id)
    count = await message_repository.count(conversation.id)

    assert history == []
    assert latest is None
    assert count == 0
