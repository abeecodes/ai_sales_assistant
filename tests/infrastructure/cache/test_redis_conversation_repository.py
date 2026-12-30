from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from sales_assistant.infrastructure.cache.redis_client import redis_client
from sales_assistant.infrastructure.cache.redis_conversation_repository import (
    RedisConversationRepository,
)
from sales_assistant.infrastructure.database.models.conversation import Conversation
from sales_assistant.infrastructure.database.models.customer import Customer
from sales_assistant.modules.conversation.memory_schemas import (
    ConversationMemory,
    MemoryMessage,
    MemoryQualification,
)
from sales_assistant.modules.conversation.service import ConversationService


@pytest.fixture
async def customer_conversation(db_session, redis_repository):
    """Create a customer and an active conversation for Redis recovery tests."""

    _, conversation_ids = redis_repository

    customer = Customer(
        full_name="Redis Test Customer",
        company_name="Redis Test LLC",
        metadata_json={},
    )

    db_session.add(customer)
    await db_session.flush()

    conversation = Conversation(
        customer_id=customer.id,
        channel="web",
        status="active",
        current_stage="discovery",
        metadata_json={},
    )

    db_session.add(conversation)
    await db_session.commit()

    conversation_ids.append(conversation.id)

    return conversation


@pytest.fixture
async def conversation_service(db_session, redis_repository):
    """Create ConversationService using the real Redis repository."""

    repository, _ = redis_repository

    service = ConversationService(session=db_session)
    service.redis_repository = repository

    return service

@pytest.mark.asyncio
async def test_missing_redis_memory_is_rebuilt_from_postgres(
    conversation_service,
    customer_conversation,
):
    conversation = customer_conversation

    memory = await conversation_service._get_or_hydrate_memory(conversation)

    assert isinstance(memory, ConversationMemory)
    assert memory.conversation_id == conversation.id

    database_messages = await conversation_service.message_repository.get_history(
        conversation.id,
        limit=conversation_service.history_limit,
    )

    assert len(memory.messages) == len(database_messages)


@pytest.mark.asyncio
async def test_redis_read_failure_falls_back_to_postgres(
    conversation_service,
    customer_conversation,
):
    conversation = customer_conversation

    with patch.object(
        conversation_service.redis_repository,
        "get_memory",
        new_callable=AsyncMock,
        side_effect=ConnectionError("Redis unavailable"),
    ):
        memory = await conversation_service._get_or_hydrate_memory(conversation)

    assert memory is not None
    assert memory.conversation_id == conversation.id


@pytest.mark.asyncio
async def test_redis_write_failure_does_not_break_message_cache(
    conversation_service,
    customer_conversation,
):
    conversation_id = customer_conversation.id

    message = type(
        "Message",
        (),
        {
            "role": "customer",
            "content": "I need a business licence.",
            "id": uuid4(),
            "created_at": __import__("datetime").datetime.now(__import__("datetime").UTC),
            "message_metadata": {},
        },
    )()

    with patch.object(
        conversation_service.redis_repository,
        "append_message",
        new_callable=AsyncMock,
        side_effect=ConnectionError("Redis unavailable"),
    ):
        await conversation_service._cache_message(
            conversation_id,
            message,
        )


@pytest.mark.asyncio
async def test_redis_disabled_uses_postgres(
    conversation_service,
    customer_conversation,
):
    conversation_service.redis_repository = None

    memory = await conversation_service._get_or_hydrate_memory(customer_conversation)

    assert memory is None

    history = await conversation_service.message_repository.get_history(
        customer_conversation.id,
        limit=20,
    )

    assert isinstance(history, list)


@pytest.mark.asyncio
async def test_stale_redis_memory_is_rebuilt(
    conversation_service,
    customer_conversation,
):
    conversation = customer_conversation

    stale_memory = ConversationMemory(
        conversation_id=conversation.id,
        status="completed",
        current_stage="old_stage",
    )

    with patch.object(
        conversation_service.redis_repository,
        "get_memory",
        new_callable=AsyncMock,
        return_value=stale_memory,
    ):
        memory = await conversation_service._get_or_hydrate_memory(conversation)

    assert memory is not None
    assert memory.status == conversation.status
    assert memory.current_stage == conversation.current_stage


@pytest.fixture
async def redis_repository():
    await redis_client.connect()

    repository = RedisConversationRepository(redis_client.get_client())

    conversation_ids = []

    yield repository, conversation_ids

    for conversation_id in conversation_ids:
        await repository.delete_memory(conversation_id)

    await redis_client.close()


def track_conversation(conversation_ids):
    conversation_id = uuid4()
    conversation_ids.append(conversation_id)
    return conversation_id


@pytest.mark.asyncio
async def test_create_and_retrieve_memory(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    memory = await repository.create_memory(conversation_id)

    assert memory.conversation_id == conversation_id
    assert memory.status == "active"
    assert memory.current_stage == "initial"
    assert len(memory.missing_topics) == 6
    assert memory.completion_percentage == 0

    saved = await repository.get_memory(conversation_id)

    assert saved is not None
    assert saved.conversation_id == conversation_id


@pytest.mark.asyncio
async def test_append_message(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    message = MemoryMessage(
        role="customer",
        content="I want to start a consultancy in Dubai.",
    )

    memory = await repository.append_message(
        conversation_id,
        message,
    )

    assert memory.message_count == 1
    assert memory.messages[0].content == message.content


@pytest.mark.asyncio
async def test_message_history_is_trimmed(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    repository.history_limit = 3

    await repository.create_memory(conversation_id)

    for index in range(5):
        await repository.append_message(
            conversation_id,
            MemoryMessage(
                role="customer",
                content=f"Message {index}",
            ),
        )

    memory = await repository.get_memory(conversation_id)

    assert memory is not None
    assert memory.message_count == 3

    assert [message.content for message in memory.messages] == [
        "Message 2",
        "Message 3",
        "Message 4",
    ]


@pytest.mark.asyncio
async def test_update_qualification(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    qualification = MemoryQualification(
        topic="business_activity",
        value="consultancy",
        status="provided",
        confidence_score=0.95,
    )

    memory = await repository.update_qualification(
        conversation_id,
        qualification,
    )

    assert len(memory.qualifications) == 1
    assert memory.completion_percentage == pytest.approx(
        100 / 6,
        abs=0.01,
    )

    assert "business_activity" in memory.completed_topics
    assert len(memory.missing_topics) == 5


@pytest.mark.asyncio
async def test_duplicate_qualification_is_updated(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    await repository.update_qualification(
        conversation_id,
        MemoryQualification(
            topic="business_activity",
            value="consultancy",
            status="provided",
        ),
    )

    await repository.update_qualification(
        conversation_id,
        MemoryQualification(
            topic="business_activity",
            value="software consultancy",
            status="confirmed",
        ),
    )

    memory = await repository.get_memory(conversation_id)

    assert memory is not None
    assert len(memory.qualifications) == 1
    assert memory.qualifications[0].value == "software consultancy"
    assert memory.qualifications[0].status == "confirmed"


@pytest.mark.asyncio
async def test_update_stage_and_status(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    await repository.update_stage(
        conversation_id,
        "consultation_accepted",
    )

    await repository.update_status(
        conversation_id,
        "handed_off",
    )

    memory = await repository.get_memory(conversation_id)

    assert memory is not None
    assert memory.current_stage == "consultation_accepted"
    assert memory.status == "handed_off"


@pytest.mark.asyncio
async def test_missing_memory_returns_none(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    memory = await repository.get_memory(conversation_id)

    assert memory is None


@pytest.mark.asyncio
async def test_mutation_of_missing_memory_raises(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    with pytest.raises(ValueError, match="Conversation memory not found"):
        await repository.append_message(
            conversation_id,
            MemoryMessage(
                role="customer",
                content="Hello",
            ),
        )


@pytest.mark.asyncio
async def test_ttl_is_set_on_creation(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    ttl = await repository.redis.ttl(repository._get_key(conversation_id))

    assert ttl > 0
    assert ttl <= repository.ttl_seconds


@pytest.mark.asyncio
async def test_ttl_is_refreshed_after_update(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    repository.ttl_seconds = 120

    await repository.create_memory(conversation_id)

    await repository.redis.expire(
        repository._get_key(conversation_id),
        10,
    )

    await repository.append_message(
        conversation_id,
        MemoryMessage(
            role="customer",
            content="I need a business licence.",
        ),
    )

    ttl = await repository.redis.ttl(repository._get_key(conversation_id))

    assert ttl > 10


@pytest.mark.asyncio
async def test_memory_expires(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    repository.ttl_seconds = 1

    await repository.create_memory(conversation_id)

    await asyncio.sleep(1.2)

    memory = await repository.get_memory(conversation_id)

    assert memory is None


@pytest.mark.asyncio
async def test_concurrent_message_updates(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    messages = [
        MemoryMessage(
            role="customer",
            content=f"Concurrent message {index}",
        )
        for index in range(5)
    ]

    await asyncio.gather(
        *[
            repository.append_message(
                conversation_id,
                message,
            )
            for message in messages
        ]
    )

    memory = await repository.get_memory(conversation_id)

    assert memory is not None
    assert memory.message_count == 5

    saved_contents = {message.content for message in memory.messages}

    expected_contents = {message.content for message in messages}

    assert saved_contents == expected_contents


@pytest.mark.asyncio
async def test_delete_memory(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(conversation_id)

    deleted = await repository.delete_memory(conversation_id)

    assert deleted is True
    assert await repository.get_memory(conversation_id) is None


@pytest.mark.asyncio
async def test_create_memory_does_not_overwrite_existing(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    await repository.create_memory(
        conversation_id,
        current_stage="initial",
    )

    await repository.update_stage(
        conversation_id,
        "qualification",
    )

    returned_memory = await repository.create_memory(
        conversation_id,
        current_stage="initial",
    )

    assert returned_memory.current_stage == "qualification"

@pytest.mark.asyncio
async def test_save_memory_if_absent_creates_memory(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    memory = ConversationMemory(
        conversation_id=conversation_id,
        status="active",
        current_stage="initial",
    )

    created = await repository.save_memory_if_absent(memory)

    assert created is True

    saved = await repository.get_memory(conversation_id)

    assert saved is not None
    assert saved.conversation_id == conversation_id


@pytest.mark.asyncio
async def test_save_memory_if_absent_does_not_overwrite_existing(redis_repository):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    original = ConversationMemory(
        conversation_id=conversation_id,
        status="active",
        current_stage="qualification",
    )

    stale = ConversationMemory(
        conversation_id=conversation_id,
        status="active",
        current_stage="initial",
    )

    await repository.save_memory_if_absent(original)

    created = await repository.save_memory_if_absent(stale)

    assert created is False

    saved = await repository.get_memory(conversation_id)

    assert saved is not None
    assert saved.current_stage == "qualification"

@pytest.mark.asyncio
async def test_replace_memory_if_unchanged_preserves_concurrent_update(
    redis_repository,
):
    repository, ids = redis_repository
    conversation_id = track_conversation(ids)

    original = ConversationMemory(
        conversation_id=conversation_id,
        status="active",
        current_stage="initial",
    )

    await repository.save_memory_if_absent(original)

    # Simulate another request updating Redis.
    newer = original.model_copy(
        update={"current_stage": "consultation"}
    )

    await repository.save_memory(newer)

    stale_replacement = original.model_copy(
        update={"current_stage": "qualification"}
    )

    replaced = await repository.replace_memory_if_unchanged(
        conversation_id=conversation_id,
        expected_memory=original,
        replacement_memory=stale_replacement,
    )

    assert replaced is False

    saved = await repository.get_memory(conversation_id)

    assert saved is not None
    assert saved.current_stage == "consultation"