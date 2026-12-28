
from uuid import uuid4

import pytest

from sales_assistant.infrastructure.cache.redis_client import redis_client
from sales_assistant.infrastructure.cache.redis_conversation_repository import (
    RedisConversationRepository,
)
from sales_assistant.modules.conversation.memory_schemas import (
    MemoryMessage,
    MemoryQualification,
)


@pytest.mark.asyncio
async def test_redis_conversation_repository():

    await redis_client.connect()

    repository = RedisConversationRepository(
        redis_client.get_client()
    )

    conversation_id = uuid4()

    try:
        # 1. Create memory
        memory = await repository.create_memory(
            conversation_id=conversation_id,
        )

        assert memory.conversation_id == conversation_id
        assert len(memory.missing_topics) == 6

        # 2. Append customer message
        await repository.append_message(
            conversation_id,
            MemoryMessage(
                role="customer",
                content="I want to start a consultancy in Dubai.",
            ),
        )

        # 3. Update qualification
        await repository.update_qualification(
            conversation_id,
            MemoryQualification(
                topic="business_activity",
                value="consultancy",
                status="provided",
                confidence_score=0.95,
            ),
        )

        # 4. Retrieve memory
        saved_memory = await repository.get_memory(
            conversation_id
        )

        assert saved_memory is not None
        assert len(saved_memory.messages) == 1
        assert saved_memory.messages[0].role == "customer"

        assert saved_memory.completion_percentage == pytest.approx(
            100 / 6,
            abs=0.01,
        )

        assert "business_activity" in saved_memory.completed_topics
        assert len(saved_memory.missing_topics) == 5

        # 5. Check TTL
        ttl = await redis_client.get_client().ttl(
            repository._get_key(conversation_id)
        )

        assert ttl > 0

        # 6. Delete cached memory
        deleted = await repository.delete_memory(
            conversation_id
        )

        assert deleted is True

        assert await repository.get_memory(
            conversation_id
        ) is None

    finally:
        await repository.delete_memory(conversation_id)
        await redis_client.close()
