
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import WatchError

from sales_assistant.core.config import settings
from sales_assistant.modules.conversation.memory_schemas import (
    ConversationMemory,
    MemoryMessage,
    MemoryQualification,
    MemoryQualificationTopic,
)

logger = logging.getLogger(__name__)


QUALIFICATION_TOPICS: tuple[MemoryQualificationTopic, ...] = (
    "budget",
    "business_activity",
    "license_requirement",
    "jurisdiction",
    "incorporation_location",
    "expected_start_timeline",
)


class RedisConversationRepository:
    """
    Stores and retrieves short-term conversation memory in Redis.

    PostgreSQL remains the permanent source of truth.
    Redis provides fast access to recent conversation state.
    """

    def __init__(self, redis: Redis) -> None:
        self.redis = redis
        self.ttl_seconds = settings.redis_conversation_ttl_seconds
        self.history_limit = settings.redis_history_limit
        self.key_prefix = "conversation:memory"

    def _get_key(self, conversation_id: UUID) -> str:
        return f"{self.key_prefix}:{conversation_id}"

    @staticmethod
    def _recalculate_topics(
        memory: ConversationMemory,
    ) -> None:
        """
        Recalculate missing topics, completed topics and progress.
        """

        qualification_map = {
            item.topic: item
            for item in memory.qualifications
        }

        completed_topics = []
        missing_topics = []

        for topic in QUALIFICATION_TOPICS:
            qualification = qualification_map.get(topic)

            if (
                qualification is not None
                and qualification.status in ("provided", "confirmed")
            ):
                completed_topics.append(topic)
            else:
                missing_topics.append(topic)

        memory.completed_topics = completed_topics
        memory.missing_topics = missing_topics

        memory.completion_percentage = round(
            len(completed_topics) / len(QUALIFICATION_TOPICS) * 100,
            2,
        )

    async def create_memory(
        self,
        conversation_id: UUID,
        current_stage: str = "initial",
        status: str = "active",
    ) -> ConversationMemory:
        """
        Initialise and cache a new conversation.
        """

        memory = ConversationMemory(
            conversation_id=conversation_id,
            current_stage=current_stage,
            status=status,
        )

        self._recalculate_topics(memory)

        await self.save_memory(memory)

        return memory

    async def save_memory(
        self,
        memory: ConversationMemory,
    ) -> None:
        """
        Save the complete conversation memory and refresh its TTL.
        """

        memory.trim_history(self.history_limit)
        memory.refresh_activity()

        self._recalculate_topics(memory)

        key = self._get_key(memory.conversation_id)

        await self.redis.set(
            key,
            memory.model_dump_json(),
            ex=self.ttl_seconds,
        )

        logger.debug(
            "Conversation memory saved. conversation_id=%s",
            memory.conversation_id,
        )

    async def get_memory(
        self,
        conversation_id: UUID,
    ) -> ConversationMemory | None:
        """
        Retrieve cached conversation memory.

        Returns None when the conversation is not cached.
        """

        key = self._get_key(conversation_id)

        raw_memory = await self.redis.get(key)

        if raw_memory is None:
            return None

        return ConversationMemory.model_validate_json(raw_memory)

    async def _mutate_memory(
        self,
        conversation_id: UUID,
        update: Callable[[ConversationMemory], None],
        max_retries: int = 5,
    ) -> ConversationMemory:
        """
        Atomically update cached memory using Redis WATCH/MULTI.

        Prevents concurrent message or qualification updates
        from silently overwriting one another.
        """

        key = self._get_key(conversation_id)

        for attempt in range(max_retries):

            async with self.redis.pipeline(
                transaction=True
            ) as pipeline:

                try:
                    await pipeline.watch(key)

                    raw_memory = await pipeline.get(key)

                    if raw_memory is None:
                        raise ValueError(
                            f"Conversation memory not found: "
                            f"{conversation_id}"
                        )

                    memory = ConversationMemory.model_validate_json(
                        raw_memory
                    )

                    update(memory)

                    memory.refresh_activity()
                    memory.trim_history(self.history_limit)

                    self._recalculate_topics(memory)

                    pipeline.multi()

                    pipeline.set(
                        key,
                        memory.model_dump_json(),
                        ex=self.ttl_seconds,
                    )

                    await pipeline.execute()

                    return memory

                except WatchError:

                    if attempt == max_retries - 1:
                        logger.exception(
                            "Redis conversation update failed after retries. "
                            "conversation_id=%s",
                            conversation_id,
                        )
                        raise

                    logger.debug(
                        "Concurrent Redis update detected. Retrying %s/%s.",
                        attempt + 1,
                        max_retries,
                    )

        raise RuntimeError(
            "Unable to update conversation memory."
        )

    async def append_message(
        self,
        conversation_id: UUID,
        message: MemoryMessage,
    ) -> ConversationMemory:
        """
        Append a message and retain only the latest N messages.
        """

        def update(memory: ConversationMemory) -> None:
            memory.messages.append(message)

        return await self._mutate_memory(
            conversation_id=conversation_id,
            update=update,
        )

    async def update_qualification(
        self,
        conversation_id: UUID,
        qualification: MemoryQualification,
    ) -> ConversationMemory:

        def update(memory: ConversationMemory) -> None:
            for index, existing in enumerate(memory.qualifications):

                if existing.topic != qualification.topic:
                    continue

                if (
                    existing.status == "confirmed"
                    and qualification.status != "confirmed"
                ):
                    return

                memory.qualifications[index] = qualification.model_copy(
                    update={"updated_at": datetime.now(UTC)}
                )
                return

            memory.qualifications.append(qualification)

        return await self._mutate_memory(
            conversation_id=conversation_id,
            update=update,
        )

    async def update_stage(
        self,
        conversation_id: UUID,
        current_stage: str,
    ) -> ConversationMemory:
        """
        Update the current conversation stage.
        """

        def update(memory: ConversationMemory) -> None:
            memory.current_stage = current_stage

        return await self._mutate_memory(
            conversation_id=conversation_id,
            update=update,
        )

    async def update_status(
        self,
        conversation_id: UUID,
        status: str,
    ) -> ConversationMemory:
        """
        Update the conversation status.
        """

        def update(memory: ConversationMemory) -> None:
            memory.status = status

        return await self._mutate_memory(
            conversation_id=conversation_id,
            update=update,
        )

    async def refresh_ttl(
        self,
        conversation_id: UUID,
    ) -> bool:
        """
        Refresh cache expiry without changing conversation contents.
        """

        key = self._get_key(conversation_id)

        return bool(
            await self.redis.expire(
                key,
                self.ttl_seconds,
            )
        )

    async def delete_memory(
        self,
        conversation_id: UUID,
    ) -> bool:
        """
        Delete cached memory.

        This does not delete the permanent PostgreSQL conversation.
        """

        key = self._get_key(conversation_id)

        deleted = await self.redis.delete(key)

        return bool(deleted)
