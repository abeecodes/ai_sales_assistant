from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
)


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        channel: str = "web",
        current_stage: str = "initial",
        metadata_json: dict[str, Any] | None = None,
    ) -> Conversation:
        conversation = Conversation(
            channel=channel,
            current_stage=current_stage,
            metadata_json=metadata_json or {},
        )

        self.session.add(conversation)
        await self.session.flush()

        return conversation

    async def get_by_id(
        self,
        conversation_id: UUID,
    ) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        return result.scalar_one_or_none()

    async def get_active(
        self,
        conversation_id: UUID,
    ) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.status == "active",
            )
        )
        return result.scalar_one_or_none()

    async def list_recent(
        self,
        limit: int = 20,
    ) -> list[Conversation]:
        result = await self.session.execute(
            select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def update_status(
        self,
        conversation_id: UUID,
        status: str,
    ) -> Conversation | None:
        conversation = await self.get_by_id(conversation_id)

        if conversation is None:
            return None

        conversation.status = status

        if status in {"completed", "handed_off", "archived"}:
            conversation.ended_at = datetime.now(UTC)
        elif status == "active":
            conversation.ended_at = None

        await self.session.flush()
        return conversation

    async def update_stage(
        self,
        conversation_id: UUID,
        stage: str,
    ) -> Conversation | None:
        conversation = await self.get_by_id(conversation_id)

        if conversation is None:
            return None

        conversation.current_stage = stage

        await self.session.flush()
        return conversation

    async def update_metadata(
        self,
        conversation_id: UUID,
        metadata_json: dict[str, Any],
    ) -> Conversation | None:
        conversation = await self.get_by_id(conversation_id)

        if conversation is None:
            return None

        # Replace the JSONB object with a fresh dictionary so SQLAlchemy
        # detects the change reliably.
        conversation.metadata_json = dict(metadata_json)

        await self.session.flush()
        return conversation

    async def touch(
        self,
        conversation_id: UUID,
    ) -> Conversation | None:
        conversation = await self.get_by_id(conversation_id)

        if conversation is None:
            return None

        conversation.last_message_at = datetime.now(UTC)

        await self.session.flush()
        return conversation
