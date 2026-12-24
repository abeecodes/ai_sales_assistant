
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.conversation import (
    ConversationMessage,
)


class MessageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        message_metadata: dict[str, Any] | None = None,
    ) -> ConversationMessage:
        message = ConversationMessage(
            conversation_id=conversation_id,
            role=role,
            content=content,
            message_metadata=message_metadata or {},
        )

        self.session.add(message)
        await self.session.flush()

        return message

    async def get_by_id(
        self,
        message_id: UUID,
    ) -> ConversationMessage | None:
        result = await self.session.execute(
            select(ConversationMessage).where(
                ConversationMessage.id == message_id
            )
        )
        return result.scalar_one_or_none()

    async def get_history(
        self,
        conversation_id: UUID,
        limit: int | None = None,
    ) -> list[ConversationMessage]:
        statement = (
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id
            )
            .order_by(ConversationMessage.created_at.asc())
        )

        if limit is not None:
            # Select the most recent messages, then return them
            # in chronological order.
            statement = (
                select(ConversationMessage)
                .where(
                    ConversationMessage.conversation_id == conversation_id
                )
                .order_by(ConversationMessage.created_at.desc())
                .limit(limit)
            )

            result = await self.session.execute(statement)
            messages = list(result.scalars().all())
            return list(reversed(messages))

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_latest(
        self,
        conversation_id: UUID,
    ) -> ConversationMessage | None:
        result = await self.session.execute(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id
            )
            .order_by(ConversationMessage.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def count(
        self,
        conversation_id: UUID,
    ) -> int:
        from sqlalchemy import func

        result = await self.session.execute(
            select(func.count(ConversationMessage.id)).where(
                ConversationMessage.conversation_id == conversation_id
            )
        )
        return result.scalar_one()
