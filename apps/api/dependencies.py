
from collections.abc import AsyncGenerator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.session import get_db_session
from sales_assistant.modules.conversation.service import ConversationService


async def get_conversation_service(
    session: AsyncSession = Depends(get_db_session),
) -> AsyncGenerator[ConversationService, None]:
    """
    Provide a conversation service for one API request.

    The service owns the LLM providers it creates and closes them
    when the request finishes.
    """

    service = ConversationService(session=session)

    try:
        yield service
    finally:
        await service.close()
