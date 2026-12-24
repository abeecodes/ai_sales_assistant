
import logging
from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError

from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderError,
)

from sales_assistant.modules.conversation.schemas import (
    ConversationCreateRequest,
    ConversationHistoryResponse,
    ConversationMessageRequest,
    ConversationResponse,
    ConversationStateResponse,
)

from sales_assistant.modules.conversation.service import ConversationService

from apps.api.dependencies import get_conversation_service


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/conversations",
    tags=["Conversations"],
)


def handle_api_exception(exc: Exception) -> None:
    """
    Translate internal service exceptions into safe HTTP responses.
    """

    if isinstance(exc, ValueError):
        message = str(exc)

        if "not found" in message.lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=message,
            ) from exc

        if "does not exist or is not active" in message.lower():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This conversation is no longer active.",
            ) from exc

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        ) from exc

    if isinstance(exc, LLMConfigurationError):
        logger.exception("LLM configuration failure")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is currently unavailable.",
        ) from exc

    if isinstance(exc, LLMGenerationError):
        logger.exception("LLM generation failure")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate a response right now.",
        ) from exc

    if isinstance(exc, LLMProviderError):
        logger.exception("LLM provider failure")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI provider encountered an error.",
        ) from exc

    if isinstance(exc, SQLAlchemyError):
        logger.exception("Conversation database operation failed")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation service is temporarily unavailable.",
        ) from exc

    logger.exception("Unexpected conversation API failure")

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected error occurred.",
    ) from exc


@router.post(
    "",
    response_model=ConversationStateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_conversation(
    request: ConversationCreateRequest,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationStateResponse:
    """
    Start a new customer conversation.
    """

    try:
        return await service.start_conversation(request)

    except Exception as exc:
        handle_api_exception(exc)


@router.post(
    "/message",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
)
async def send_message(
    request: ConversationMessageRequest,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    """
    Process a customer message and generate an assistant response.

    If conversation_id is omitted, a new conversation is created.
    """

    try:
        return await service.process_message(request)

    except Exception as exc:
        handle_api_exception(exc)


@router.get(
    "/{conversation_id}",
    response_model=ConversationStateResponse,
)
async def get_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationStateResponse:
    """
    Retrieve the current conversation qualification state.
    """

    from uuid import UUID

    try:
        parsed_id = UUID(conversation_id)
        return await service.get_conversation(parsed_id)

    except ValueError as exc:
        handle_api_exception(exc)

    except Exception as exc:
        handle_api_exception(exc)


@router.get(
    "/{conversation_id}/history",
    response_model=ConversationHistoryResponse,
)
async def get_conversation_history(
    conversation_id: str,
    limit: int | None = None,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationHistoryResponse:
    """
    Retrieve conversation messages and qualification history.
    """

    from uuid import UUID

    if limit is not None and limit < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Limit must be greater than zero.",
        )

    try:
        parsed_id = UUID(conversation_id)

        return await service.get_history(
            conversation_id=parsed_id,
            limit=limit,
        )

    except ValueError as exc:
        handle_api_exception(exc)

    except Exception as exc:
        handle_api_exception(exc)
