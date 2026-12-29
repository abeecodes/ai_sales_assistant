
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from apps.api.dependencies import get_conversation_service
from apps.api.routers import conversation as conversation_router
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderError,
)


@pytest.fixture
def service():
    mock_service = MagicMock()

    mock_service.start_conversation = AsyncMock()
    mock_service.process_message = AsyncMock()
    mock_service.get_conversation = AsyncMock()
    mock_service.get_history = AsyncMock()

    return mock_service


@pytest.fixture
def client(service):
    app = FastAPI()
    app.include_router(conversation_router.router)

    app.dependency_overrides[get_conversation_service] = (
        lambda: service
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# ---------------------------------------------------------
# START CONVERSATION TESTS
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_start_conversation_delegates_to_service(service):
    request = MagicMock()
    expected_response = MagicMock()

    service.start_conversation.return_value = expected_response

    result = await conversation_router.start_conversation(
        request=request,
        service=service,
    )

    assert result is expected_response
    service.start_conversation.assert_awaited_once_with(request)


@pytest.mark.asyncio
async def test_start_conversation_service_error(service):
    request = MagicMock()

    service.start_conversation.side_effect = ValueError(
        "Invalid conversation request."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.start_conversation(
            request=request,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 400


# ---------------------------------------------------------
# SEND MESSAGE TESTS
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_send_message_delegates_to_service(service):
    request = MagicMock()
    expected_response = MagicMock()

    service.process_message.return_value = expected_response

    result = await conversation_router.send_message(
        request=request,
        service=service,
    )

    assert result is expected_response
    service.process_message.assert_awaited_once_with(request)


@pytest.mark.asyncio
async def test_send_message_invalid_conversation(service):
    request = MagicMock()

    service.process_message.side_effect = ValueError(
        "Conversation does not exist or is not active."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.send_message(
            request=request,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 400


@pytest.mark.asyncio
async def test_send_message_llm_configuration_error(service):
    request = MagicMock()

    service.process_message.side_effect = LLMConfigurationError(
        "Invalid LLM configuration."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.send_message(
            request=request,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 503


@pytest.mark.asyncio
async def test_send_message_llm_generation_error(service):
    request = MagicMock()

    service.process_message.side_effect = LLMGenerationError(
        "Generation failed."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.send_message(
            request=request,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 502


@pytest.mark.asyncio
async def test_send_message_llm_provider_error(service):
    request = MagicMock()

    service.process_message.side_effect = LLMProviderError(
        "Provider unavailable."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.send_message(
            request=request,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 502


# ---------------------------------------------------------
# GET CONVERSATION TESTS
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_conversation_success(service):
    conversation_id = uuid4()
    expected_response = MagicMock()

    service.get_conversation.return_value = expected_response

    result = await conversation_router.get_conversation(
        conversation_id=conversation_id,
        service=service,
    )

    assert result is expected_response

    service.get_conversation.assert_awaited_once_with(
        conversation_id
    )


@pytest.mark.asyncio
async def test_get_conversation_not_found(service):
    conversation_id = uuid4()

    service.get_conversation.side_effect = ValueError(
        "Conversation not found."
    )

    with pytest.raises(Exception) as exc_info:
        await conversation_router.get_conversation(
            conversation_id=conversation_id,
            service=service,
        )

    assert getattr(exc_info.value, "status_code", None) == 404


# ---------------------------------------------------------
# CONVERSATION HISTORY TESTS
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_conversation_history_success(service):
    conversation_id = uuid4()
    expected_response = MagicMock()

    service.get_history.return_value = expected_response

    result = await conversation_router.get_conversation_history(
        conversation_id=conversation_id,
        limit=10,
        service=service,
    )

    assert result is expected_response

    service.get_history.assert_awaited_once_with(
        conversation_id=conversation_id,
        limit=10,
    )


@pytest.mark.asyncio
async def test_get_conversation_history_without_limit(service):
    conversation_id = uuid4()
    expected_response = MagicMock()

    service.get_history.return_value = expected_response

    result = await conversation_router.get_conversation_history(
        conversation_id=conversation_id,
        limit=None,
        service=service,
    )

    assert result is expected_response

    service.get_history.assert_awaited_once_with(
        conversation_id=conversation_id,
        limit=None,
    )


# ---------------------------------------------------------
# HTTP INPUT VALIDATION TESTS
# ---------------------------------------------------------


def test_invalid_conversation_uuid_returns_422(client):
    response = client.get(
        "/api/v1/conversations/not-a-valid-uuid"
    )

    assert response.status_code == 422


def test_invalid_history_uuid_returns_422(client):
    response = client.get(
        "/api/v1/conversations/not-a-valid-uuid/history"
    )

    assert response.status_code == 422


def test_history_limit_zero_returns_422(client):
    conversation_id = uuid4()

    response = client.get(
        f"/api/v1/conversations/{conversation_id}/history?limit=0"
    )

    assert response.status_code == 422


def test_history_negative_limit_returns_422(client):
    conversation_id = uuid4()

    response = client.get(
        f"/api/v1/conversations/{conversation_id}/history?limit=-5"
    )

    assert response.status_code == 422
