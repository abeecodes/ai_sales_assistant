
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sales_assistant.infrastructure.llm import groq_provider
from sales_assistant.infrastructure.llm.groq_provider import (
    GroqProvider,
)
from sales_assistant.infrastructure.llm.schemas import (
    ChatMessage,
    LLMRequest,
)
from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
)


@pytest.fixture
def mock_groq_client(monkeypatch):

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock()
            )
        ),
        close=AsyncMock(),
    )

    monkeypatch.setattr(
        groq_provider.settings,
        "groq_api_key",
        "test-api-key",
    )

    monkeypatch.setattr(
        groq_provider.settings,
        "llm_model",
        "test-model",
    )

    monkeypatch.setattr(
        groq_provider,
        "AsyncGroq",
        lambda **kwargs: client,
    )

    return client


@pytest.mark.asyncio
async def test_groq_provider_generates_response(mock_groq_client):

    mock_groq_client.chat.completions.create.return_value = (
        SimpleNamespace(
            id="request-123",
            model="test-model",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Hello from the AI assistant."
                    ),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=8,
                total_tokens=18,
            ),
        )
    )

    provider = GroqProvider()

    request = LLMRequest(
        messages=[
            ChatMessage(
                role="user",
                content="Hello",
            )
        ]
    )

    response = await provider.generate(request)

    assert response.content == "Hello from the AI assistant."
    assert response.provider == "groq"
    assert response.model == "test-model"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 8
    assert response.total_tokens == 18

    mock_groq_client.chat.completions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_groq_provider_handles_api_failure(mock_groq_client):

    mock_groq_client.chat.completions.create.side_effect = (
        RuntimeError("API unavailable")
    )

    provider = GroqProvider()

    request = LLMRequest(
        messages=[
            ChatMessage(
                role="user",
                content="Hello",
            )
        ]
    )

    with pytest.raises(LLMGenerationError):
        await provider.generate(request)


def test_groq_provider_requires_api_key(monkeypatch):

    monkeypatch.setattr(
        groq_provider.settings,
        "groq_api_key",
        None,
    )

    with pytest.raises(LLMConfigurationError):
        GroqProvider()


@pytest.mark.asyncio
async def test_groq_provider_closes_client(mock_groq_client):

    provider = GroqProvider()

    await provider.close()

    mock_groq_client.close.assert_awaited_once()
