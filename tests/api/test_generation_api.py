
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from apps.api import main
from sales_assistant.infrastructure.database.session import get_db_session
from sales_assistant.modules.generation.schemas import GenerationResponse


@pytest_asyncio.fixture
async def api_client():
    async def override_get_db_session():
        yield object()

    main.app.dependency_overrides[get_db_session] = (
        override_get_db_session
    )

    transport = ASGITransport(app=main.app)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        yield client

    main.app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_endpoint(api_client):
    response = await api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_chat_endpoint_success(api_client, monkeypatch):

    mock_response = GenerationResponse(
        query="How do I register a company in Dubai?",
        answer="You can register a company in Dubai through the appropriate jurisdiction.",
        retrieval_chunks=5,
        context_blocks=3,
    )

    mock_service = AsyncMock()
    mock_service.generate.return_value = mock_response
    mock_service.close = AsyncMock()

    class MockGenerationService:
        def __init__(self, session):
            self.session = session

        async def generate(self, request):
            return await mock_service.generate(request)

        async def close(self):
            await mock_service.close()

    monkeypatch.setattr(
        main,
        "GenerationService",
        MockGenerationService,
    )

    response = await api_client.post(
        "/api/chat",
        json={
            "query": "How do I register a company in Dubai?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "How do I register a company in Dubai?"
    assert data["answer"] == mock_response.answer
    assert data["retrieval_chunks"] == 5
    assert data["context_blocks"] == 3

    mock_service.generate.assert_awaited_once()
    mock_service.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_empty_query(api_client):

    response = await api_client.post(
        "/api/chat",
        json={
            "query": ""
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_invalid_retrieval_mode(api_client):

    response = await api_client.post(
        "/api/chat",
        json={
            "query": "How do I register a company?",
            "retrieval_mode": "invalid",
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_invalid_top_k(api_client):

    response = await api_client.post(
        "/api/chat",
        json={
            "query": "How do I register a company?",
            "top_k": 0,
        },
    )

    assert response.status_code == 422
