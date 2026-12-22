
import json

import pytest

from sales_assistant.infrastructure.llm.schemas import LLMResponse

from sales_assistant.modules.query_understanding.schemas import (
    QueryUnderstandingRequest,
    QueryUnderstandingResponse,
)

from sales_assistant.modules.query_understanding.service import (
    QueryUnderstandingService,
)


class MockLLMProvider:

    async def generate(self, request):

        response = {
            "original_query": "I want to start a mainland company in Dubai. What documents do I need?",
            "intent": "document_requirements",
            "entities": {
                "jurisdiction": "mainland",
                "location": "Dubai",
                "business_activity": None,
                "license_type": None,
                "other_entities": [],
            },
            "keywords": [
                "Dubai mainland",
                "company formation",
                "required documents",
                "business setup",
            ],
            "expanded_queries": [
                "Documents required for Dubai mainland company formation",
                "Dubai mainland business setup documentation",
            ],
            "needs_clarification": False,
            "clarification_question": None,
        }

        return LLMResponse(
            content=json.dumps(response),
            provider="mock",
            model="mock-model",
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_query_understanding_service():

    service = QueryUnderstandingService(
        provider=MockLLMProvider()
    )

    request = QueryUnderstandingRequest(
        query=(
            "I want to start a mainland company in Dubai. "
            "What documents do I need?"
        )
    )

    result = await service.understand(request)

    assert result.intent == "document_requirements"

    assert result.entities.jurisdiction == "mainland"

    assert "company formation" in result.keywords

    assert len(result.expanded_queries) >= 1

    assert result.needs_clarification is False


def test_clarification_validation():

    with pytest.raises(ValueError):

        QueryUnderstandingResponse(
            original_query="I want to start a business.",
            intent="business_setup",
            entities={
                "jurisdiction": "unspecified"
            },
            keywords=["business setup"],
            expanded_queries=["Starting a business"],
            needs_clarification=True,
            clarification_question=None,
        )


def test_query_request_validation():

    with pytest.raises(ValueError):

        QueryUnderstandingRequest(query="ab")
