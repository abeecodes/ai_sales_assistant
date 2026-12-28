import json

import pytest

from sales_assistant.infrastructure.llm.schemas import LLMResponse
from sales_assistant.modules.conversation.qualification_extractor import (
    QualificationExtractor,
)


class MockLLMProvider:
    provider_name = "mock"

    def __init__(self, response: str):
        self.response = response
        self.last_request = None

    async def generate(self, request):
        self.last_request = request

        return LLMResponse(
            content=self.response,
            provider="mock",
            model="test-model",
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_extract_qualification():
    provider = MockLLMProvider(
        """
        {
            "qualifications": [
                {
                    "topic": "budget",
                    "value": "AED 50000",
                    "status": "provided",
                    "confidence_score": 0.98
                },
                {
                    "topic": "jurisdiction",
                    "value": "mainland",
                    "status": "provided",
                    "confidence_score": 0.99
                }
            ]
        }
        """
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(latest_message="My budget is AED 50000 and I prefer mainland.")

    assert len(result) == 2

    assert result[0].topic == "budget"
    assert result[0].value == "AED 50000"

    assert result[1].topic == "jurisdiction"
    assert result[1].value == "mainland"


@pytest.mark.asyncio
async def test_extract_no_qualifications():
    provider = MockLLMProvider('{"qualifications": []}')

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(latest_message="Tell me about setting up a business in Dubai.")

    assert result == []


@pytest.mark.asyncio
async def test_extract_unclear_qualification():
    provider = MockLLMProvider(
        """
        {
            "qualifications": [
                {
                    "topic": "budget",
                    "value": "Not decided yet",
                    "status": "unclear",
                    "confidence_score": 0.45
                }
            ]
        }
        """
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(latest_message="I haven't decided my budget yet.")

    assert len(result) == 1
    assert result[0].topic == "budget"
    assert result[0].status == "unclear"


@pytest.mark.asyncio
async def test_extract_with_conversation_history():
    provider = MockLLMProvider('{"qualifications": []}')

    extractor = QualificationExtractor(provider=provider)

    from sales_assistant.infrastructure.llm.schemas import ChatMessage

    history = [
        ChatMessage(
            role="user",
            content="I want to start an e-commerce business.",
        ),
        ChatMessage(
            role="assistant",
            content="Where would you like to establish it?",
        ),
    ]

    await extractor.extract(
        latest_message="In Dubai mainland.",
        history=history,
    )

    assert provider.last_request is not None
    assert len(provider.last_request.messages) == 4


@pytest.mark.asyncio
async def test_extract_invalid_json():
    provider = MockLLMProvider("This is not valid JSON.")

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="invalid JSON"):
        await extractor.extract(latest_message="My budget is AED 50000.")


@pytest.mark.asyncio
async def test_extract_invalid_topic():
    provider = MockLLMProvider(
        """
        {
            "qualifications": [
                {
                    "topic": "unknown_topic",
                    "value": "Some value",
                    "status": "provided",
                    "confidence_score": 0.9
                }
            ]
        }
        """
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="Invalid qualification"):
        await extractor.extract(latest_message="Some information.")


@pytest.mark.asyncio
async def test_extract_rejects_empty_message():
    provider = MockLLMProvider('{"qualifications": []}')

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty"):
        await extractor.extract("   ")


@pytest.mark.asyncio
async def test_extract_rejects_empty_qualification_value():
    provider = MockLLMProvider(
        response=json.dumps(
            {
                "qualifications": [
                    {
                        "topic": "budget",
                        "value": "",
                        "status": "provided",
                        "confidence_score": 0.95,
                    }
                ]
            }
        )
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty"):
        await extractor.extract("My budget is unknown.")


@pytest.mark.asyncio
async def test_extract_rejects_null_qualification_value():
    provider = MockLLMProvider(
        response=json.dumps(
            {
                "qualifications": [
                    {
                        "topic": "budget",
                        "value": None,
                        "status": "provided",
                        "confidence_score": 0.95,
                    }
                ]
            }
        )
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty"):
        await extractor.extract("I have a budget.")


@pytest.mark.asyncio
async def test_extract_rejects_duplicate_topics():
    provider = MockLLMProvider(
        response=json.dumps(
            {
                "qualifications": [
                    {
                        "topic": "budget",
                        "value": "AED 30000",
                        "status": "provided",
                        "confidence_score": 0.95,
                    },
                    {
                        "topic": "budget",
                        "value": "AED 50000",
                        "status": "provided",
                        "confidence_score": 0.90,
                    },
                ]
            }
        )
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="Duplicate qualification topic"):
        await extractor.extract("My budget is AED 30000 or AED 50000.")


@pytest.mark.asyncio
async def test_extract_rejects_invalid_confidence_score():
    provider = MockLLMProvider(
        response=json.dumps(
            {
                "qualifications": [
                    {
                        "topic": "budget",
                        "value": "AED 30000",
                        "status": "provided",
                        "confidence_score": 1.5,
                    }
                ]
            }
        )
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="Invalid qualification"):
        await extractor.extract("My budget is AED 30000.")


@pytest.mark.asyncio
async def test_extract_identifies_explicit_correction():
    provider = MockLLMProvider(
        response=json.dumps(
            {
                "qualifications": [
                    {
                        "topic": "budget",
                        "value": "AED 50000",
                        "status": "provided",
                        "confidence_score": 0.95,
                        "is_correction": True,
                    }
                ]
            }
        )
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract("Actually, change my budget to AED 50000.")

    assert len(result) == 1
    assert result[0].is_correction is True
    assert result[0].value == "AED 50000"
