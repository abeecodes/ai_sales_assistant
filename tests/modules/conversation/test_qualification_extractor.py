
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

    result = await extractor.extract(
        latest_message="My budget is AED 50000 and I prefer mainland."
    )

    assert len(result) == 2

    assert result[0].topic == "budget"
    assert result[0].value == "AED 50000"

    assert result[1].topic == "jurisdiction"
    assert result[1].value == "mainland"


@pytest.mark.asyncio
async def test_extract_no_qualifications():
    provider = MockLLMProvider(
        '{"qualifications": []}'
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="Tell me about setting up a business in Dubai."
    )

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

    result = await extractor.extract(
        latest_message="I haven't decided my budget yet."
    )

    assert len(result) == 1
    assert result[0].topic == "budget"
    assert result[0].status == "unclear"


@pytest.mark.asyncio
async def test_extract_with_conversation_history():
    provider = MockLLMProvider(
        '{"qualifications": []}'
    )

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
    provider = MockLLMProvider(
        "This is not valid JSON."
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="invalid JSON"):
        await extractor.extract(
            latest_message="My budget is AED 50000."
        )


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
        await extractor.extract(
            latest_message="Some information."
        )


@pytest.mark.asyncio
async def test_extract_rejects_empty_message():
    provider = MockLLMProvider(
        '{"qualifications": []}'
    )

    extractor = QualificationExtractor(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty"):
        await extractor.extract("   ")
