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

@pytest.mark.asyncio
async def test_extract_partial_business_activity():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "business_activity",
                    "value": "E-commerce",
                    "status": "provided",
                    "confidence_score": 0.90,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="I want to start an e-commerce business."
    )

    assert len(result) == 1
    assert result[0].topic == "business_activity"
    assert result[0].value == "E-commerce"


@pytest.mark.asyncio
async def test_extract_uncertain_jurisdiction():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "jurisdiction",
                    "value": "Possibly free zone",
                    "status": "unclear",
                    "confidence_score": 0.55,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="Maybe a free zone, but I'm not sure."
    )

    assert len(result) == 1
    assert result[0].topic == "jurisdiction"
    assert result[0].status == "unclear"


@pytest.mark.asyncio
async def test_extract_does_not_invent_qualification():
    provider = MockLLMProvider('{"qualifications": []}')

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="I haven't decided yet."
    )

    assert result == []


@pytest.mark.asyncio
async def test_extract_multiple_qualifications_from_one_message():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "business_activity",
                    "value": "E-commerce",
                    "status": "provided",
                    "confidence_score": 0.95,
                },
                {
                    "topic": "jurisdiction",
                    "value": "Free zone",
                    "status": "provided",
                    "confidence_score": 0.90,
                },
                {
                    "topic": "incorporation_location",
                    "value": "IFZA",
                    "status": "provided",
                    "confidence_score": 0.95,
                },
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message=(
            "I want an e-commerce business in a free zone, "
            "preferably IFZA."
        )
    )

    assert len(result) == 3
    assert {item.topic for item in result} == {
        "business_activity",
        "jurisdiction",
        "incorporation_location",
    }
@pytest.mark.asyncio
async def test_extract_partial_business_activity():
    provider = MockLLMProvider(json.dumps({
        "qualifications": [
            {
                "topic": "business_activity",
                "value": "E-commerce",
                "status": "provided",
                "confidence_score": 0.90,
            }
        ]
    }))

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="I want to start an e-commerce business."
    )

    assert len(result) == 1
    assert result[0].topic == "business_activity"
    assert result[0].value == "E-commerce"
    assert result[0].status == "provided"
@pytest.mark.asyncio
async def test_extract_uncertain_jurisdiction():
    provider = MockLLMProvider(json.dumps({
        "qualifications": [
            {
                "topic": "jurisdiction",
                "value": "Possibly free zone",
                "status": "unclear",
                "confidence_score": 0.55,
            }
        ]
    }))

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="Maybe a free zone, but I'm not sure."
    )

    assert len(result) == 1
    assert result[0].topic == "jurisdiction"
    assert result[0].status == "unclear"

@pytest.mark.asyncio
async def test_extracts_jurisdiction_from_short_follow_up():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "jurisdiction",
                    "value": "Dubai mainland",
                    "status": "provided",
                    "confidence_score": 0.95,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    from sales_assistant.infrastructure.llm.schemas import ChatMessage

    history = [
        ChatMessage(
            role="assistant",
            content="Are you considering mainland or free zone?",
        )
    ]

    result = await extractor.extract(
        latest_message="Mainland.",
        history=history,
    )

    assert len(result) == 1
    assert result[0].topic == "jurisdiction"
    assert result[0].value == "Dubai mainland"
    assert result[0].status == "provided"


@pytest.mark.asyncio
async def test_extracts_budget_from_short_follow_up():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "budget",
                    "value": "AED 50000",
                    "status": "provided",
                    "confidence_score": 0.95,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    from sales_assistant.infrastructure.llm.schemas import ChatMessage

    history = [
        ChatMessage(
            role="assistant",
            content="What is your approximate setup budget?",
        )
    ]

    result = await extractor.extract(
        latest_message="Around 50,000 dirhams.",
        history=history,
    )

    assert len(result) == 1
    assert result[0].topic == "budget"
    assert result[0].value == "AED 50000"


@pytest.mark.asyncio
async def test_extracts_expected_start_timeline():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "expected_start_timeline",
                    "value": "Within 2 months",
                    "status": "provided",
                    "confidence_score": 0.95,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="I want to start within the next two months."
    )

    assert len(result) == 1
    assert result[0].topic == "expected_start_timeline"
    assert result[0].value == "Within 2 months"


@pytest.mark.asyncio
async def test_extracts_license_requirement():
    provider = MockLLMProvider(
        json.dumps({
            "qualifications": [
                {
                    "topic": "license_requirement",
                    "value": "Commercial licence",
                    "status": "provided",
                    "confidence_score": 0.92,
                }
            ]
        })
    )

    extractor = QualificationExtractor(provider=provider)

    result = await extractor.extract(
        latest_message="I need a commercial licence."
    )

    assert len(result) == 1
    assert result[0].topic == "license_requirement"
    assert result[0].value == "Commercial licence"
