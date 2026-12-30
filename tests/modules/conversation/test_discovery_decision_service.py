import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sales_assistant.infrastructure.llm.schemas import LLMResponse
from sales_assistant.modules.conversation.discovery_decision_service import (
    DiscoveryDecisionService,
)


class MockProvider:
    def __init__(self, response: dict):
        self.response = response
        self.generate = AsyncMock(
            return_value=LLMResponse(
                content=json.dumps(response),
                provider="test",
                model="test-model",
            )
        )
        self.close = AsyncMock()


@pytest.mark.asyncio
async def test_returns_answer_decision():
    provider = MockProvider(
        {
            "action": "answer",
            "topic": None,
            "question": None,
            "reason": "Customer asked a factual question.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    result = await service.decide(
        latest_message="What is a free zone?",
    )

    assert result.action == "answer"
    assert result.topic is None


@pytest.mark.asyncio
async def test_returns_qualification_question():
    provider = MockProvider(
        {
            "action": "ask_qualification",
            "topic": "business_activity",
            "question": "What type of business are you planning?",
            "reason": "Business activity is missing.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    result = await service.decide(
        latest_message="I want to start a company.",
        qualifications=[],
    )

    assert result.action == "ask_qualification"
    assert result.topic == "business_activity"
    assert result.question


@pytest.mark.asyncio
async def test_does_not_repeat_completed_qualification():
    provider = MockProvider(
        {
            "action": "ask_qualification",
            "topic": "business_activity",
            "question": "What business activity are you planning?",
            "reason": "Business activity is missing.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    qualifications = [
        SimpleNamespace(
            topic="business_activity",
            value="Software consultancy",
            status="provided",
        )
    ]

    result = await service.decide(
        latest_message="What should I do next?",
        qualifications=qualifications,
    )

    assert result.action == "answer"


@pytest.mark.asyncio
async def test_allows_consultation_offer():
    provider = MockProvider(
        {
            "action": "offer_consultation",
            "topic": None,
            "question": None,
            "reason": "Customer is ready for personalised advice.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    result = await service.decide(
        latest_message="I am ready to move forward.",
    )

    assert result.action == "offer_consultation"


@pytest.mark.asyncio
async def test_blocks_consultation_after_rejection():
    provider = MockProvider(
        {
            "action": "offer_consultation",
            "topic": None,
            "question": None,
            "reason": "Customer is ready.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    result = await service.decide(
        latest_message="Tell me more about the process.",
        meeting_state={
            "consultation_rejected": True,
        },
    )

    assert result.action == "answer"


@pytest.mark.asyncio
async def test_blocks_consultation_during_active_handoff():
    provider = MockProvider(
        {
            "action": "offer_consultation",
            "topic": None,
            "question": None,
            "reason": "Customer is interested.",
        }
    )

    service = DiscoveryDecisionService(provider=provider)

    result = await service.decide(
        latest_message="Google Meet would be better.",
        meeting_state={
            "handoff_in_progress": True,
        },
    )

    assert result.action == "answer"


@pytest.mark.asyncio
async def test_rejects_empty_message():
    provider = MockProvider({"action": "answer"})

    service = DiscoveryDecisionService(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty"):
        await service.decide(latest_message="   ")


@pytest.mark.asyncio
async def test_invalid_json_raises_error():
    provider = MockProvider({"action": "invalid_action"})

    service = DiscoveryDecisionService(provider=provider)

    with pytest.raises(ValueError, match="Invalid discovery decision"):
        await service.decide(latest_message="I want to start a company.")

from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize(
    "message",
    [
        "What is the difference between mainland and free zone?",
        "How much does it cost to set up a company in Dubai?",
        "Can a free zone company operate in mainland Dubai?",
        "Explain the different types of business licences.",
        "Why should I choose a free zone?",
    ],
)
async def test_informational_questions_are_answered_before_discovery(message):
    provider = MagicMock()
    provider.generate = AsyncMock()

    service = DiscoveryDecisionService(provider=provider)

    decision = await service.decide(
        latest_message=message,
        qualifications=[],
        meeting_state={},
    )

    assert decision.action == "answer"
    provider.generate.assert_not_awaited()