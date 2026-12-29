
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sales_assistant.modules.conversation.meeting_intent_extractor import (
    MeetingIntentExtractor,
)
from sales_assistant.modules.conversation.meeting_intent_schemas import (
    MeetingIntentData,
)


@pytest.fixture
def mock_provider():
    provider = AsyncMock()
    provider.generate = AsyncMock()
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def extractor(mock_provider):
    return MeetingIntentExtractor(provider=mock_provider)


def make_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(content=json.dumps(payload))


def valid_payload(**overrides) -> dict:
    payload = {
        "intent": "none",
        "meeting_method": None,
        "preferred_datetime": None,
        "timezone_name": None,
        "confidence_score": 0.98,
        "is_correction": False,
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------
# SCHEMA TESTS
# --------------------------------------------------


def test_valid_meeting_intent_schema():
    result = MeetingIntentData(
        intent="consultation_acceptance",
        meeting_method="google_meet",
        preferred_datetime="2027-01-05T15:00:00+04:00",
        timezone_name="Asia/Dubai",
        confidence_score=0.98,
    )

    assert result.intent == "consultation_acceptance"
    assert result.meeting_method == "google_meet"
    assert result.confidence_score == 0.98


def test_schema_rejects_invalid_intent():
    with pytest.raises(ValueError):
        MeetingIntentData(
            intent="invalid_intent",
            confidence_score=0.9,
        )


def test_schema_rejects_invalid_meeting_method():
    with pytest.raises(ValueError):
        MeetingIntentData(
            intent="consultation_acceptance",
            meeting_method="whatsapp",
            confidence_score=0.9,
        )


def test_schema_rejects_confidence_above_one():
    with pytest.raises(ValueError):
        MeetingIntentData(
            intent="none",
            confidence_score=1.5,
        )


def test_schema_rejects_confidence_below_zero():
    with pytest.raises(ValueError):
        MeetingIntentData(
            intent="none",
            confidence_score=-0.1,
        )


def test_schema_allows_meeting_details_when_intent_is_none():
    result = MeetingIntentData(
        intent="none",
        meeting_method="google_meet",
        preferred_datetime="Tomorrow at 3 PM",
        timezone_name="Asia/Dubai",
        confidence_score=0.9,
    )

    assert result.intent == "none"
    assert result.meeting_method == "google_meet"
    assert result.preferred_datetime == "Tomorrow at 3 PM"
    assert result.timezone_name == "Asia/Dubai"


def test_schema_allows_acceptance_without_meeting_details():
    result = MeetingIntentData(
        intent="consultation_acceptance",
        confidence_score=0.95,
    )

    assert result.intent == "consultation_acceptance"
    assert result.meeting_method is None
    assert result.preferred_datetime is None


# --------------------------------------------------
# JSON PARSING TESTS
# --------------------------------------------------


def test_extract_json_valid_json():
    payload = {
        "intent": "consultation_interest",
        "confidence_score": 0.95,
    }

    result = MeetingIntentExtractor._extract_json(
        json.dumps(payload)
    )

    assert result == payload


def test_extract_json_markdown_fenced():
    content = """
```json
{
    "intent": "consultation_acceptance",
    "meeting_method": "phone",
    "preferred_datetime": null,
    "timezone_name": null,
    "confidence_score": 0.98,
    "is_correction": false
}
```
"""

    result = MeetingIntentExtractor._extract_json(content)

    assert result["intent"] == "consultation_acceptance"
    assert result["meeting_method"] == "phone"


def test_extract_json_invalid_json():
    with pytest.raises(
        ValueError,
        match="invalid JSON",
    ):
        MeetingIntentExtractor._extract_json(
            '{"intent": invalid}'
        )


def test_extract_json_rejects_non_object():
    with pytest.raises(
        ValueError,
        match="JSON object",
    ):
        MeetingIntentExtractor._extract_json(
            '["consultation_acceptance"]'
        )


# --------------------------------------------------
# EXTRACTOR TESTS
# --------------------------------------------------


@pytest.mark.asyncio
async def test_extract_no_meeting_intent(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload()
    )

    result = await extractor.extract(
        latest_message="How much does a professional licence cost?"
    )

    assert result.intent == "none"
    assert result.meeting_method is None
    assert result.preferred_datetime is None

    mock_provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_extract_consultation_interest(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="consultation_interest",
            confidence_score=0.96,
        )
    )

    result = await extractor.extract(
        latest_message="Can I speak with someone from your team?"
    )

    assert result.intent == "consultation_interest"


@pytest.mark.asyncio
async def test_extract_consultation_acceptance(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="consultation_acceptance",
            confidence_score=0.99,
        )
    )

    result = await extractor.extract(
        latest_message="Yes, I would like to arrange a consultation."
    )

    assert result.intent == "consultation_acceptance"


@pytest.mark.asyncio
async def test_extract_consultation_rejection(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="consultation_rejection",
        )
    )

    result = await extractor.extract(
        latest_message="No, I don't want a meeting."
    )

    assert result.intent == "consultation_rejection"


@pytest.mark.asyncio
async def test_extract_meeting_cancellation(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="meeting_cancellation",
        )
    )

    result = await extractor.extract(
        latest_message="Please cancel my consultation."
    )

    assert result.intent == "meeting_cancellation"


@pytest.mark.asyncio
async def test_extract_google_meet_preference(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            meeting_method="google_meet",
        )
    )

    result = await extractor.extract(
        latest_message="I prefer Google Meet."
    )

    assert result.meeting_method == "google_meet"


@pytest.mark.asyncio
async def test_extract_phone_preference(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            meeting_method="phone",
        )
    )

    result = await extractor.extract(
        latest_message="A phone call would be better."
    )

    assert result.meeting_method == "phone"


@pytest.mark.asyncio
async def test_extract_meeting_datetime(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            preferred_datetime="2027-01-05T15:00:00+04:00",
            timezone_name="Asia/Dubai",
        )
    )

    result = await extractor.extract(
        latest_message="Tomorrow at 3 PM UAE time."
    )

    assert result.preferred_datetime == "2027-01-05T15:00:00+04:00"
    assert result.timezone_name == "Asia/Dubai"


@pytest.mark.asyncio
async def test_extract_meeting_detail_correction(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            meeting_method="phone",
            is_correction=True,
        )
    )

    result = await extractor.extract(
        latest_message="Actually, I prefer a phone call instead."
    )

    assert result.meeting_method == "phone"
    assert result.is_correction is True


@pytest.mark.asyncio
async def test_extract_uses_conversation_history(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="consultation_acceptance",
        )
    )

    from sales_assistant.infrastructure.llm.schemas import ChatMessage

    history = [
        ChatMessage(
            role="assistant",
            content="Would you like a consultation with our team?",
        )
    ]

    result = await extractor.extract(
        latest_message="Yes, please.",
        history=history,
    )

    assert result.intent == "consultation_acceptance"

    request = mock_provider.generate.call_args.args[0]

    assert len(request.messages) == 3
    assert request.messages[1].content == (
        "Would you like a consultation with our team?"
    )
    assert request.messages[2].content == "Yes, please."


@pytest.mark.asyncio
async def test_extract_rejects_empty_latest_message(
    extractor,
    mock_provider,
):
    with pytest.raises(
        ValueError,
        match="Latest message cannot be empty",
    ):
        await extractor.extract("   ")

    mock_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_extract_rejects_invalid_llm_json(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = SimpleNamespace(
        content='{"intent": invalid}'
    )

    with pytest.raises(
        ValueError,
        match="invalid JSON",
    ):
        await extractor.extract("Yes, please.")


@pytest.mark.asyncio
async def test_extract_rejects_invalid_llm_schema(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            intent="unknown_intent",
        )
    )

    with pytest.raises(
        ValueError,
        match="Invalid meeting intent",
    ):
        await extractor.extract("Yes, please.")


@pytest.mark.asyncio
async def test_extract_rejects_invalid_meeting_method(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            meeting_method="whatsapp",
        )
    )

    with pytest.raises(
        ValueError,
        match="Invalid meeting intent",
    ):
        await extractor.extract("I prefer WhatsApp.")


@pytest.mark.asyncio
async def test_extract_rejects_empty_datetime(
    extractor,
    mock_provider,
):
    mock_provider.generate.return_value = make_response(
        valid_payload(
            preferred_datetime="   ",
        )
    )

    with pytest.raises(
        ValueError,
        match="Invalid meeting intent",
    ):
        await extractor.extract("Tomorrow at 3 PM.")


@pytest.mark.asyncio
async def test_close_closes_provider(
    extractor,
    mock_provider,
):
    await extractor.close()

    mock_provider.close.assert_awaited_once()
