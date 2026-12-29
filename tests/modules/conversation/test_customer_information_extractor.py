
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sales_assistant.infrastructure.llm.schemas import ChatMessage
from sales_assistant.modules.conversation.customer_information_extractor import (
    CustomerInformationExtractor,
)


@pytest.fixture
def provider():
    return SimpleNamespace(
        generate=AsyncMock(),
        close=AsyncMock(),
    )

@pytest.fixture
def extractor(provider):
    return CustomerInformationExtractor(provider=provider)

@pytest.mark.asyncio
async def test_extracts_valid_customer_information(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "full_name",
                    "value": "John Smith",
                    "confidence_score": 0.98,
                    "is_correction": false
                },
                {
                    "field_name": "email",
                    "value": "john@example.com",
                    "confidence_score": 0.99,
                    "is_correction": false
                },
                {
                    "field_name": "preferred_contact_method",
                    "value": "google_meet",
                    "confidence_score": 0.95,
                    "is_correction": false
                }
            ]
        }
        """
    )

    result = await extractor.extract(
        latest_message=(
            "My name is John Smith. My email is john@example.com. "
            "I prefer Google Meet."
        )
    )

    assert len(result) == 3
    assert result[0].field_name == "full_name"
    assert result[0].value == "John Smith"
    assert result[1].field_name == "email"
    assert result[1].value == "john@example.com"
    assert result[2].field_name == "preferred_contact_method"
    assert result[2].value == "google_meet"

@pytest.mark.asyncio
async def test_returns_empty_list_when_no_information_found(
    extractor,
    provider,
):
    provider.generate.return_value = SimpleNamespace(
        content='{"information": []}'
    )

    result = await extractor.extract(
        latest_message="I want to open a company in Dubai."
    )

    assert result == []

@pytest.mark.asyncio
async def test_supports_markdown_json_response(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""```json
        {
            "information": [
                {
                    "field_name": "company_name",
                    "value": "ABC Trading",
                    "confidence_score": 0.95,
                    "is_correction": false
                }
            ]
        }
        ```"""
    )

    result = await extractor.extract(
        latest_message="My company is ABC Trading."
    )

    assert len(result) == 1
    assert result[0].field_name == "company_name"

@pytest.mark.asyncio
async def test_extracts_correction(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "email",
                    "value": "new@example.com",
                    "confidence_score": 0.98,
                    "is_correction": true
                }
            ]
        }
        """
    )

    result = await extractor.extract(
        latest_message="Correction, my email is new@example.com."
    )

    assert result[0].is_correction is True
    assert result[0].value == "new@example.com"

@pytest.mark.asyncio
async def test_rejects_invalid_json(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="This is not JSON."
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        await extractor.extract(
            latest_message="My name is John."
        )

@pytest.mark.asyncio
async def test_rejects_missing_information_list(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content='{"customer": "John"}'
    )

    with pytest.raises(ValueError, match="information list"):
        await extractor.extract(
            latest_message="My name is John."
        )

@pytest.mark.asyncio
async def test_rejects_invalid_field_name(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "address",
                    "value": "Dubai",
                    "confidence_score": 0.9,
                    "is_correction": false
                }
            ]
        }
        """
    )

    with pytest.raises(
        ValueError,
        match="Invalid customer information",
    ):
        await extractor.extract(
            latest_message="I live in Dubai."
        )

@pytest.mark.asyncio
async def test_rejects_invalid_confidence_score(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "full_name",
                    "value": "John Smith",
                    "confidence_score": 1.5,
                    "is_correction": false
                }
            ]
        }
        """
    )

    with pytest.raises(
        ValueError,
        match="Invalid customer information",
    ):
        await extractor.extract(
            latest_message="My name is John Smith."
        )

@pytest.mark.asyncio
async def test_rejects_empty_value(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "full_name",
                    "value": "   ",
                    "confidence_score": 0.95,
                    "is_correction": false
                }
            ]
        }
        """
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        await extractor.extract(
            latest_message="My name is John."
        )

@pytest.mark.asyncio
async def test_rejects_invalid_contact_method(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "preferred_contact_method",
                    "value": "whatsapp",
                    "confidence_score": 0.95,
                    "is_correction": false
                }
            ]
        }
        """
    )

    with pytest.raises(
        ValueError,
        match="Unsupported preferred contact method",
    ):
        await extractor.extract(
            latest_message="Contact me on WhatsApp."
        )

@pytest.mark.asyncio
async def test_normalizes_contact_method(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "preferred_contact_method",
                    "value": " PHONE ",
                    "confidence_score": 0.95,
                    "is_correction": false
                }
            ]
        }
        """
    )

    result = await extractor.extract(
        latest_message="I prefer a phone call."
    )

    assert result[0].value == "phone"

@pytest.mark.asyncio
async def test_rejects_duplicate_fields(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content="""
        {
            "information": [
                {
                    "field_name": "email",
                    "value": "first@example.com",
                    "confidence_score": 0.95,
                    "is_correction": false
                },
                {
                    "field_name": "email",
                    "value": "second@example.com",
                    "confidence_score": 0.95,
                    "is_correction": true
                }
            ]
        }
        """
    )

    with pytest.raises(ValueError, match="Duplicate"):
        await extractor.extract(
            latest_message="My email is second@example.com."
        )

@pytest.mark.asyncio
async def test_passes_history_to_provider(extractor, provider):
    provider.generate.return_value = SimpleNamespace(
        content='{"information": []}'
    )

    history = [
        ChatMessage(role="user", content="My name is John."),
        ChatMessage(role="assistant", content="Thank you, John."),
    ]

    await extractor.extract(
        latest_message="My email is john@example.com.",
        history=history,
    )

    request = provider.generate.call_args.args[0]

    assert request.messages[1].content == "My name is John."
    assert request.messages[2].content == "Thank you, John."
    assert request.messages[3].content == (
        "My email is john@example.com."
    )

@pytest.mark.asyncio
async def test_rejects_empty_latest_message(extractor, provider):
    with pytest.raises(
        ValueError,
        match="Latest message cannot be empty",
    ):
        await extractor.extract(latest_message="   ")

    provider.generate.assert_not_called()

@pytest.mark.asyncio
async def test_close_closes_provider(extractor, provider):
    await extractor.close()

    provider.close.assert_awaited_once()