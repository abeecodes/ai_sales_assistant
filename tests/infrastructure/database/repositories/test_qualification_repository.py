import pytest

from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    MessageRepository,
    QualificationRepository,
)
from sales_assistant.infrastructure.database.repositories.qualification_repository import (
    QUALIFICATION_TOPICS,
)


@pytest.mark.asyncio
async def test_initialize_default_qualifications(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    qualifications = await qualification_repository.initialize_defaults(conversation.id)

    assert len(qualifications) == 6
    assert {item.topic for item in qualifications} == set(QUALIFICATION_TOPICS)
    assert all(item.status == "missing" for item in qualifications)


@pytest.mark.asyncio
async def test_initialize_defaults_is_idempotent(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.initialize_defaults(conversation.id)
    await qualification_repository.initialize_defaults(conversation.id)

    qualifications = await qualification_repository.get_all(conversation.id)

    assert len(qualifications) == 6


@pytest.mark.asyncio
async def test_upsert_qualification(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    qualification = await qualification_repository.upsert(
        conversation_id=conversation.id,
        topic="budget",
        value={"amount": 50000, "currency": "AED"},
        status="provided",
        confidence_score=0.95,
    )

    assert qualification.topic == "budget"
    assert qualification.value == {
        "amount": 50000,
        "currency": "AED",
    }
    assert qualification.status == "provided"
    assert qualification.confidence_score == 0.95


@pytest.mark.asyncio
async def test_upsert_updates_existing_topic(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    first = await qualification_repository.upsert(
        conversation_id=conversation.id,
        topic="budget",
        value={"amount": 30000},
        status="provided",
    )

    second = await qualification_repository.upsert(
        conversation_id=conversation.id,
        topic="budget",
        value={"amount": 50000},
        status="confirmed",
    )

    assert first.id == second.id
    assert second.value == {"amount": 50000}
    assert second.status == "confirmed"

    qualifications = await qualification_repository.get_all(conversation.id)

    assert len(qualifications) == 1


@pytest.mark.asyncio
async def test_get_qualification_by_topic(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "jurisdiction",
        "mainland",
    )

    result = await qualification_repository.get_by_topic(
        conversation.id,
        "jurisdiction",
    )

    assert result is not None
    assert result.value == "mainland"


@pytest.mark.asyncio
async def test_get_missing_qualifications(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.initialize_defaults(conversation.id)

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        {"amount": 50000},
        status="provided",
    )

    await qualification_repository.upsert(
        conversation.id,
        "jurisdiction",
        "mainland",
        status="confirmed",
    )

    missing = await qualification_repository.get_missing(conversation.id)

    assert len(missing) == 4
    assert "budget" not in missing
    assert "jurisdiction" not in missing


@pytest.mark.asyncio
async def test_unclear_qualification_is_still_missing(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "Not sure yet",
        status="unclear",
    )

    missing = await qualification_repository.get_missing(conversation.id)

    assert "budget" in missing


@pytest.mark.asyncio
async def test_get_qualifications_by_status(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        50000,
        status="provided",
    )

    await qualification_repository.upsert(
        conversation.id,
        "jurisdiction",
        "mainland",
        status="confirmed",
    )

    provided = await qualification_repository.get_by_status(
        conversation.id,
        "provided",
    )

    assert len(provided) == 1
    assert provided[0].topic == "budget"


@pytest.mark.asyncio
async def test_invalid_topic_raises_error(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    with pytest.raises(ValueError, match="Unsupported qualification topic"):
        await qualification_repository.upsert(
            conversation.id,
            "invalid_topic",
            "some value",
        )


@pytest.mark.asyncio
async def test_invalid_status_raises_error(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    with pytest.raises(ValueError, match="Unsupported qualification status"):
        await qualification_repository.upsert(
            conversation.id,
            "budget",
            50000,
            status="invalid",
        )


@pytest.mark.asyncio
async def test_invalid_confidence_score_raises_error(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    with pytest.raises(ValueError, match="confidence_score"):
        await qualification_repository.upsert(
            conversation.id,
            "budget",
            50000,
            confidence_score=1.5,
        )


@pytest.mark.asyncio
async def test_qualification_can_reference_source_message(db_session):
    conversation_repository = ConversationRepository(db_session)
    message_repository = MessageRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    message = await message_repository.create(
        conversation.id,
        "customer",
        "My budget is AED 50,000.",
    )

    qualification = await qualification_repository.upsert(
        conversation_id=conversation.id,
        topic="budget",
        value=50000,
        source_message_id=message.id,
    )

    assert qualification.source_message_id == message.id


@pytest.mark.asyncio
async def test_confirmed_qualification_cannot_be_overwritten(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 30000",
        status="confirmed",
    )

    with pytest.raises(
        ValueError,
        match="Cannot overwrite confirmed qualification",
    ):
        await qualification_repository.upsert(
            conversation.id,
            "budget",
            "AED 50000",
            status="provided",
        )

    existing = await qualification_repository.get_by_topic(
        conversation.id,
        "budget",
    )

    assert existing is not None
    assert existing.value == "AED 30000"
    assert existing.status == "confirmed"


@pytest.mark.asyncio
async def test_confirmed_qualification_allows_approved_correction(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 30000",
        status="confirmed",
    )

    updated = await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 50000",
        status="provided",
        allow_confirmed_correction=True,
    )

    assert updated.value == "AED 50000"
    assert updated.status == "provided"


@pytest.mark.asyncio
async def test_provided_qualification_can_be_updated_normally(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 30000",
        status="provided",
    )

    updated = await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 50000",
        status="provided",
    )

    assert updated.value == "AED 50000"
    assert updated.status == "provided"

@pytest.mark.asyncio
async def test_initialize_defaults_preserves_existing_qualification(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 50000",
        status="provided",
        confidence_score=0.95,
    )

    await qualification_repository.initialize_defaults(conversation.id)

    budget = await qualification_repository.get_by_topic(
        conversation.id,
        "budget",
    )

    assert budget is not None
    assert budget.value == "AED 50000"
    assert budget.status == "provided"
    assert budget.confidence_score == 0.95

    qualifications = await qualification_repository.get_all(conversation.id)
    assert len(qualifications) == 6


@pytest.mark.asyncio
async def test_qualifications_are_isolated_between_conversations(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation_one = await conversation_repository.create()
    conversation_two = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation_one.id,
        "budget",
        "AED 50000",
        status="provided",
    )

    await qualification_repository.upsert(
        conversation_two.id,
        "budget",
        "AED 30000",
        status="provided",
    )

    first_budget = await qualification_repository.get_by_topic(
        conversation_one.id,
        "budget",
    )

    second_budget = await qualification_repository.get_by_topic(
        conversation_two.id,
        "budget",
    )

    assert first_budget is not None
    assert second_budget is not None
    assert first_budget.value == "AED 50000"
    assert second_budget.value == "AED 30000"
    assert first_budget.id != second_budget.id


@pytest.mark.asyncio
async def test_updating_one_topic_does_not_change_other_topics(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation = await conversation_repository.create()

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 30000",
        status="provided",
    )

    await qualification_repository.upsert(
        conversation.id,
        "jurisdiction",
        "mainland",
        status="confirmed",
    )

    await qualification_repository.upsert(
        conversation.id,
        "budget",
        "AED 50000",
        status="provided",
    )

    budget = await qualification_repository.get_by_topic(
        conversation.id,
        "budget",
    )

    jurisdiction = await qualification_repository.get_by_topic(
        conversation.id,
        "jurisdiction",
    )

    assert budget is not None
    assert budget.value == "AED 50000"

    assert jurisdiction is not None
    assert jurisdiction.value == "mainland"
    assert jurisdiction.status == "confirmed"


@pytest.mark.asyncio
async def test_get_all_returns_only_current_conversation_qualifications(db_session):
    conversation_repository = ConversationRepository(db_session)
    qualification_repository = QualificationRepository(db_session)

    conversation_one = await conversation_repository.create()
    conversation_two = await conversation_repository.create()

    await qualification_repository.initialize_defaults(conversation_one.id)
    await qualification_repository.initialize_defaults(conversation_two.id)

    await qualification_repository.upsert(
        conversation_one.id,
        "budget",
        "AED 50000",
        status="provided",
    )

    first = await qualification_repository.get_all(conversation_one.id)
    second = await qualification_repository.get_all(conversation_two.id)

    assert len(first) == 6
    assert len(second) == 6

    first_budget = next(item for item in first if item.topic == "budget")
    second_budget = next(item for item in second if item.topic == "budget")

    assert first_budget.value == "AED 50000"
    assert second_budget.status == "missing"
