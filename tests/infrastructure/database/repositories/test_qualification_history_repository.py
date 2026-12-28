from __future__ import annotations

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
    ConversationQualification,
)
from sales_assistant.infrastructure.database.repositories.qualification_history_repository import (
    QualificationHistoryRepository,
)


async def create_test_qualification(db_session):
    """Create a conversation and qualification for audit tests."""

    conversation = Conversation()
    db_session.add(conversation)
    await db_session.flush()

    qualification = ConversationQualification(
        conversation_id=conversation.id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=0.9,
    )

    db_session.add(qualification)
    await db_session.flush()

    return conversation, qualification


async def test_create_qualification_history(db_session):
    conversation, qualification = await create_test_qualification(db_session)

    repository = QualificationHistoryRepository(db_session)

    history = await repository.create(
        qualification_id=qualification.id,
        conversation_id=conversation.id,
        source_message_id=None,
        previous_value=None,
        new_value="AED 50000",
        previous_status=None,
        new_status="provided",
        confidence_score=0.9,
        is_correction=False,
    )

    assert history.id is not None
    assert history.conversation_id == conversation.id
    assert history.qualification_id == qualification.id
    assert history.new_value == "AED 50000"
    assert history.new_status == "provided"


async def test_get_history_by_conversation(db_session):
    conversation, qualification = await create_test_qualification(db_session)

    repository = QualificationHistoryRepository(db_session)

    await repository.create(
        qualification_id=qualification.id,
        conversation_id=conversation.id,
        source_message_id=None,
        previous_value=None,
        new_value="AED 50000",
        previous_status=None,
        new_status="provided",
        confidence_score=0.9,
        is_correction=False,
    )

    await repository.create(
        qualification_id=qualification.id,
        conversation_id=conversation.id,
        source_message_id=None,
        previous_value="AED 50000",
        new_value="AED 100000",
        previous_status="provided",
        new_status="provided",
        confidence_score=0.95,
        is_correction=True,
    )

    history = await repository.get_by_conversation(conversation.id)

    assert len(history) == 2
    assert history[0].new_value == "AED 50000"
    assert history[1].new_value == "AED 100000"


async def test_get_history_by_qualification(db_session):
    conversation, qualification = await create_test_qualification(db_session)

    repository = QualificationHistoryRepository(db_session)

    await repository.create(
        qualification_id=qualification.id,
        conversation_id=conversation.id,
        source_message_id=None,
        previous_value=None,
        new_value="AED 50000",
        previous_status=None,
        new_status="provided",
        confidence_score=0.9,
        is_correction=False,
    )

    history = await repository.get_by_qualification(qualification.id)

    assert len(history) == 1
    assert history[0].qualification_id == qualification.id


async def test_history_preserves_previous_and_new_values(db_session):
    conversation, qualification = await create_test_qualification(db_session)

    repository = QualificationHistoryRepository(db_session)

    history = await repository.create(
        qualification_id=qualification.id,
        conversation_id=conversation.id,
        source_message_id=None,
        previous_value="AED 50000",
        new_value="AED 100000",
        previous_status="provided",
        new_status="provided",
        confidence_score=0.95,
        is_correction=True,
    )

    assert history.previous_value == "AED 50000"
    assert history.new_value == "AED 100000"
    assert history.previous_status == "provided"
    assert history.new_status == "provided"
    assert history.is_correction is True


async def test_multiple_changes_remain_separately_stored(db_session):
    conversation, qualification = await create_test_qualification(db_session)

    repository = QualificationHistoryRepository(db_session)

    changes = [
        ("AED 50000", "AED 75000", False),
        ("AED 75000", "AED 100000", True),
        ("AED 100000", "AED 120000", True),
    ]

    for previous, new, correction in changes:
        await repository.create(
            qualification_id=qualification.id,
            conversation_id=conversation.id,
            source_message_id=None,
            previous_value=previous,
            new_value=new,
            previous_status="provided",
            new_status="provided",
            confidence_score=0.95,
            is_correction=correction,
        )

    history = await repository.get_by_qualification(qualification.id)

    assert len(history) == 3

    recorded_changes = {
        (item.previous_value, item.new_value, item.is_correction)
        for item in history
    }

    expected_changes = {
        ("AED 50000", "AED 75000", False),
        ("AED 75000", "AED 100000", True),
        ("AED 100000", "AED 120000", True),
    }

    assert recorded_changes == expected_changes
