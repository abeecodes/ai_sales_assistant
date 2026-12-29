from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.schemas import (
    ConversationCreateRequest,
    ConversationMessageRequest,
    QualificationData,
)
from sales_assistant.modules.conversation.service import ConversationService
from sales_assistant.modules.generation.schemas import GenerationResponse
from sales_assistant.modules.conversation.meeting_intent_schemas import (
    MeetingIntentData,
)

class MockQualificationExtractor:
    def __init__(self, qualifications=None, should_fail=False):
        self.qualifications = qualifications or []
        self.should_fail = should_fail
        self.last_message = None
        self.last_history = None

    async def extract(
        self,
        latest_message,
        history=None,
        source_message_id=None,
    ):
        self.last_message = latest_message
        self.last_history = history

        if self.should_fail:
            raise RuntimeError("Mock extraction failure")

        return [
            item.model_copy(update={"source_message_id": source_message_id})
            for item in self.qualifications
        ]

    async def close(self):
        pass


class MockCustomerInformationExtractor:
    def __init__(self, information=None, should_fail=False):
        self.information = information or []
        self.should_fail = should_fail
        self.last_message = None
        self.last_history = None
        self.extract_calls = 0

    async def extract(self, latest_message, history=None):
        self.extract_calls += 1
        self.last_message = latest_message
        self.last_history = history

        if self.should_fail:
            raise RuntimeError("Mock customer information extraction failure")

        return self.information

    async def close(self):
        pass


class MockGenerationService:
    def __init__(self, answer="Mock business setup answer"):
        self.answer = answer
        self.last_request = None
        self.should_fail = False

    async def generate(self, request):

        self.last_request = request

        if self.should_fail:
            raise RuntimeError("Mock generation failure")

        return GenerationResponse(
            query=request.query,
            answer=self.answer,
            provider="mock",
            model="test-model",
            retrieval_chunks=2,
            context_blocks=1,
        )

    async def close(self):
        pass


class MockRedisConversationRepository:
    def __init__(self, should_fail=False):
        self.memory = None
        self.should_fail = should_fail
        self.get_calls = 0
        self.save_calls = 0
        self.append_calls = 0
        self.qualification_calls = 0

    def _check_failure(self):
        if self.should_fail:
            raise RuntimeError("Mock Redis failure")

    async def get_memory(self, conversation_id):
        self._check_failure()
        self.get_calls += 1
        return self.memory

    async def save_memory(self, memory):
        self._check_failure()
        self.save_calls += 1
        self.memory = memory

    async def append_message(self, conversation_id, message):
        self._check_failure()
        self.append_calls += 1

        if self.memory is None:
            raise ValueError("Conversation memory not found")

        self.memory.messages.append(message)
        self.memory.trim_history()

    async def update_qualification(self, conversation_id, qualification):
        self._check_failure()
        self.qualification_calls += 1

        if self.memory is None:
            raise ValueError("Conversation memory not found")

        for index, existing in enumerate(self.memory.qualifications):
            if existing.topic == qualification.topic:
                self.memory.qualifications[index] = qualification
                return self.memory

        self.memory.qualifications.append(qualification)
        return self.memory
    async def save_memory_if_absent(self, memory):
        self._check_failure()

        if self.memory is not None:
            return False

        self.memory = memory
        self.save_calls += 1
        return True
    async def replace_memory_if_unchanged(
        self,
        conversation_id,
        expected_memory,
        replacement_memory,
    ):
        self._check_failure()

        if self.memory != expected_memory:
            return False

        self.memory = replacement_memory
        self.save_calls += 1

        return True

class MockMeetingIntentExtractor:
    """Prevents real LLM calls during ConversationService tests."""

    async def extract(
        self,
        latest_message: str,
        history=None,
    ) -> MeetingIntentData:
        return MeetingIntentData(
            intent="none",
            confidence_score=1.0,
        )

    async def close(self) -> None:
        pass

@pytest.mark.asyncio
async def test_start_conversation(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    state = await service.start_conversation(
        ConversationCreateRequest(
            channel="web",
            metadata={"source": "website"},
        )
    )

    assert state.conversation_id is not None
    assert state.status == "active"
    assert state.current_stage == "initial"

    assert len(state.qualifications) == 6
    assert len(state.missing_topics) == 6
    assert state.completion_percentage == 0.0


@pytest.mark.asyncio
async def test_process_customer_message(db_session):

    extractor = MockQualificationExtractor(
        qualifications=[
            QualificationData(
                topic="budget",
                value="AED 50000",
                status="provided",
                confidence_score=0.95,
            )
        ]
    )

    generator = MockGenerationService(answer="You can establish an e-commerce business in Dubai.")

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=generator,
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    result = await service.process_message(
        ConversationMessageRequest(
            message="My budget is AED 50000.",
        )
    )

    assert result.conversation_id is not None

    assert result.customer_message.role == "customer"
    assert result.customer_message.content == "My budget is AED 50000."

    assert result.assistant_message.role == "assistant"
    assert "e-commerce business" in result.assistant_message.content

    assert result.state.status == "active"

    budget = next(item for item in result.state.qualifications if item.topic == "budget")

    assert budget.value == "AED 50000"
    assert budget.status == "provided"

    assert "budget" not in result.state.missing_topics


@pytest.mark.asyncio
async def test_resume_existing_conversation(db_session):

    extractor = MockQualificationExtractor()
    generator = MockGenerationService()

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=generator,
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    result = await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="I want to establish a business in Dubai.",
        )
    )

    assert result.conversation_id == initial.conversation_id

    assert extractor.last_message == ("I want to establish a business in Dubai.")


@pytest.mark.asyncio
async def test_preserve_confirmed_qualification(db_session):

    extractor = MockQualificationExtractor(
        qualifications=[
            QualificationData(
                topic="budget",
                value="AED 100000",
                status="provided",
                confidence_score=0.60,
            )
        ]
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    # Set an existing confirmed qualification.
    from sales_assistant.infrastructure.database.repositories import (
        QualificationRepository,
    )

    repository = QualificationRepository(db_session)

    await repository.upsert(
        conversation_id=initial.conversation_id,
        topic="budget",
        value="AED 75000",
        status="confirmed",
        confidence_score=1.0,
    )

    await db_session.commit()

    result = await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="My budget might be around AED 100000.",
        )
    )

    budget = next(item for item in result.state.qualifications if item.topic == "budget")

    assert budget.value == "AED 75000"
    assert budget.status == "confirmed"


@pytest.mark.asyncio
async def test_get_conversation_history(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="I want to start a business.",
        )
    )

    history = await service.get_history(initial.conversation_id)

    assert history.conversation_id == initial.conversation_id
    assert len(history.messages) == 2

    assert history.messages[0].role == "customer"
    assert history.messages[1].role == "assistant"


@pytest.mark.asyncio
async def test_get_nonexistent_conversation(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.get_conversation(uuid4())


@pytest.mark.asyncio
async def test_reject_inactive_conversation(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.conversation_repository.update_status(
        initial.conversation_id,
        "completed",
    )

    await db_session.commit()

    with pytest.raises(
        ValueError,
        match="does not exist or is not active",
    ):
        await service.process_message(
            ConversationMessageRequest(
                conversation_id=initial.conversation_id,
                message="Hello.",
            )
        )


@pytest.mark.asyncio
async def test_customer_message_survives_extraction_failure(db_session):

    extractor = MockQualificationExtractor(should_fail=True)

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    with pytest.raises(
        RuntimeError,
        match="Mock extraction failure",
    ):
        await service.process_message(
            ConversationMessageRequest(
                message="I want to open a business in Dubai.",
            )
        )

    # The customer message was committed before extraction.
    conversations = await service.conversation_repository.list_recent(limit=10)

    assert len(conversations) >= 1

    conversation = conversations[0]

    messages = await service.message_repository.get_history(conversation.id)

    assert len(messages) == 1
    assert messages[0].role == "customer"


@pytest.mark.asyncio
async def test_generation_failure_preserves_customer_message(db_session):

    generator = MockGenerationService()
    generator.should_fail = True

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=generator,
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    with pytest.raises(
        RuntimeError,
        match="Mock generation failure",
    ):
        await service.process_message(
            ConversationMessageRequest(
                message="Tell me about Dubai business setup.",
            )
        )

    conversations = await service.conversation_repository.list_recent(limit=10)

    conversation = conversations[0]

    messages = await service.message_repository.get_history(conversation.id)

    assert len(messages) == 1
    assert messages[0].role == "customer"


@pytest.mark.asyncio
async def test_redis_memory_created_on_start(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository()
    service.redis_repository = redis_mock

    state = await service.start_conversation()

    assert redis_mock.memory is not None
    assert redis_mock.memory.conversation_id == state.conversation_id
    assert redis_mock.memory.status == "active"
    assert len(redis_mock.memory.missing_topics) == 6
    assert redis_mock.save_calls == 1


@pytest.mark.asyncio
async def test_redis_cache_hit(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository()
    service.redis_repository = redis_mock

    state = await service.start_conversation()

    initial_save_calls = redis_mock.save_calls

    conversation = await service.conversation_repository.get_by_id(state.conversation_id)

    memory = await service._get_or_hydrate_memory(conversation)

    assert memory is not None
    assert memory.conversation_id == state.conversation_id
    assert redis_mock.get_calls == 2
    assert redis_mock.save_calls == initial_save_calls


@pytest.mark.asyncio
async def test_redis_cache_miss_hydrates_from_database(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository()
    service.redis_repository = redis_mock

    state = await service.start_conversation()

    redis_mock.memory = None

    conversation = await service.conversation_repository.get_by_id(state.conversation_id)

    memory = await service._get_or_hydrate_memory(conversation)

    assert memory is not None
    assert memory.conversation_id == state.conversation_id
    assert len(memory.qualifications) == 6
    assert len(memory.missing_topics) == 6
    assert redis_mock.memory is not None
    assert redis_mock.save_calls == 2


@pytest.mark.asyncio
async def test_stale_qualification_cache_is_refreshed(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository()
    service.redis_repository = redis_mock

    state = await service.start_conversation()

    # Update PostgreSQL directly, leaving Redis unchanged.
    await service.qualification_repository.upsert(
        conversation_id=state.conversation_id,
        topic="budget",
        value="AED 100000",
        status="provided",
        confidence_score=0.95,
    )

    await db_session.commit()

    conversation = await service.conversation_repository.get_by_id(state.conversation_id)

    memory = await service._get_or_hydrate_memory(conversation)

    budget = next(item for item in memory.qualifications if item.topic == "budget")

    assert budget.value == "AED 100000"
    assert budget.status == "provided"
    assert redis_mock.save_calls == 2


@pytest.mark.asyncio
async def test_redis_failure_does_not_break_message_processing(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository(should_fail=True)
    service.redis_repository = redis_mock

    result = await service.process_message(
        ConversationMessageRequest(message="I want to establish a business in Dubai.")
    )

    assert result.conversation_id is not None
    assert result.customer_message.role == "customer"
    assert result.assistant_message.role == "assistant"

    # Verify PostgreSQL persisted both messages.
    messages = await service.message_repository.get_history(result.conversation_id)

    assert len(messages) == 2
    assert messages[0].role == "customer"
    assert messages[1].role == "assistant"


@pytest.mark.asyncio
async def test_redis_memory_contains_both_messages(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    redis_mock = MockRedisConversationRepository()
    service.redis_repository = redis_mock

    state = await service.start_conversation()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=state.conversation_id,
            message="I want to start an e-commerce business in Dubai.",
        )
    )

    assert redis_mock.memory is not None
    assert len(redis_mock.memory.messages) == 2

    assert redis_mock.memory.messages[0].role == "customer"
    assert redis_mock.memory.messages[1].role == "assistant"

    assert redis_mock.append_calls == 2


@pytest.mark.asyncio
async def test_service_ignores_unapproved_qualification_correction(db_session):
    from sales_assistant.modules.conversation.schemas import QualificationData

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(
            qualifications=[
                QualificationData(
                    topic="budget",
                    value="AED 100000",
                    status="provided",
                    confidence_score=0.9,
                    is_correction=False,
                )
            ]
        ),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    conversation = await service.start_conversation()
    conversation_id = conversation.conversation_id

    await service.qualification_repository.upsert(
        conversation_id=conversation_id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=1.0,
    )
    await db_session.commit()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=conversation_id,
            message="My budget is AED 100000.",
        )
    )

    stored = await service.qualification_repository.get_by_topic(
        conversation_id=conversation_id,
        topic="budget",
    )

    assert stored is not None
    assert stored.value == "AED 50000"
    assert stored.status == "provided"


@pytest.mark.asyncio
async def test_service_accepts_explicit_qualification_correction(db_session):
    from sales_assistant.modules.conversation.schemas import QualificationData

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(
            qualifications=[
                QualificationData(
                    topic="budget",
                    value="AED 100000",
                    status="provided",
                    confidence_score=0.95,
                    is_correction=True,
                )
            ]
        ),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    conversation = await service.start_conversation()
    conversation_id = conversation.conversation_id

    await service.qualification_repository.upsert(
        conversation_id=conversation_id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=1.0,
    )
    await db_session.commit()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=conversation_id,
            message="Correction: my actual budget is AED 100000.",
        )
    )

    stored = await service.qualification_repository.get_by_topic(
        conversation_id=conversation_id,
        topic="budget",
    )

    assert stored is not None
    assert stored.value == "AED 100000"
    assert stored.status == "provided"


@pytest.mark.asyncio
async def test_new_qualification_creates_audit_record(db_session):
    extractor = MockQualificationExtractor(
        qualifications=[
            QualificationData(
                topic="budget",
                value="AED 50000",
                status="provided",
                confidence_score=0.95,
            )
        ]
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    result = await service.process_message(
        ConversationMessageRequest(
            message="My budget is AED 50000.",
        )
    )

    history = await service.qualification_history_repository.get_by_conversation(
        result.conversation_id
    )

    budget_history = [item for item in history if item.new_value == "AED 50000"]

    assert len(budget_history) == 1

    record = budget_history[0]

    assert record.previous_value is None
    assert record.new_value == "AED 50000"
    assert record.new_status == "provided"
    assert record.is_correction is False


@pytest.mark.asyncio
async def test_explicit_correction_creates_audit_record(db_session):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(
            qualifications=[
                QualificationData(
                    topic="budget",
                    value="AED 100000",
                    status="provided",
                    confidence_score=0.95,
                    is_correction=True,
                )
            ]
        ),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.qualification_repository.upsert(
        conversation_id=initial.conversation_id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=1.0,
    )
    await db_session.commit()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="Correction: my budget is AED 100000.",
        )
    )

    history = await service.qualification_history_repository.get_by_conversation(
        initial.conversation_id
    )

    budget_history = [item for item in history if item.previous_value == "AED 50000"]

    assert len(budget_history) == 1

    record = budget_history[0]

    assert record.new_value == "AED 100000"
    assert record.previous_status == "provided"
    assert record.new_status == "provided"
    assert record.is_correction is True
    assert record.confidence_score == 0.95


@pytest.mark.asyncio
async def test_rejected_correction_does_not_create_audit_record(db_session):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(
            qualifications=[
                QualificationData(
                    topic="budget",
                    value="AED 100000",
                    status="provided",
                    confidence_score=0.95,
                    is_correction=False,
                )
            ]
        ),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.qualification_repository.upsert(
        conversation_id=initial.conversation_id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=1.0,
    )
    await db_session.commit()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="My budget might be AED 100000.",
        )
    )

    history = await service.qualification_history_repository.get_by_conversation(
        initial.conversation_id
    )

    budget_changes = [item for item in history if item.new_value == "AED 100000"]

    stored = await service.qualification_repository.get_by_topic(
        conversation_id=initial.conversation_id,
        topic="budget",
    )

    assert stored is not None
    assert stored.value == "AED 50000"
    assert len(budget_changes) == 0


@pytest.mark.asyncio
async def test_unchanged_qualification_does_not_create_duplicate_audit(
    db_session,
):
    qualification = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=0.95,
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(qualifications=[qualification]),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    # First message creates the qualification and its audit record.
    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="My budget is AED 50000.",
        )
    )

    history_before = await service.qualification_history_repository.get_by_conversation(
        initial.conversation_id
    )

    # Second message repeats the same qualification.
    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="My budget is still AED 50000.",
        )
    )

    history_after = await service.qualification_history_repository.get_by_conversation(
        initial.conversation_id
    )

    assert len(history_after) == len(history_before)


@pytest.mark.asyncio
async def test_audit_failure_rolls_back_qualification_update(db_session, monkeypatch):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(
            qualifications=[
                QualificationData(
                    topic="budget",
                    value="AED 100000",
                    status="provided",
                    confidence_score=0.95,
                    is_correction=True,
                )
            ]
        ),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.qualification_repository.upsert(
        conversation_id=initial.conversation_id,
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=1.0,
    )
    await db_session.commit()

    async def fail_audit_creation(**kwargs):
        raise RuntimeError("Mock audit insertion failure")

    monkeypatch.setattr(
        service.qualification_history_repository,
        "create",
        fail_audit_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Mock audit insertion failure",
    ):
        await service.process_message(
            ConversationMessageRequest(
                conversation_id=initial.conversation_id,
                message="Correction: my actual budget is AED 100000.",
            )
        )

    # The qualification update must have rolled back.
    stored = await service.qualification_repository.get_by_topic(
        conversation_id=initial.conversation_id,
        topic="budget",
    )

    assert stored is not None
    assert stored.value == "AED 50000"

    # No audit record should have been committed.
    history = await service.qualification_history_repository.get_by_conversation(
        initial.conversation_id
    )

    assert len(history) == 0

@pytest.fixture(autouse=True)
def mock_meeting_intent_extractor(monkeypatch):
    monkeypatch.setattr(
        "sales_assistant.modules.conversation.service.MeetingIntentExtractor",
        MockMeetingIntentExtractor,
    )
    