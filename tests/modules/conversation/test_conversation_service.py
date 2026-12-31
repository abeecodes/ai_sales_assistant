from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.discovery_schemas import DiscoveryDecision
from sales_assistant.modules.conversation.meeting_intent_schemas import (
    MeetingIntentData,
)
from sales_assistant.modules.conversation.schemas import (
    ConversationCreateRequest,
    ConversationMessageRequest,
    QualificationData,
)
from sales_assistant.modules.conversation.service import (
    DISCOVERY_QUESTIONS,
    DISCOVERY_TOPIC_PRIORITY,
    ConversationService,
)
from sales_assistant.modules.generation.schemas import GenerationResponse


class MockDiscoveryDecisionService:
    def __init__(self, decision=None):
        self.decision = decision or DiscoveryDecision(
            action="answer",
            reason="Default mock decision.",
        )
        self.last_meeting_state = None
        self.call_count = 0

    async def decide(
        self,
        latest_message,
        history,
        qualifications,
        meeting_state,
    ):
        self.call_count += 1
        self.last_meeting_state = meeting_state
        return self.decision

    async def close(self):
        pass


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
    """Prevents real LLM calls and tracks meeting extraction."""

    def __init__(self, response=None):
        self.extract_calls = 0
        self.last_message = None
        self.last_history = None
        self.response = response or MeetingIntentData(
            intent="none",
            confidence_score=1.0,
        )

    async def extract(
        self,
        latest_message: str,
        history=None,
    ) -> MeetingIntentData:
        self.extract_calls += 1
        self.last_message = latest_message
        self.last_history = history

        return self.response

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


@pytest.fixture(autouse=True)
def mock_discovery_decision_service(monkeypatch):
    monkeypatch.setattr(
        "sales_assistant.modules.conversation.service.DiscoveryDecisionService",
        MockDiscoveryDecisionService,
    )


@pytest.mark.asyncio
async def test_normal_message_skips_meeting_intent_extractor(db_session):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    await service.process_message(
        ConversationMessageRequest(
            message="I want to start a business in Dubai.",
        )
    )

    assert service.meeting_intent_extractor.extract_calls == 0


@pytest.mark.asyncio
async def test_explicit_handoff_skips_meeting_intent_extractor(db_session):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    result = await service.process_message(
        ConversationMessageRequest(
            message="I want to speak to a human.",
        )
    )

    assert service.meeting_intent_extractor.extract_calls == 0

    assert "phone call" in result.assistant_message.content.lower()
    assert "google meet" in result.assistant_message.content.lower()

    conversation = await service.conversation_repository.get_by_id(result.conversation_id)

    meeting_state = conversation.metadata_json["meeting_state"]

    assert meeting_state["customer_requested_human"] is True
    assert meeting_state["handoff_in_progress"] is True
    assert meeting_state["consultation_offer_pending"] is False


@pytest.mark.asyncio
async def test_pending_consultation_offer_invokes_extractor(db_session):
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
    )

    initial = await service.start_conversation()

    await service.mark_consultation_offer(initial.conversation_id)

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="Yes, I would like to speak with your team.",
        )
    )

    assert service.meeting_intent_extractor.extract_calls == 1
    assert (
        service.meeting_intent_extractor.last_message
        == "Yes, I would like to speak with your team."
    )


@pytest.mark.asyncio
async def test_active_handoff_invokes_extractor(db_session):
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
            message="Connect me to your team.",
        )
    )

    assert service.meeting_intent_extractor.extract_calls == 0

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="Google Meet would be better.",
        )
    )

    assert service.meeting_intent_extractor.extract_calls == 1


@pytest.mark.asyncio
async def test_rejected_consultation_does_not_disable_discovery(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="answer",
            reason="Customer rejected consultation but can continue normal conversation.",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    metadata = dict(conversation.metadata_json or {})
    metadata["meeting_state"] = {
        "consultation_rejected": True,
        "consultation_offer_pending": False,
        "handoff_in_progress": False,
    }

    await service.conversation_repository.update_metadata(
        conversation.id,
        metadata,
    )
    await db_session.commit()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="Tell me about business setup in Dubai.",
        history=[],
    )

    assert response is None
    assert discovery_service.call_count == 1
    assert discovery_service.last_meeting_state["consultation_rejected"] is True


@pytest.mark.asyncio
async def test_rejected_consultation_allows_next_qualification_question(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="ask_qualification",
            topic="business_activity",
            question="What type of business are you planning to establish?",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    metadata = dict(conversation.metadata_json or {})
    metadata["meeting_state"] = {
        "consultation_rejected": True,
        "consultation_offer_pending": False,
        "handoff_in_progress": False,
    }

    await service.conversation_repository.update_metadata(
        conversation.id,
        metadata,
    )
    await db_session.commit()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="I want to continue with my business setup.",
        history=[],
    )

    assert response == DISCOVERY_QUESTIONS["business_activity"]
    assert discovery_service.call_count == 1
    assert discovery_service.last_meeting_state["consultation_rejected"] is True


@pytest.mark.asyncio
async def test_rejected_consultation_state_is_preserved_for_offer_guard(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="answer",
            reason="Consultation offers are disabled after customer rejection.",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    metadata = dict(conversation.metadata_json or {})
    metadata["meeting_state"] = {
        "consultation_rejected": True,
        "consultation_offer_pending": False,
        "handoff_in_progress": False,
    }

    await service.conversation_repository.update_metadata(
        conversation.id,
        metadata,
    )
    await db_session.commit()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="I have more questions about setting up my company.",
        history=[],
    )

    assert response is None
    assert discovery_service.call_count == 1

    # The rejection flag must reach DiscoveryDecisionService.
    assert discovery_service.last_meeting_state["consultation_rejected"] is True

    # No new consultation offer should be recorded.
    refreshed = await service.conversation_repository.get_by_id(initial.conversation_id)
    meeting_state = refreshed.metadata_json["meeting_state"]

    assert meeting_state["consultation_rejected"] is True
    assert meeting_state["consultation_offer_pending"] is False


@pytest.mark.asyncio
async def test_proactive_consultation_offer_waits_until_all_qualifications_complete(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="offer_consultation",
            reason="The model suggested a consultation before qualification was complete.",
        )
    )
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()
    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="I want to understand the process.",
        history=[],
    )

    assert response == DISCOVERY_QUESTIONS["business_activity"]
    refreshed = await service.conversation_repository.get_by_id(initial.conversation_id)
    meeting_state = (refreshed.metadata_json or {}).get("meeting_state", {})
    assert meeting_state.get("consultation_offer_pending") is not True


@pytest.mark.asyncio
async def test_proactive_consultation_offer_allowed_after_all_qualifications_complete(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="offer_consultation",
            reason="All qualification topics are complete.",
        )
    )
    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()
    for topic in DISCOVERY_TOPIC_PRIORITY:
        await service.qualification_repository.upsert(
            conversation_id=initial.conversation_id,
            topic=topic,
            value={"value": f"test-{topic}"},
            status="provided",
            confidence_score=0.95,
            source_message_id=None,
        )
    await db_session.commit()

    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)
    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="What should I do next?",
        history=[],
    )

    assert response is not None
    assert "one-to-one consultation" in response
    refreshed = await service.conversation_repository.get_by_id(initial.conversation_id)
    assert refreshed.metadata_json["meeting_state"]["consultation_offer_pending"] is True


@pytest.mark.asyncio
async def test_discovery_asks_business_activity_first(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="ask_qualification",
            topic="budget",
            question="What is your budget?",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()
    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="I want to start a business.",
        history=[],
    )

    assert response == DISCOVERY_QUESTIONS["business_activity"]


@pytest.mark.asyncio
async def test_discovery_skips_completed_business_activity(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="ask_qualification",
            topic="business_activity",
            question="What business are you starting?",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()
    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    qualifications = [
        SimpleNamespace(topic="business_activity", status="provided"),
        SimpleNamespace(topic="license_requirement", status="missing"),
        SimpleNamespace(topic="jurisdiction", status="missing"),
        SimpleNamespace(topic="incorporation_location", status="missing"),
        SimpleNamespace(topic="budget", status="missing"),
        SimpleNamespace(topic="expected_start_timeline", status="missing"),
    ]

    service.qualification_repository.get_all = AsyncMock(return_value=qualifications)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="I want to proceed.",
        history=[],
    )

    assert response == DISCOVERY_QUESTIONS["license_requirement"]


@pytest.mark.asyncio
async def test_discovery_returns_none_when_all_topics_completed(db_session):
    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="ask_qualification",
            topic="budget",
            question="What is your budget?",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    initial = await service.start_conversation()
    conversation = await service.conversation_repository.get_by_id(initial.conversation_id)

    qualifications = [
        SimpleNamespace(topic=topic, status="provided") for topic in DISCOVERY_TOPIC_PRIORITY
    ]

    service.qualification_repository.get_all = AsyncMock(return_value=qualifications)

    response = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="Let's continue.",
        history=[],
    )

    assert response is None


@pytest.mark.asyncio
async def test_informational_question_reaches_rag_before_discovery(db_session):
    answer = (
        "A mainland company can generally operate across the UAE, "
        "while a free zone company is established within a specific free zone."
    )

    generator = MockGenerationService(answer=answer)

    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="answer",
            reason="Customer asked an informational question.",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=generator,
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    question = "What is the difference between mainland and free zone?"

    result = await service.process_message(ConversationMessageRequest(message=question))

    assert result.assistant_message.content == answer

    # RAG received the original customer question.
    assert generator.last_request.query == question

    # Discovery ran, but did not replace the RAG response.
    assert discovery_service.call_count == 1

    # No qualification question or consultation invitation was appended.
    assert "What type of business activity" not in result.assistant_message.content
    assert "consultation" not in result.assistant_message.content.lower()


@pytest.mark.asyncio
async def test_business_activity_answer_triggers_next_discovery_question(db_session):
    extractor = MockQualificationExtractor(
        qualifications=[
            QualificationData(
                topic="business_activity",
                value="E-commerce",
                status="provided",
                confidence_score=0.95,
            )
        ]
    )

    generator = MockGenerationService()

    discovery_service = MockDiscoveryDecisionService(
        DiscoveryDecision(
            action="ask_qualification",
            topic="business_activity",
            question="What type of business are you planning?",
        )
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=generator,
        customer_information_extractor=MockCustomerInformationExtractor(),
        discovery_decision_service=discovery_service,
    )

    result = await service.process_message(
        ConversationMessageRequest(message="I want to start an e-commerce business.")
    )

    business_activity = next(
        item for item in result.state.qualifications if item.topic == "business_activity"
    )

    assert business_activity.value == "E-commerce"
    assert business_activity.status == "provided"

    # The application-controlled sequence moves to the next missing topic.
    assert result.assistant_message.content == DISCOVERY_QUESTIONS["license_requirement"]

    # Direct discovery response should bypass RAG.
    assert generator.last_request is None


@pytest.mark.parametrize(
    "topic",
    [
        "business_activity",
        "license_requirement",
        "jurisdiction",
        "incorporation_location",
        "budget",
        "expected_start_timeline",
    ],
)
def test_each_discovery_question_contains_only_one_question(topic):
    question = DISCOVERY_QUESTIONS[topic]

    assert question.count("?") == 1


@pytest.mark.parametrize(
    ("qualifications", "expected_topic"),
    [
        ([], "business_activity"),
        (
            [SimpleNamespace(topic="business_activity", status="provided")],
            "license_requirement",
        ),
        (
            [
                SimpleNamespace(topic="business_activity", status="provided"),
                SimpleNamespace(topic="license_requirement", status="provided"),
            ],
            "jurisdiction",
        ),
        (
            [
                SimpleNamespace(topic="business_activity", status="provided"),
                SimpleNamespace(topic="license_requirement", status="provided"),
                SimpleNamespace(topic="jurisdiction", status="provided"),
            ],
            "incorporation_location",
        ),
        (
            [
                SimpleNamespace(topic="business_activity", status="provided"),
                SimpleNamespace(topic="license_requirement", status="provided"),
                SimpleNamespace(topic="jurisdiction", status="provided"),
                SimpleNamespace(topic="incorporation_location", status="provided"),
            ],
            "budget",
        ),
    ],
)
def test_next_discovery_topic_follows_priority(qualifications, expected_topic):
    result = ConversationService._get_next_discovery_topic(qualifications)

    assert result == expected_topic


def test_budget_is_not_next_topic_before_core_discovery():
    qualifications = [
        SimpleNamespace(topic="business_activity", status="provided"),
        SimpleNamespace(topic="license_requirement", status="provided"),
    ]

    result = ConversationService._get_next_discovery_topic(qualifications)

    assert result == "jurisdiction"


def test_completed_discovery_topics_are_skipped():
    qualifications = [
        SimpleNamespace(topic="business_activity", status="provided"),
        SimpleNamespace(topic="license_requirement", status="confirmed"),
        SimpleNamespace(topic="jurisdiction", status="provided"),
    ]

    result = ConversationService._get_next_discovery_topic(qualifications)

    assert result == "incorporation_location"


def test_no_discovery_topic_when_all_qualifications_are_complete():
    qualifications = [
        SimpleNamespace(topic=topic, status="provided") for topic in DISCOVERY_TOPIC_PRIORITY
    ]

    result = ConversationService._get_next_discovery_topic(qualifications)

    assert result is None


@pytest.mark.asyncio
async def test_informational_message_does_not_repeat_discovery_question(db_session):
    discovery_service = MockDiscoveryDecisionService(
        decision=DiscoveryDecision(
            action="answer",
            reason="Customer asked an informational question.",
        )
    )

    service = ConversationService(
        session=db_session,
        discovery_decision_service=discovery_service,
    )

    conversation = SimpleNamespace(
        id=1,
        metadata_json={},
    )

    service.qualification_repository = SimpleNamespace(
        get_all=AsyncMock(
            return_value=[
                SimpleNamespace(
                    topic="business_activity",
                    status="provided",
                )
            ]
        )
    )

    history = [
        SimpleNamespace(
            role="assistant",
            content=DISCOVERY_QUESTIONS["license_requirement"],
        )
    ]

    result = await service._process_discovery_decision(
        conversation=conversation,
        latest_message="What is the difference between mainland and free zone?",
        history=history,
    )

    assert result is None
    assert discovery_service.call_count == 1


@pytest.mark.asyncio
async def test_unanswered_qualification_is_not_skipped(db_session):
    service = ConversationService.__new__(ConversationService)

    qualifications = [
        SimpleNamespace(
            topic="business_activity",
            status="provided",
        )
    ]

    result = service._get_next_discovery_topic(qualifications)

    assert result == "license_requirement"


@pytest.mark.asyncio
async def test_completed_qualification_moves_to_next_topic(db_session):
    service = ConversationService.__new__(ConversationService)

    qualifications = [
        SimpleNamespace(topic="business_activity", status="provided"),
        SimpleNamespace(topic="license_requirement", status="provided"),
    ]

    result = service._get_next_discovery_topic(qualifications)

    assert result == "jurisdiction"


def test_detects_recently_asked_discovery_question():
    question = DISCOVERY_QUESTIONS["license_requirement"]

    history = [
        SimpleNamespace(
            role="assistant",
            content=question,
        )
    ]

    result = ConversationService._was_question_asked_recently(
        history,
        question,
    )

    assert result is True


def test_does_not_flag_question_if_last_assistant_message_is_different():
    history = [
        SimpleNamespace(
            role="assistant",
            content=DISCOVERY_QUESTIONS["license_requirement"],
        ),
        SimpleNamespace(
            role="user",
            content="I am planning an e-commerce business.",
        ),
        SimpleNamespace(
            role="assistant",
            content="E-commerce businesses have several licensing options.",
        ),
    ]

    result = ConversationService._was_question_asked_recently(
        history,
        DISCOVERY_QUESTIONS["license_requirement"],
    )

    assert result is True


def test_ignores_customer_messages_when_checking_recent_question():
    history = [
        SimpleNamespace(
            role="user",
            content=DISCOVERY_QUESTIONS["license_requirement"],
        )
    ]

    result = ConversationService._was_question_asked_recently(
        history,
        DISCOVERY_QUESTIONS["license_requirement"],
    )

    assert result is False
def test_unclear_qualification_does_not_complete_discovery_topic():
    qualifications = [
        SimpleNamespace(
            topic="business_activity",
            status="provided",
        ),
        SimpleNamespace(
            topic="license_requirement",
            status="provided",
        ),
        SimpleNamespace(
            topic="jurisdiction",
            status="unclear",
        ),
    ]

    result = ConversationService._get_next_discovery_topic(qualifications)

    assert result == "jurisdiction"
def test_detects_discovery_question_after_intervening_explanation():
    question = DISCOVERY_QUESTIONS["jurisdiction"]

    history = [
        SimpleNamespace(role="assistant", content=question),
        SimpleNamespace(role="user", content="I'm not sure."),
        SimpleNamespace(
            role="assistant",
            content="Mainland and free zones have different advantages.",
        ),
    ]

    # This test describes the improved behaviour we want.
    assert ConversationService._was_question_asked_recently(
        history,
        question,
    ) is True
def test_does_not_detect_discovery_question_outside_recent_history():
    question = DISCOVERY_QUESTIONS["jurisdiction"]

    history = [
        SimpleNamespace(role="assistant", content=question),
        SimpleNamespace(role="user", content="I'm not sure."),
        SimpleNamespace(role="assistant", content="Here is an explanation."),
        SimpleNamespace(role="user", content="Okay."),
        SimpleNamespace(role="assistant", content="Anything else I can explain?"),
        SimpleNamespace(role="user", content="Tell me about costs."),
        SimpleNamespace(role="assistant", content="Here is the cost information."),
    ]

    assert ConversationService._was_question_asked_recently(
        history,
        question,
    ) is False

def make_preference_test_service():
    service = object.__new__(ConversationService)
    service.conversation_repository = SimpleNamespace(
        update_metadata=AsyncMock()
    )
    return service


@pytest.mark.asyncio
async def test_first_meeting_preferences_do_not_create_correction_history():
    service = make_preference_test_service()

    conversation = SimpleNamespace(
        id="conversation-1",
        metadata_json={"meeting_state": {}},
    )

    intent = SimpleNamespace(
        meeting_method="phone",
        preferred_datetime="2027-01-05T10:00:00+04:00",
        timezone_name="Asia/Dubai",
        is_correction=False,
    )

    await service._update_meeting_preferences(conversation, intent)

    metadata = service.conversation_repository.update_metadata.await_args.args[1]
    state = metadata["meeting_state"]

    assert state["meeting_method"] == "phone"
    assert state["preferred_datetime"] == "2027-01-05T10:00:00+04:00"
    assert state["timezone_name"] == "Asia/Dubai"
    assert state["preference_history"] == []


@pytest.mark.asyncio
async def test_changed_meeting_method_records_previous_value():
    service = make_preference_test_service()

    conversation = SimpleNamespace(
        id="conversation-1",
        metadata_json={
            "meeting_state": {
                "meeting_method": "phone",
                "preferred_datetime": "2027-01-05T10:00:00+04:00",
                "timezone_name": "Asia/Dubai",
            }
        },
    )

    intent = SimpleNamespace(
        meeting_method="google_meet",
        preferred_datetime=None,
        timezone_name=None,
        is_correction=True,
    )

    await service._update_meeting_preferences(conversation, intent)

    metadata = service.conversation_repository.update_metadata.await_args.args[1]
    state = metadata["meeting_state"]

    assert state["meeting_method"] == "google_meet"
    assert len(state["preference_history"]) == 1
    assert state["preference_history"][0] == {
        "field": "meeting_method",
        "previous_value": "phone",
        "new_value": "google_meet",
        "is_correction": True,
        "source": "customer_message",
    }


@pytest.mark.asyncio
async def test_unchanged_meeting_preferences_do_not_create_history():
    service = make_preference_test_service()

    conversation = SimpleNamespace(
        id="conversation-1",
        metadata_json={
            "meeting_state": {
                "meeting_method": "phone",
                "preferred_datetime": "2027-01-05T10:00:00+04:00",
                "timezone_name": "Asia/Dubai",
                "preference_history": [],
            }
        },
    )

    intent = SimpleNamespace(
        meeting_method="phone",
        preferred_datetime="2027-01-05T10:00:00+04:00",
        timezone_name="Asia/Dubai",
        is_correction=False,
    )

    await service._update_meeting_preferences(conversation, intent)

    metadata = service.conversation_repository.update_metadata.await_args.args[1]

    assert metadata["meeting_state"]["preference_history"] == []


@pytest.mark.asyncio
async def test_changed_datetime_preserves_previous_preference():
    service = make_preference_test_service()

    conversation = SimpleNamespace(
        id="conversation-1",
        metadata_json={
            "meeting_state": {
                "meeting_method": "phone",
                "preferred_datetime": "2027-01-05T10:00:00+04:00",
                "timezone_name": "Asia/Dubai",
                "preference_history": [],
            }
        },
    )

    intent = SimpleNamespace(
        meeting_method=None,
        preferred_datetime="2027-01-06T11:00:00+04:00",
        timezone_name=None,
        is_correction=True,
    )

    await service._update_meeting_preferences(conversation, intent)

    metadata = service.conversation_repository.update_metadata.await_args.args[1]
    state = metadata["meeting_state"]

    assert state["preferred_datetime"] == "2027-01-06T11:00:00+04:00"
    assert len(state["preference_history"]) == 1
    assert state["preference_history"][0]["previous_value"] == (
        "2027-01-05T10:00:00+04:00"
    )
    assert state["preference_history"][0]["new_value"] == (
        "2027-01-06T11:00:00+04:00"
    )
    assert state["preference_history"][0]["is_correction"] is True
