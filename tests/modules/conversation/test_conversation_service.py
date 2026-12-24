
from uuid import uuid4

import pytest

from sales_assistant.modules.conversation.schemas import (
    ConversationCreateRequest,
    ConversationMessageRequest,
    QualificationData,
)

from sales_assistant.modules.conversation.service import ConversationService

from sales_assistant.modules.generation.schemas import GenerationResponse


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
            item.model_copy(
                update={"source_message_id": source_message_id}
            )
            for item in self.qualifications
        ]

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


@pytest.mark.asyncio
async def test_start_conversation(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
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

    generator = MockGenerationService(
        answer="You can establish an e-commerce business in Dubai."
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=generator,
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

    budget = next(
        item
        for item in result.state.qualifications
        if item.topic == "budget"
    )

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
    )

    initial = await service.start_conversation()

    result = await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="I want to establish a business in Dubai.",
        )
    )

    assert result.conversation_id == initial.conversation_id

    assert extractor.last_message == (
        "I want to establish a business in Dubai."
    )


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

    budget = next(
        item
        for item in result.state.qualifications
        if item.topic == "budget"
    )

    assert budget.value == "AED 75000"
    assert budget.status == "confirmed"


@pytest.mark.asyncio
async def test_get_conversation_history(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
    )

    initial = await service.start_conversation()

    await service.process_message(
        ConversationMessageRequest(
            conversation_id=initial.conversation_id,
            message="I want to start a business.",
        )
    )

    history = await service.get_history(
        initial.conversation_id
    )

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
    )

    with pytest.raises(ValueError, match="Conversation not found"):
        await service.get_conversation(uuid4())


@pytest.mark.asyncio
async def test_reject_inactive_conversation(db_session):

    service = ConversationService(
        session=db_session,
        qualification_extractor=MockQualificationExtractor(),
        generation_service=MockGenerationService(),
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

    extractor = MockQualificationExtractor(
        should_fail=True
    )

    service = ConversationService(
        session=db_session,
        qualification_extractor=extractor,
        generation_service=MockGenerationService(),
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
    conversations = await service.conversation_repository.list_recent(
        limit=10
    )

    assert len(conversations) >= 1

    conversation = conversations[0]

    messages = await service.message_repository.get_history(
        conversation.id
    )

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

    conversations = await service.conversation_repository.list_recent(
        limit=10
    )

    conversation = conversations[0]

    messages = await service.message_repository.get_history(
        conversation.id
    )

    assert len(messages) == 1
    assert messages[0].role == "customer"
