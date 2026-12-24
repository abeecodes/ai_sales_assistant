
from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.llm.schemas import ChatMessage
from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    MessageRepository,
    QualificationRepository,
)

from sales_assistant.modules.conversation.qualification_extractor import (
    QualificationExtractor,
)

from sales_assistant.modules.conversation.schemas import (
    ConversationCreateRequest,
    ConversationHistoryResponse,
    ConversationMessageRequest,
    ConversationMessageResponse,
    ConversationQualificationResponse,
    ConversationResponse,
    ConversationStateResponse,
)

from sales_assistant.modules.generation.schemas import GenerationRequest
from sales_assistant.modules.generation.service import GenerationService


class ConversationService:
    """
    Orchestrates customer conversations, qualification extraction,
    conversation persistence and RAG-based response generation.

    The service owns database transaction boundaries.

    Injected LLM services are not closed unless they were created
    internally by this service.
    """

    def __init__(
        self,
        session: AsyncSession,
        qualification_extractor: QualificationExtractor | None = None,
        generation_service: GenerationService | None = None,
        history_limit: int = 20,
    ) -> None:

        if history_limit < 1:
            raise ValueError("history_limit must be at least 1.")

        self.session = session
        self.history_limit = history_limit

        self.conversation_repository = ConversationRepository(session)
        self.message_repository = MessageRepository(session)
        self.qualification_repository = QualificationRepository(session)

        self._owns_extractor = qualification_extractor is None
        self._owns_generation_service = generation_service is None

        self.qualification_extractor = (
            qualification_extractor or QualificationExtractor()
        )

        self.generation_service = (
            generation_service or GenerationService(session=session)
        )

    async def start_conversation(
        self,
        request: ConversationCreateRequest | None = None,
    ) -> ConversationStateResponse:
        """
        Create a new conversation and initialise its qualification topics.
        """

        request = request or ConversationCreateRequest()

        try:
            conversation = await self.conversation_repository.create(
                channel=request.channel,
                current_stage="initial",
                metadata_json=request.metadata,
            )

            await self.qualification_repository.initialize_defaults(
                conversation.id
            )

            await self.session.commit()

            return await self._build_state(conversation.id)

        except Exception:
            await self.session.rollback()
            raise

    async def process_message(
        self,
        request: ConversationMessageRequest,
    ) -> ConversationResponse:
        """
        Process a customer message.

        Flow:
        1. Load or create conversation.
        2. Retrieve conversation history.
        3. Persist customer message.
        4. Extract qualification information.
        5. Update qualification records.
        6. Generate RAG response.
        7. Persist assistant response.
        8. Return response and conversation state.

        The customer message is committed before LLM processing so
        that it is not lost if an LLM operation fails.
        """

        try:
            # --------------------------------------------------
            # 1. Load or create conversation
            # --------------------------------------------------

            if request.conversation_id is None:

                conversation = await self.conversation_repository.create(
                    channel=request.channel,
                    current_stage="initial",
                )

                await self.qualification_repository.initialize_defaults(
                    conversation.id
                )

            else:

                conversation = (
                    await self.conversation_repository.get_active(
                        request.conversation_id
                    )
                )

                if conversation is None:
                    raise ValueError(
                        "Conversation does not exist or is not active."
                    )

            conversation_id = conversation.id

            # --------------------------------------------------
            # 2. Load previous conversation history
            # --------------------------------------------------

            previous_messages = await self.message_repository.get_history(
                conversation_id,
                limit=self.history_limit,
            )

            history = self._convert_history(previous_messages)

            # --------------------------------------------------
            # 3. Save customer message
            # --------------------------------------------------

            customer_message = await self.message_repository.create(
                conversation_id=conversation_id,
                role="customer",
                content=request.message.strip(),
            )

            await self.conversation_repository.touch(conversation_id)

            # Commit customer message separately.
            await self.session.commit()

            # --------------------------------------------------
            # 4. Extract qualification information
            # --------------------------------------------------

            extracted_qualifications = (
                await self.qualification_extractor.extract(
                    latest_message=request.message,
                    history=history,
                    source_message_id=customer_message.id,
                )
            )

            # --------------------------------------------------
            # 5. Update qualification records
            # --------------------------------------------------

            for extracted in extracted_qualifications:

                existing = (
                    await self.qualification_repository.get_by_topic(
                        conversation_id=conversation_id,
                        topic=extracted.topic,
                    )
                )

                # Never overwrite a confirmed qualification with
                # uncertain or merely provided information.
                if (
                    existing is not None
                    and existing.status == "confirmed"
                    and extracted.status != "confirmed"
                ):
                    continue

                await self.qualification_repository.upsert(
                    conversation_id=conversation_id,
                    topic=extracted.topic,
                    value=extracted.value,
                    status=extracted.status,
                    confidence_score=extracted.confidence_score,
                    source_message_id=customer_message.id,
                )

            # --------------------------------------------------
            # 6. Generate customer-facing response using RAG
            # --------------------------------------------------

            generation_response = await self.generation_service.generate(
                GenerationRequest(
                    query=request.message,
                )
            )

            # --------------------------------------------------
            # 7. Persist assistant response
            # --------------------------------------------------

            assistant_message = await self.message_repository.create(
                conversation_id=conversation_id,
                role="assistant",
                content=generation_response.answer,
                message_metadata={
                    "provider": generation_response.provider,
                    "model": generation_response.model,
                    "retrieval_chunks": generation_response.retrieval_chunks,
                    "context_blocks": generation_response.context_blocks,
                },
            )

            await self.conversation_repository.touch(conversation_id)

            await self.session.commit()

            # --------------------------------------------------
            # 8. Build final response
            # --------------------------------------------------

            state = await self._build_state(conversation_id)

            return ConversationResponse(
                conversation_id=conversation_id,
                customer_message=ConversationMessageResponse.model_validate(
                    customer_message
                ),
                assistant_message=ConversationMessageResponse.model_validate(
                    assistant_message
                ),
                state=state,
            )

        except Exception:
            await self.session.rollback()
            raise

    async def get_conversation(
        self,
        conversation_id: UUID,
    ) -> ConversationStateResponse:
        """
        Retrieve the current conversation state.
        """

        conversation = await self.conversation_repository.get_by_id(
            conversation_id
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        return await self._build_state(conversation_id)

    async def get_history(
        self,
        conversation_id: UUID,
        limit: int | None = None,
    ) -> ConversationHistoryResponse:
        """
        Retrieve conversation messages and qualification information.
        """

        conversation = await self.conversation_repository.get_by_id(
            conversation_id
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        messages = await self.message_repository.get_history(
            conversation_id,
            limit=limit,
        )

        qualifications = (
            await self.qualification_repository.get_all(conversation_id)
        )

        return ConversationHistoryResponse(
            conversation_id=conversation.id,
            status=conversation.status,
            current_stage=conversation.current_stage,
            messages=[
                ConversationMessageResponse.model_validate(message)
                for message in messages
            ],
            qualifications=[
                ConversationQualificationResponse.model_validate(item)
                for item in qualifications
            ],
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )

    async def _build_state(
        self,
        conversation_id: UUID,
    ) -> ConversationStateResponse:
        """
        Construct the current qualification state.
        """

        conversation = await self.conversation_repository.get_by_id(
            conversation_id
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        qualifications = (
            await self.qualification_repository.get_all(conversation_id)
        )

        missing_topics = await self.qualification_repository.get_missing(
            conversation_id
        )

        total_topics = 6
        completed_topics = total_topics - len(missing_topics)

        completion_percentage = (
            completed_topics / total_topics
        ) * 100

        return ConversationStateResponse(
            conversation_id=conversation.id,
            status=conversation.status,
            current_stage=conversation.current_stage,
            qualifications=[
                ConversationQualificationResponse.model_validate(item)
                for item in qualifications
            ],
            missing_topics=missing_topics,
            completion_percentage=round(completion_percentage, 2),
        )

    @staticmethod
    def _convert_history(
        messages: list,
    ) -> list[ChatMessage]:
        """
        Convert stored conversation messages into LLM messages.

        Database role 'customer' maps to LLM role 'user'.
        """

        converted = []

        for message in messages:

            if message.role == "customer":
                role = "user"

            elif message.role == "assistant":
                role = "assistant"

            else:
                role = "system"

            converted.append(
                ChatMessage(
                    role=role,
                    content=message.content,
                )
            )

        return converted

    async def close(self) -> None:
        """
        Close only LLM services created internally by this service.
        """

        if self._owns_extractor:
            await self.qualification_extractor.close()

        if self._owns_generation_service:
            await self.generation_service.close()
