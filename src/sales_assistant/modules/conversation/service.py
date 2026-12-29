from __future__ import annotations

import logging
from datetime import datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.cache.redis_client import redis_client
from sales_assistant.infrastructure.cache.redis_conversation_repository import (
    RedisConversationRepository,
)
from sales_assistant.infrastructure.database.repositories import (
    ConversationRepository,
    MessageRepository,
    QualificationRepository,
)
from sales_assistant.infrastructure.database.repositories.qualification_history_repository import (
    QualificationHistoryRepository,
)
from sales_assistant.infrastructure.llm.schemas import ChatMessage
from sales_assistant.modules.conversation.customer_information_extractor import (
    CustomerInformationExtractor,
)
from sales_assistant.modules.conversation.customer_information_service import (
    CustomerInformationService,
)
from sales_assistant.modules.conversation.lead_management_service import (
    LeadManagementService,
)
from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)
from sales_assistant.modules.conversation.meeting_intent_extractor import (
    MeetingIntentExtractor,
)
from sales_assistant.modules.conversation.memory_schemas import (
    ConversationMemory,
    MemoryMessage,
    MemoryQualification,
)
from sales_assistant.modules.conversation.qualification_extractor import (
    QualificationExtractor,
)
from sales_assistant.modules.conversation.qualification_resolver import (
    QualificationResolver,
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

logger = logging.getLogger(__name__)


class ConversationService:
    """
    Orchestrates customer conversations, qualification extraction,
    conversation persistence and RAG-based response generation.

    The service owns database transaction boundaries.

    Injected LLM services are not closed unless they were created
    internally by this service.
    """

    @staticmethod
    def _recalculate_memory_topics(memory: ConversationMemory) -> None:
        all_topics = {
            "budget",
            "business_activity",
            "license_requirement",
            "jurisdiction",
            "incorporation_location",
            "expected_start_timeline",
        }

        completed_statuses = {"provided", "confirmed"}

        completed_topics = {
            qualification.topic
            for qualification in memory.qualifications
            if qualification.status in completed_statuses
        }

        memory.completed_topics = sorted(completed_topics)
        memory.missing_topics = sorted(all_topics - completed_topics)

        memory.completion_percentage = len(completed_topics) / len(all_topics) * 100

    def __init__(
        self,
        session: AsyncSession,
        qualification_extractor: QualificationExtractor | None = None,
        generation_service: GenerationService | None = None,
        history_limit: int = 20,
        customer_information_extractor: CustomerInformationExtractor | None = None,
        customer_information_service: CustomerInformationService | None = None,
        meeting_intent_extractor: MeetingIntentExtractor | None = None,
    ) -> None:

        if history_limit < 1:
            raise ValueError("history_limit must be at least 1.")

        self.session = session
        self.history_limit = history_limit

        self.conversation_repository = ConversationRepository(session)
        self.message_repository = MessageRepository(session)
        self.qualification_repository = QualificationRepository(session)
        self.qualification_history_repository = QualificationHistoryRepository(session)

        self._owns_extractor = qualification_extractor is None
        self._owns_generation_service = generation_service is None

        self.qualification_extractor = qualification_extractor or QualificationExtractor()
        self._owns_customer_information_extractor = customer_information_extractor is None

        self.customer_information_extractor = (
            customer_information_extractor or CustomerInformationExtractor()
        )

        self.customer_information_service = (
            customer_information_service or CustomerInformationService(session)
        )
        self.qualification_resolver = QualificationResolver()
        self.generation_service = generation_service or GenerationService(session=session)
        self.lead_management_service = LeadManagementService(session)
        self._owns_meeting_intent_extractor = meeting_intent_extractor is None

        self.meeting_intent_extractor = meeting_intent_extractor or MeetingIntentExtractor()

        self.meeting_handoff_service = MeetingHandoffService(session)
        try:
            self.redis_repository: RedisConversationRepository | None = RedisConversationRepository(
                redis_client.get_client()
            )
        except RuntimeError:
            logger.warning("Redis is not initialized. Conversation service will use PostgreSQL.")
            self.redis_repository = None

    async def _get_or_hydrate_memory(
        self,
        conversation,
    ) -> ConversationMemory | None:
        """
        Return valid cached conversation memory or rebuild it from PostgreSQL.

        PostgreSQL remains the source of truth for messages,
        qualifications, conversation status and stage.
        """
        if self.redis_repository is None:
            return None

        conversation_id = conversation.id

        try:
            cached_memory = await self.redis_repository.get_memory(conversation_id)
        except Exception:
            logger.exception(
                "Could not read Redis memory. conversation_id=%s",
                conversation_id,
            )
            cached_memory = None

        # Read authoritative PostgreSQL state.
        latest_message = await self.message_repository.get_latest(conversation_id)

        qualifications = await self.qualification_repository.get_all(conversation_id)

        database_latest_id = latest_message.id if latest_message is not None else None

        if cached_memory is not None:
            cached_latest_id = (
                cached_memory.messages[-1].message_id if cached_memory.messages else None
            )

            cached_qualifications = {item.topic: item for item in cached_memory.qualifications}

            qualifications_match = len(cached_qualifications) == len(qualifications)

            if qualifications_match:
                for item in qualifications:
                    cached_item = cached_qualifications.get(item.topic)

                    if cached_item is None:
                        qualifications_match = False
                        break

                    database_confidence = (
                        float(item.confidence_score) if item.confidence_score is not None else 0.0
                    )

                    if (
                        cached_item.value != item.value
                        or cached_item.status != item.status
                        or cached_item.confidence_score != database_confidence
                        or cached_item.source_message_id != item.source_message_id
                    ):
                        qualifications_match = False
                        break

            cache_is_valid = (
                cached_latest_id == database_latest_id
                and cached_memory.status == conversation.status
                and cached_memory.current_stage == conversation.current_stage
                and qualifications_match
            )

            if cache_is_valid:
                return cached_memory

        # Cache is missing or stale: rebuild from PostgreSQL.
        messages = await self.message_repository.get_history(
            conversation_id,
            limit=self.history_limit,
        )

        memory = ConversationMemory(
            conversation_id=conversation_id,
            status=conversation.status,
            current_stage=conversation.current_stage,
            messages=[
                MemoryMessage(
                    role=message.role,
                    content=message.content,
                    message_id=message.id,
                    created_at=message.created_at,
                    message_metadata=message.message_metadata or {},
                )
                for message in messages
            ],
            qualifications=[
                MemoryQualification(
                    topic=item.topic,
                    value=item.value,
                    status=item.status,
                    confidence_score=(
                        float(item.confidence_score) if item.confidence_score is not None else 0.0
                    ),
                    source_message_id=item.source_message_id,
                    updated_at=item.updated_at,
                )
                for item in qualifications
            ],
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )
        self._recalculate_memory_topics(memory)

        try:
            if cached_memory is None:
                await self.redis_repository.save_memory_if_absent(memory)

            else:
                await self.redis_repository.replace_memory_if_unchanged(
                    conversation_id=conversation_id,
                    expected_memory=cached_memory,
                    replacement_memory=memory,
                )

        except Exception:
            logger.exception(
                "Could not hydrate Redis memory. conversation_id=%s",
                conversation_id,
            )
        logger.warning(
            "HYDRATED MEMORY: status=%s stage=%s",
            memory.status,
            memory.current_stage,
        )

        logger.warning(
            "CONVERSATION DB: status=%s stage=%s",
            conversation.status,
            conversation.current_stage,
        )
        # Always return the memory rebuilt from PostgreSQL.
        # A failed cache replacement must never cause stale data
        # to be returned to the caller.
        return memory

    async def _cache_message(
        self,
        conversation_id: UUID,
        message,
    ) -> None:
        if self.redis_repository is None:
            return

        try:
            await self.redis_repository.append_message(
                conversation_id,
                MemoryMessage(
                    role=message.role,
                    content=message.content,
                    message_id=message.id,
                    created_at=message.created_at,
                    message_metadata=message.message_metadata or {},
                ),
            )
        except Exception:
            logger.exception(
                "Failed to cache conversation message. conversation_id=%s",
                conversation_id,
            )

    async def _cache_qualification(
        self,
        conversation_id: UUID,
        qualification,
    ) -> None:
        if self.redis_repository is None:
            return

        try:
            await self.redis_repository.update_qualification(
                conversation_id,
                MemoryQualification(
                    topic=qualification.topic,
                    value=qualification.value,
                    status=qualification.status,
                    confidence_score=(
                        float(qualification.confidence_score)
                        if qualification.confidence_score is not None
                        else 0.0
                    ),
                    source_message_id=qualification.source_message_id,
                    updated_at=qualification.updated_at,
                ),
            )
        except Exception:
            logger.exception(
                "Failed to cache qualification. conversation_id=%s topic=%s",
                conversation_id,
                qualification.topic,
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

            await self.qualification_repository.initialize_defaults(conversation.id)

            await self.session.commit()
            await self._get_or_hydrate_memory(conversation)
            return await self._build_state(conversation.id)

        except Exception:
            await self.session.rollback()
            raise

    @staticmethod
    def _parse_meeting_datetime(
        value: str | None,
        timezone_name: str | None,
    ) -> datetime | None:
        """
        Parse an ISO-8601 meeting datetime.

        Natural-language expressions are not converted here.
        They must first be resolved into a precise datetime.
        """

        if not value:
            return None

        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            if not timezone_name:
                return None

            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
            except Exception:
                return None

        return parsed

    async def _process_meeting_intent(
        self,
        *,
        conversation,
        latest_message: str,
        history: list[ChatMessage],
    ) -> str | None:
        """
        Maintain meeting intent and preferences across messages.

        Returns a customer-facing response override when
        the conversation requires a meeting-related response.
        """

        extracted = await self.meeting_intent_extractor.extract(
            latest_message=latest_message,
            history=history,
        )

        if extracted.confidence_score < 0.70:
            return None

        metadata = dict(conversation.metadata_json or {})
        meeting_state = dict(metadata.get("meeting_state", {}))

        intent = extracted.intent

        if intent == "consultation_interest":
            meeting_state["consultation_interest"] = True

            metadata["meeting_state"] = meeting_state

            await self.conversation_repository.update_metadata(
                conversation.id,
                metadata,
            )

            await self.conversation_repository.update_stage(
                conversation.id,
                "consultation_offered",
            )

            await self.session.commit()

            return (
                "I'd be happy to arrange a one-to-one consultation "
                "with our InZone team. Would you like me to arrange one?"
            )

        if intent == "consultation_rejection":
            meeting_state["consultation_accepted"] = False
            meeting_state["consultation_rejected"] = True

            metadata["meeting_state"] = meeting_state

            await self.conversation_repository.update_metadata(
                conversation.id,
                metadata,
            )

            await self.session.commit()

            return "No problem. We can continue discussing your business setup requirements here."

        if intent == "consultation_acceptance":
            meeting_state["consultation_accepted"] = True
            meeting_state["consultation_rejected"] = False

            await self.conversation_repository.update_stage(
                conversation.id,
                "consultation_accepted",
            )

        if extracted.meeting_method is not None:
            meeting_state["meeting_method"] = extracted.meeting_method

        if extracted.preferred_datetime is not None:
            meeting_state["preferred_datetime"] = extracted.preferred_datetime

        if extracted.timezone_name is not None:
            meeting_state["timezone_name"] = extracted.timezone_name

        metadata["meeting_state"] = meeting_state

        await self.conversation_repository.update_metadata(
            conversation.id,
            metadata,
        )

        await self.session.commit()

        if intent == "meeting_cancellation":
            meeting_id = meeting_state.get("meeting_id") or dict(
                metadata.get("sales_handoff", {})
            ).get("meeting_id")

            if meeting_id:
                try:
                    await self.meeting_handoff_service.meeting_service.cancel_meeting(
                        UUID(str(meeting_id))
                    )
                    await self.session.commit()

                    meeting_state["meeting_status"] = "cancelled"
                    meeting_state["meeting_id"] = str(meeting_id)

                    metadata["meeting_state"] = meeting_state

                    await self.conversation_repository.update_metadata(
                        conversation.id,
                        metadata,
                    )

                    await self.session.commit()

                except ValueError:
                    await self.session.rollback()
                    return (
                        "I couldn't cancel that meeting request. "
                        "Please let me know if you'd like the InZone "
                        "team to assist."
                    )

            return "Your meeting cancellation request has been processed."

        if not meeting_state.get("consultation_accepted"):
            return None

        meeting_method = meeting_state.get("meeting_method")
        datetime_expression = meeting_state.get("preferred_datetime")
        timezone_name = meeting_state.get("timezone_name", "Asia/Dubai")

        if not meeting_method:
            return "Certainly. Would you prefer a phone call or a Google Meet consultation?"

        if not datetime_expression:
            return (
                "Great. What date and time would work best for you? "
                "Please mention UAE time if possible."
            )

        preferred_datetime = self._parse_meeting_datetime(
            datetime_expression,
            timezone_name,
        )

        if preferred_datetime is None:
            return (
                "Could you confirm the exact calendar date and time "
                "for the consultation? Please specify UAE time."
            )

        # Re-fetch the conversation to get the latest CRM links.
        refreshed_conversation = await self.conversation_repository.get_by_id(conversation.id)

        if refreshed_conversation is None:
            raise ValueError("Conversation not found.")

        customer_id = refreshed_conversation.customer_id

        if customer_id is None:
            return (
                "Before I submit the consultation request, "
                "could you share your name and either your email "
                "address or phone number?"
            )

        meeting = await self.meeting_handoff_service.request_sales_consultation(
            conversation_id=conversation.id,
            customer_id=customer_id,
            lead_id=refreshed_conversation.lead_id,
            preferred_datetime=preferred_datetime,
            meeting_method=meeting_method,
            timezone_name=timezone_name,
        )

        meeting_state["meeting_id"] = str(meeting.id)
        meeting_state["meeting_status"] = meeting.status
        meeting_state["meeting_requested"] = True

        metadata["meeting_state"] = meeting_state

        await self.conversation_repository.update_metadata(
            conversation.id,
            metadata,
        )

        await self.session.commit()

        return (
            "Your consultation request has been submitted to the "
            "InZone team. The team will confirm the meeting details."
        )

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

                await self.qualification_repository.initialize_defaults(conversation.id)

            else:
                conversation = await self.conversation_repository.get_active(
                    request.conversation_id
                )

                if conversation is None:
                    raise ValueError("Conversation does not exist or is not active.")

            conversation_id = conversation.id

            # --------------------------------------------------
            # 2. Load conversation memory
            # --------------------------------------------------

            memory = await self._get_or_hydrate_memory(conversation)

            if memory is not None:
                history = self._convert_history(memory.messages)
            else:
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
            await self._cache_message(
                conversation_id,
                customer_message,
            )

            # --------------------------------------------------
            # 4. Extract and persist customer information
            # --------------------------------------------------

            extracted_customer_information = await self.customer_information_extractor.extract(
                latest_message=request.message,
                history=history,
            )

            if extracted_customer_information:
                customer = await self.customer_information_service.process_information(
                    conversation_id=conversation_id,
                    information=extracted_customer_information,
                    source="conversation_extraction",
                )

                # Persist customer information independently of qualification extraction.
                await self.session.commit()

                if customer is not None:
                    logger.info(
                        "Customer information processed. "
                        "conversation_id=%s customer_id=%s extracted_fields=%s",
                        conversation_id,
                        customer.id,
                        len(extracted_customer_information),
                    )
            # --------------------------------------------------
            # 4. Extract qualification information
            # --------------------------------------------------

            extracted_qualifications = await self.qualification_extractor.extract(
                latest_message=request.message,
                history=history,
                source_message_id=customer_message.id,
            )

            # --------------------------------------------------
            # 5. Resolve, update and audit qualifications
            # --------------------------------------------------

            updated_qualifications = []

            for extracted in extracted_qualifications:
                existing = await self.qualification_repository.get_by_topic(
                    conversation_id=conversation_id,
                    topic=extracted.topic,
                )

                resolved = self.qualification_resolver.resolve(
                    existing=existing,
                    incoming=extracted,
                )

                # Ignore rejected or low-confidence information.
                if resolved is None:
                    continue

                # Capture old values BEFORE updating the ORM object.
                previous_value = existing.value if existing is not None else None
                previous_status = existing.status if existing is not None else None

                qualification_changed = (
                    existing is None
                    or previous_value != resolved.value
                    or previous_status != resolved.status
                )
                qualification = await self.qualification_repository.upsert(
                    conversation_id=conversation_id,
                    topic=resolved.topic,
                    value=resolved.value,
                    status=resolved.status,
                    confidence_score=resolved.confidence_score,
                    source_message_id=customer_message.id,
                    allow_confirmed_correction=(
                        existing is not None
                        and existing.status == "confirmed"
                        and resolved.is_correction
                    ),
                )

                # Record only actual qualification changes.
                if qualification_changed:
                    await self.qualification_history_repository.create(
                        qualification_id=qualification.id,
                        conversation_id=conversation_id,
                        source_message_id=customer_message.id,
                        previous_value=previous_value,
                        new_value=resolved.value,
                        previous_status=previous_status,
                        new_status=resolved.status,
                        confidence_score=resolved.confidence_score,
                        is_correction=resolved.is_correction,
                    )

                updated_qualifications.append(qualification)

            # Commit qualification updates and audit records together.
            await self.session.commit()
            # Synchronise business qualifications to the lead

            await self.lead_management_service.sync_conversation_qualifications(conversation_id)

            await self.session.commit()

            # Update Redis only after successful database commit.
            for qualification in updated_qualifications:
                await self._cache_qualification(
                    conversation_id,
                    qualification,
                )
            # --------------------------------------------------
            # Meeting intent and handoff processing
            # --------------------------------------------------

            meeting_response = await self._process_meeting_intent(
                conversation=conversation,
                latest_message=request.message,
                history=history,
            )
            # --------------------------------------------------
            # 6. Generate customer-facing response using RAG
            # --------------------------------------------------

            if meeting_response is not None:
                response_content = meeting_response

                generation_metadata = {
                    "response_type": "meeting_orchestration",
                }

            else:
                generation_response = await self.generation_service.generate(
                    GenerationRequest(
                        query=request.message,
                    )
                )

                response_content = generation_response.answer

                generation_metadata = {
                    "provider": generation_response.provider,
                    "model": generation_response.model,
                    "retrieval_chunks": generation_response.retrieval_chunks,
                    "context_blocks": generation_response.context_blocks,
                }

            # --------------------------------------------------
            # 7. Persist assistant response
            # --------------------------------------------------

            assistant_message = await self.message_repository.create(
                conversation_id=conversation_id,
                role="assistant",
                content=response_content,
                message_metadata=generation_metadata,
            )

            await self.conversation_repository.touch(conversation_id)

            await self.session.commit()

            await self._cache_message(
                conversation_id,
                assistant_message,
            )

            # --------------------------------------------------
            # 8. Build final response
            # --------------------------------------------------

            state = await self._build_state(conversation_id)

            return ConversationResponse(
                conversation_id=conversation_id,
                customer_message=ConversationMessageResponse.model_validate(customer_message),
                assistant_message=ConversationMessageResponse.model_validate(assistant_message),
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

        conversation = await self.conversation_repository.get_by_id(conversation_id)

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

        conversation = await self.conversation_repository.get_by_id(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        messages = await self.message_repository.get_history(
            conversation_id,
            limit=limit,
        )

        qualifications = await self.qualification_repository.get_all(conversation_id)

        return ConversationHistoryResponse(
            conversation_id=conversation.id,
            status=conversation.status,
            current_stage=conversation.current_stage,
            messages=[ConversationMessageResponse.model_validate(message) for message in messages],
            qualifications=[
                ConversationQualificationResponse.model_validate(item) for item in qualifications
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

        conversation = await self.conversation_repository.get_by_id(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        qualifications = await self.qualification_repository.get_all(conversation_id)

        missing_topics = await self.qualification_repository.get_missing(conversation_id)

        total_topics = 6
        completed_topics = total_topics - len(missing_topics)

        completion_percentage = (completed_topics / total_topics) * 100

        return ConversationStateResponse(
            conversation_id=conversation.id,
            status=conversation.status,
            current_stage=conversation.current_stage,
            qualifications=[
                ConversationQualificationResponse.model_validate(item) for item in qualifications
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
        if self._owns_customer_information_extractor:
            await self.customer_information_extractor.close()
        if self._owns_meeting_intent_extractor:
            await self.meeting_intent_extractor.close()
