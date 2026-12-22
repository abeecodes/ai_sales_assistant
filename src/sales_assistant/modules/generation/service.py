
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import LLMProviderFactory
from sales_assistant.infrastructure.llm.schemas import LLMRequest

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    AssembledContext,
)

from sales_assistant.modules.retrieval.pipeline import RetrievalPipeline

from sales_assistant.modules.generation.prompt_builder import PromptBuilder

from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
    GenerationResponse,
    SourceReference,
)


class RetrievalPipelineProtocol(Protocol):
    """
    Interface shared by standard and query-enhanced pipelines.
    """

    async def run(
        self,
        request: RetrievalRequest,
    ) -> AssembledContext:
        ...


class GenerationService:
    """
    Provider-independent AI generation service.

    Coordinates retrieval, prompt construction and LLM generation.
    """

    def __init__(
        self,
        session: AsyncSession | None = None,
        provider: BaseLLMProvider | None = None,
        retrieval_pipeline: RetrievalPipelineProtocol | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:

        if retrieval_pipeline is None and session is None:
            raise ValueError(
                "A database session is required when no "
                "retrieval pipeline is provided."
            )

        self.retrieval_pipeline = (
            retrieval_pipeline
            if retrieval_pipeline is not None
            else RetrievalPipeline(session=session)
        )

        self.provider = provider or LLMProviderFactory.create()

        self.prompt_builder = prompt_builder or PromptBuilder()

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        # Step 1: Retrieve and assemble relevant knowledge.
        context = await self.retrieval_pipeline.run(
            request.to_retrieval_request()
        )

        # Step 2: Do not generate unsupported answers.
        if not context.context_text.strip():
            return GenerationResponse(
                query=request.query,
                answer=(
                    "I don't currently have enough verified "
                    "information to answer that question confidently. "
                    "Could you provide a little more detail?"
                ),
                retrieval_chunks=0,
                context_blocks=0,
            )

        # Step 3: Build provider-independent messages.
        messages = self.prompt_builder.build(
            query=request.query,
            context=context,
        )

        # Step 4: Send the request to the selected provider.
        llm_response = await self.provider.generate(
            LLMRequest(
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        )

        # Step 5: Extract unique source references.
        sources = []
        seen_sources = set()

        for block in context.blocks:

            source_key = (
                block.source_url,
                block.document_version_id,
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            sources.append(
                SourceReference(
                    document_title=block.document_title,
                    source_url=block.source_url,
                    document_version_id=str(
                        block.document_version_id
                    ),
                    chunk_indices=block.chunk_indices,
                )
            )

        # Step 6: Return a structured response.
        return GenerationResponse(
            query=request.query,
            answer=llm_response.content,
            provider=llm_response.provider,
            model=llm_response.model,
            sources=sources,
            retrieval_chunks=context.total_chunks,
            context_blocks=context.total_blocks,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            finish_reason=llm_response.finish_reason,
        )

    async def close(self) -> None:
        await self.provider.close()
