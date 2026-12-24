
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
)

from sales_assistant.modules.generation.service import (
    GenerationService,
)

from sales_assistant.modules.retrieval.schemas import (
    AssembledContext,
    ContextBlock,
)

from sales_assistant.infrastructure.llm.schemas import (
    LLMResponse,
)


@pytest.fixture
def sample_context():

    block = ContextBlock(
        document_id=uuid4(),
        document_version_id=uuid4(),
        document_title="Mainland Company Formation",
        source_url="https://www.inzone.ae/product/dubai-mainland-company-formation/",
        chunk_ids=[uuid4(), uuid4()],
        chunk_indices=[0, 1],
        content="Mainland companies require a suitable business license.",
        similarity_score=0.85,
    )

    return AssembledContext(
        query="What is required for mainland setup?",
        total_chunks=2,
        total_blocks=1,
        context_text=(
            "Source: Mainland Company Formation\n"
            "Content:\n"
            "Mainland companies require a suitable business license."
        ),
        blocks=[block],
    )


@pytest.fixture
def mock_dependencies(sample_context):

    retrieval_pipeline = Mock()
    retrieval_pipeline.run = AsyncMock(
        return_value=sample_context
    )

    provider = Mock()
    provider.generate = AsyncMock(
        return_value=LLMResponse(
            content=(
                "A mainland company needs an appropriate "
                "business license."
            ),
            provider="groq",
            model="test-model",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )
    )
    provider.close = AsyncMock()

    return retrieval_pipeline, provider


@pytest.mark.asyncio
async def test_generation_service_returns_grounded_response(
    mock_dependencies,
):

    retrieval_pipeline, provider = mock_dependencies

    service = GenerationService(
        retrieval_pipeline=retrieval_pipeline,
        provider=provider,
    )

    request = GenerationRequest(
        query="What is required for mainland setup?"
    )

    response = await service.generate(request)

    assert response.provider == "groq"
    assert response.model == "test-model"
    assert "business license" in response.answer
    assert response.retrieval_chunks == 2
    assert response.context_blocks == 1
    assert len(response.sources) == 1

    retrieval_pipeline.run.assert_awaited_once()
    provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_generation_service_does_not_call_llm_without_context(
    mock_dependencies,
):

    retrieval_pipeline, provider = mock_dependencies

    retrieval_pipeline.run.return_value = AssembledContext(
        query="Unknown question",
        total_chunks=0,
        total_blocks=0,
        context_text="",
        blocks=[],
    )

    service = GenerationService(
        retrieval_pipeline=retrieval_pipeline,
        provider=provider,
    )

    response = await service.generate(
        GenerationRequest(query="Unknown question")
    )

    assert response.provider is None
    assert response.total_tokens is None
    assert response.sources == []

    provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generation_service_deduplicates_sources(
    mock_dependencies,
    sample_context,
):

    retrieval_pipeline, provider = mock_dependencies

    duplicate_block = sample_context.blocks[0].model_copy(
        update={
            "chunk_ids": [uuid4()],
            "chunk_indices": [2],
        }
    )

    sample_context.blocks.append(duplicate_block)

    sample_context.total_blocks = 2
    sample_context.total_chunks = 3

    service = GenerationService(
        retrieval_pipeline=retrieval_pipeline,
        provider=provider,
    )

    response = await service.generate(
        GenerationRequest(query="Mainland setup")
    )

    assert len(response.sources) == 1


@pytest.mark.asyncio
async def test_generation_service_closes_provider(mock_dependencies):

    retrieval_pipeline, provider = mock_dependencies

    service = GenerationService(
        retrieval_pipeline=retrieval_pipeline,
        provider=provider,
    )

    await service.close()

    provider.close.assert_awaited_once()


def test_generation_service_requires_session_or_pipeline():

    with pytest.raises(ValueError, match="database session is required"):
        GenerationService()


def test_generation_request_defaults_to_hybrid_retrieval():

    request = GenerationRequest(
        query="What is mainland company formation?"
    )

    retrieval_request = request.to_retrieval_request()

    assert request.retrieval_mode == "hybrid"
    assert retrieval_request.retrieval_mode == "hybrid"


@pytest.mark.parametrize(
    "mode",
    ["semantic", "keyword", "hybrid"],
)
def test_generation_request_passes_retrieval_mode(mode):

    request = GenerationRequest(
        query="What is mainland company formation?",
        retrieval_mode=mode,
    )

    retrieval_request = request.to_retrieval_request()

    assert retrieval_request.retrieval_mode == mode


def test_generation_request_rejects_invalid_retrieval_mode():

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GenerationRequest(
            query="What is mainland company formation?",
            retrieval_mode="invalid",
        )