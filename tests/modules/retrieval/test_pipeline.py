
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from sales_assistant.modules.retrieval.pipeline import (
    RetrievalPipeline,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)


def make_chunk(index: int, content: str) -> RetrievedChunk:
    document_id = uuid4()
    version_id = uuid4()

    return RetrievedChunk(
        chunk_id=uuid4(),
        chunk_index=index,
        content=content,
        token_count=20,
        metadata={},
        document_id=document_id,
        document_title="Mainland Company Formation",
        source_url="https://www.inzone.ae/product/dubai-mainland-company-formation/",
        document_version_id=version_id,
        version_number=1,
        similarity_score=0.85,
    )


@pytest.mark.asyncio
async def test_pipeline_retrieves_and_assembles_context():

    chunks = [
        make_chunk(1, "Register a trade name."),
        make_chunk(2, "Obtain initial approval."),
    ]

    # Use the same document and version so adjacent chunks are grouped.
    chunks[1].document_id = chunks[0].document_id
    chunks[1].document_version_id = chunks[0].document_version_id

    retrieval_service = Mock()
    retrieval_service.retrieve = AsyncMock(
        return_value=RetrievalResponse(
            query="How do I establish a mainland company?",
            total_results=2,
            results=chunks,
        )
    )

    pipeline = RetrievalPipeline.__new__(RetrievalPipeline)
    pipeline.retrieval_service = retrieval_service

    from sales_assistant.modules.retrieval.context_builder import (
        ContextBuilder,
    )

    pipeline.context_builder = ContextBuilder()

    request = RetrievalRequest(
        query="How do I establish a mainland company?",
        top_k=5,
    )

    result = await pipeline.run(request)

    retrieval_service.retrieve.assert_awaited_once_with(request)

    assert result.query == request.query
    assert result.total_chunks == 2
    assert result.total_blocks == 1
    assert "Register a trade name." in result.context_text
    assert "Obtain initial approval." in result.context_text


@pytest.mark.asyncio
async def test_pipeline_handles_no_retrieval_results():

    retrieval_service = Mock()
    retrieval_service.retrieve = AsyncMock(
        return_value=RetrievalResponse(
            query="Unknown topic",
            total_results=0,
            results=[],
        )
    )

    pipeline = RetrievalPipeline(
    retrieval_service=retrieval_service,
    )

    result = await pipeline.run(
        RetrievalRequest(query="Unknown topic")
    )

    assert result.total_chunks == 0
    assert result.total_blocks == 0
    assert result.context_text == ""


@pytest.mark.asyncio
async def test_pipeline_propagates_retrieval_errors():

    retrieval_service = Mock()
    retrieval_service.retrieve = AsyncMock(
        side_effect=RuntimeError("Database unavailable")
    )

    pipeline = RetrievalPipeline(
    retrieval_service=retrieval_service,
    )

    with pytest.raises(RuntimeError, match="Database unavailable"):
        await pipeline.run(
            RetrievalRequest(query="Mainland company setup")
        )
