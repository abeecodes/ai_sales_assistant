
from uuid import uuid4
from types import SimpleNamespace

import pytest

from sales_assistant.modules.retrieval.query_enhanced_pipeline import (
    QueryEnhancedRetrievalPipeline,
)

from sales_assistant.modules.retrieval.context_builder import (
    ContextBuilder,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)


def make_chunk(
    content="Dubai business setup requirements",
    chunk_index=0,
    similarity_score=0.8,
    keyword_score=None,
):
    return RetrievedChunk(
        chunk_id=uuid4(),
        chunk_index=chunk_index,
        content=content,
        token_count=20,
        metadata={},
        document_id=uuid4(),
        document_title="Dubai Business Setup",
        source_url="https://www.inzone.ae/dubai-mainland/",
        document_version_id=uuid4(),
        version_number=1,
        similarity_score=similarity_score,
        keyword_score=keyword_score,
        retrieval_score=similarity_score,
    )


class MockQueryUnderstandingService:

    def __init__(self, expanded_queries=None, error=None):
        self.expanded_queries = expanded_queries or []
        self.error = error
        self.calls = []

    async def understand(self, request):

        self.calls.append(request.query)

        if self.error:
            raise self.error

        return SimpleNamespace(
            expanded_queries=self.expanded_queries
        )


class MockRetrievalService:

    def __init__(self):
        self.calls = []
        self.chunks = {}

    async def retrieve(self, request):

        self.calls.append(request)

        key = (request.query, request.retrieval_mode)

        chunks = self.chunks.get(key, [])

        return RetrievalResponse(
            query=request.query,
            total_results=len(chunks),
            results=chunks,
        )


@pytest.fixture
def mock_retrieval_service():
    return MockRetrievalService()


@pytest.fixture
def mock_query_service():
    return MockQueryUnderstandingService(
        expanded_queries=[
            "Dubai mainland company documents",
            "Mainland business registration requirements",
        ]
    )


@pytest.fixture
def pipeline(
    mock_retrieval_service,
    mock_query_service,
):
    return QueryEnhancedRetrievalPipeline(
        retrieval_service=mock_retrieval_service,
        query_understanding_service=mock_query_service,
        context_builder=ContextBuilder(),
        max_query_variants=3,
    )


def test_unique_queries_removes_duplicates():

    queries = QueryEnhancedRetrievalPipeline._unique_queries(
        original_query="Dubai mainland setup",
        expanded_queries=[
            "Dubai mainland setup",
            "Dubai mainland documents",
            "  Dubai mainland documents  ",
            "Mainland registration",
        ],
        limit=3,
    )

    assert queries == [
        "Dubai mainland setup",
        "Dubai mainland documents",
        "Mainland registration",
    ]


@pytest.mark.asyncio
async def test_original_query_is_always_included(pipeline):

    queries = await pipeline._understand_query(
        "Dubai mainland setup"
    )

    assert queries[0] == "Dubai mainland setup"


@pytest.mark.asyncio
async def test_query_understanding_failure_falls_back():

    query_service = MockQueryUnderstandingService(
        error=RuntimeError("Groq unavailable")
    )

    retrieval_service = MockRetrievalService()

    pipeline = QueryEnhancedRetrievalPipeline(
        retrieval_service=retrieval_service,
        query_understanding_service=query_service,
    )

    queries = await pipeline._understand_query(
        "Dubai mainland setup"
    )

    assert queries == ["Dubai mainland setup"]


@pytest.mark.asyncio
async def test_hybrid_executes_both_search_modes(
    pipeline,
    mock_retrieval_service,
):

    request = RetrievalRequest(
        query="Dubai mainland setup",
        top_k=5,
        retrieval_mode="hybrid",
    )

    await pipeline.run(request)

    assert len(mock_retrieval_service.calls) == 6

    modes = [
        call.retrieval_mode
        for call in mock_retrieval_service.calls
    ]

    assert modes.count("semantic") == 3
    assert modes.count("keyword") == 3


@pytest.mark.asyncio
async def test_rrf_combines_results_from_multiple_queries():

    retrieval_service = MockRetrievalService()

    query_service = MockQueryUnderstandingService(
        expanded_queries=[
            "Dubai mainland documents",
        ]
    )

    shared_chunk = make_chunk(
        content="Documents required for Dubai mainland setup",
        similarity_score=0.9,
    )

    semantic_only_chunk = make_chunk(
        content="Mainland company registration process",
        similarity_score=0.85,
    )

    keyword_only_chunk = make_chunk(
        content="Required documents for company formation",
        similarity_score=None,
        keyword_score=0.7,
    )

    retrieval_service.chunks = {
        ("Dubai mainland setup", "semantic"): [
            shared_chunk,
            semantic_only_chunk,
        ],
        ("Dubai mainland setup", "keyword"): [
            shared_chunk.model_copy(
                update={"keyword_score": 0.8}
            ),
            keyword_only_chunk,
        ],
        ("Dubai mainland documents", "semantic"): [
            shared_chunk,
        ],
        ("Dubai mainland documents", "keyword"): [
            keyword_only_chunk,
        ],
    }

    pipeline = QueryEnhancedRetrievalPipeline(
        retrieval_service=retrieval_service,
        query_understanding_service=query_service,
        context_builder=ContextBuilder(),
    )

    result = await pipeline.run(
        RetrievalRequest(
            query="Dubai mainland setup",
            top_k=5,
            retrieval_mode="hybrid",
        )
    )

    assert result.total_chunks >= 1
    assert result.total_blocks >= 1

    assert "Dubai mainland setup" in result.query

    assert result.context_text


@pytest.mark.asyncio
async def test_semantic_mode_does_not_execute_keyword_search():

    retrieval_service = MockRetrievalService()

    query_service = MockQueryUnderstandingService(
        expanded_queries=["Dubai mainland documents"]
    )

    pipeline = QueryEnhancedRetrievalPipeline(
        retrieval_service=retrieval_service,
        query_understanding_service=query_service,
    )

    await pipeline.run(
        RetrievalRequest(
            query="Dubai mainland setup",
            top_k=5,
            retrieval_mode="semantic",
        )
    )

    assert all(
        call.retrieval_mode == "semantic"
        for call in retrieval_service.calls
    )


@pytest.mark.asyncio
async def test_context_builder_receives_original_query():

    retrieval_service = MockRetrievalService()

    query_service = MockQueryUnderstandingService(
        expanded_queries=["Dubai mainland documents"]
    )

    pipeline = QueryEnhancedRetrievalPipeline(
        retrieval_service=retrieval_service,
        query_understanding_service=query_service,
    )

    result = await pipeline.run(
        RetrievalRequest(
            query="Original customer question",
            retrieval_mode="semantic",
        )
    )

    assert result.query == "Original customer question"
