
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    RetrievedChunk,
    RetrievalResponse,
)
from sales_assistant.modules.retrieval.service import RetrievalService


@pytest.fixture
def session():
    return AsyncMock()


@pytest.fixture
def embedding_provider():
    provider = MagicMock()
    provider.embed_text.return_value = [0.1] * 384
    return provider


@pytest.fixture
def service(session, embedding_provider):
    instance = RetrievalService(
        session=session,
        embedding_provider=embedding_provider,
    )

    instance.vector_repository.search = AsyncMock(return_value=[])
    instance.keyword_repository.search = AsyncMock(return_value=[])

    return instance


def make_search_result(
    chunk_id=None,
    similarity_score=0.89,
):
    return {
        "chunk_id": chunk_id or uuid4(),
        "chunk_index": 0,
        "content": "Dubai mainland business setup requirements.",
        "token_count": 7,
        "metadata": {"section": "Mainland"},
        "document_id": uuid4(),
        "document_title": "Dubai Mainland Setup",
        "source_url": "https://www.inzone.ae/",
        "document_version_id": uuid4(),
        "version_number": 1,
        "similarity_score": similarity_score,
    }


def make_keyword_result(
    chunk_id=None,
    keyword_score=0.75,
):
    return {
        "chunk_id": chunk_id or uuid4(),
        "chunk_index": 0,
        "content": "Dubai mainland business setup requirements.",
        "token_count": 7,
        "metadata": {"section": "Mainland"},
        "document_id": uuid4(),
        "document_title": "Dubai Mainland Setup",
        "source_url": "https://www.inzone.ae/",
        "document_version_id": uuid4(),
        "version_number": 1,
        "keyword_score": keyword_score,
    }


@pytest.mark.asyncio
async def test_retrieve_rejects_empty_query(
    service,
    embedding_provider,
):
    request = RetrievalRequest(query="   ")

    with pytest.raises(
        ValueError,
        match="Search query cannot be empty",
    ):
        await service.retrieve(request)

    embedding_provider.embed_text.assert_not_called()

    service.vector_repository.search.assert_not_awaited()
    service.keyword_repository.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_generates_query_embedding(
    service,
    embedding_provider,
):
    request = RetrievalRequest(
        query="Dubai mainland business setup",
    )

    await service.retrieve(request)

    embedding_provider.embed_text.assert_called_once_with(
        "Dubai mainland business setup"
    )


@pytest.mark.asyncio
async def test_retrieve_strips_query_before_embedding(
    service,
    embedding_provider,
):
    request = RetrievalRequest(
        query="  Dubai mainland business setup  ",
    )

    response = await service.retrieve(request)

    embedding_provider.embed_text.assert_called_once_with(
        "Dubai mainland business setup"
    )

    assert response.query == "Dubai mainland business setup"


@pytest.mark.asyncio
async def test_retrieve_calls_vector_repository(
    service,
):
    request = RetrievalRequest(
        query="Dubai mainland business setup",
        top_k=10,
        min_similarity=0.65,
    )

    await service.retrieve(request)

    service.vector_repository.search.assert_awaited_once_with(
        query_embedding=[0.1] * 384,
        top_k=20,
        min_similarity=0.65,
        metadata_filters=None,
    )


@pytest.mark.asyncio
async def test_retrieve_calls_keyword_repository(
    service,
):
    request = RetrievalRequest(
        query="Dubai mainland business setup",
        top_k=10,
    )

    await service.retrieve(request)

    service.keyword_repository.search.assert_awaited_once_with(
        query="Dubai mainland business setup",
        top_k=20,
        metadata_filters=None,
    )


@pytest.mark.asyncio
async def test_retrieve_returns_retrieval_response(
    service,
):
    search_result = make_search_result()

    service.vector_repository.search = AsyncMock(
        return_value=[search_result]
    )

    request = RetrievalRequest(
        query="Dubai mainland business setup",
    )

    response = await service.retrieve(request)

    assert isinstance(response, RetrievalResponse)
    assert response.total_results == 1
    assert len(response.results) == 1


@pytest.mark.asyncio
async def test_retrieve_converts_results_to_retrieved_chunks(
    service,
):
    search_result = make_search_result()

    service.vector_repository.search = AsyncMock(
        return_value=[search_result]
    )

    request = RetrievalRequest(
        query="Dubai mainland business setup",
    )

    response = await service.retrieve(request)

    chunk = response.results[0]

    assert isinstance(chunk, RetrievedChunk)
    assert chunk.chunk_id == search_result["chunk_id"]
    assert chunk.content == search_result["content"]
    assert chunk.document_title == search_result["document_title"]
    assert chunk.source_url == search_result["source_url"]
    assert chunk.similarity_score == 0.89
    assert chunk.keyword_score is None
    assert chunk.retrieval_score is not None


@pytest.mark.asyncio
async def test_retrieve_combines_semantic_and_keyword_results(
    service,
):
    shared_chunk_id = uuid4()

    semantic_result = make_search_result(
        chunk_id=shared_chunk_id,
        similarity_score=0.89,
    )

    keyword_result = make_keyword_result(
        chunk_id=shared_chunk_id,
        keyword_score=0.75,
    )

    service.vector_repository.search = AsyncMock(
        return_value=[semantic_result]
    )

    service.keyword_repository.search = AsyncMock(
        return_value=[keyword_result]
    )

    request = RetrievalRequest(
        query="Dubai mainland business setup",
    )

    response = await service.retrieve(request)

    assert response.total_results == 1

    chunk = response.results[0]

    assert chunk.chunk_id == shared_chunk_id
    assert chunk.similarity_score == 0.89
    assert chunk.keyword_score == 0.75
    assert chunk.retrieval_score is not None


@pytest.mark.asyncio
async def test_retrieve_handles_keyword_only_results(
    service,
):
    keyword_result = make_keyword_result(
        keyword_score=0.80,
    )

    service.keyword_repository.search = AsyncMock(
        return_value=[keyword_result]
    )

    request = RetrievalRequest(
        query="Dubai mainland business setup",
    )

    response = await service.retrieve(request)

    assert response.total_results == 1

    chunk = response.results[0]

    assert chunk.chunk_id == keyword_result["chunk_id"]
    assert chunk.similarity_score is None
    assert chunk.keyword_score == 0.80
    assert chunk.retrieval_score is not None


@pytest.mark.asyncio
async def test_retrieve_handles_multiple_results(
    service,
):
    semantic_results = [
        make_search_result(),
        make_search_result(),
        make_search_result(),
    ]

    keyword_results = [
        make_keyword_result(),
        make_keyword_result(),
    ]

    service.vector_repository.search = AsyncMock(
        return_value=semantic_results
    )

    service.keyword_repository.search = AsyncMock(
        return_value=keyword_results
    )

    request = RetrievalRequest(
        query="Dubai business setup",
        top_k=5,
    )

    response = await service.retrieve(request)

    # Three semantic plus two keyword results.
    assert response.total_results == 5
    assert len(response.results) == 5


@pytest.mark.asyncio
async def test_retrieve_deduplicates_chunks_found_by_both_methods(
    service,
):
    shared_chunk_id = uuid4()

    semantic_result = make_search_result(
        chunk_id=shared_chunk_id,
    )

    keyword_result = make_keyword_result(
        chunk_id=shared_chunk_id,
    )

    service.vector_repository.search = AsyncMock(
        return_value=[semantic_result]
    )

    service.keyword_repository.search = AsyncMock(
        return_value=[keyword_result]
    )

    request = RetrievalRequest(
        query="Dubai business setup",
    )

    response = await service.retrieve(request)

    assert response.total_results == 1
    assert response.results[0].chunk_id == shared_chunk_id


@pytest.mark.asyncio
async def test_retrieve_handles_no_results(
    service,
):
    request = RetrievalRequest(
        query="Unknown business setup topic",
    )

    response = await service.retrieve(request)

    assert isinstance(response, RetrievalResponse)
    assert response.total_results == 0
    assert response.results == []


@pytest.mark.asyncio
async def test_retrieve_propagates_vector_repository_errors(
    service,
):
    service.vector_repository.search = AsyncMock(
        side_effect=RuntimeError("Database connection failed")
    )

    request = RetrievalRequest(
        query="Dubai business setup",
    )

    with pytest.raises(
        RuntimeError,
        match="Database connection failed",
    ):
        await service.retrieve(request)


@pytest.mark.asyncio
async def test_retrieve_propagates_keyword_repository_errors(
    service,
):
    service.keyword_repository.search = AsyncMock(
        side_effect=RuntimeError("Keyword search failed")
    )

    request = RetrievalRequest(
        query="Dubai business setup",
    )

    with pytest.raises(
        RuntimeError,
        match="Keyword search failed",
    ):
        await service.retrieve(request)


@pytest.mark.asyncio
async def test_semantic_mode_does_not_call_keyword_search(service):
    request = RetrievalRequest(
        query="Dubai business setup",
        retrieval_mode="semantic",
    )

    await service.retrieve(request)

    service.vector_repository.search.assert_awaited_once()
    service.keyword_repository.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_keyword_mode_does_not_generate_embedding(
    service,
    embedding_provider,
):
    request = RetrievalRequest(
        query="Dubai business setup",
        retrieval_mode="keyword",
    )

    await service.retrieve(request)

    embedding_provider.embed_text.assert_not_called()
    service.vector_repository.search.assert_not_awaited()
    service.keyword_repository.search.assert_awaited_once()


@pytest.mark.asyncio
async def test_hybrid_mode_calls_both_repositories(service):
    request = RetrievalRequest(
        query="Dubai business setup",
        retrieval_mode="hybrid",
    )

    await service.retrieve(request)

    service.vector_repository.search.assert_awaited_once()
    service.keyword_repository.search.assert_awaited_once()


@pytest.mark.asyncio
async def test_semantic_mode_uses_similarity_as_retrieval_score(
    service,
):
    result = make_search_result(similarity_score=0.89)

    service.vector_repository.search = AsyncMock(
        return_value=[result]
    )

    response = await service.retrieve(
        RetrievalRequest(
            query="Dubai business setup",
            retrieval_mode="semantic",
        )
    )

    chunk = response.results[0]

    assert chunk.similarity_score == 0.89
    assert chunk.retrieval_score == 0.89
    assert chunk.keyword_score is None


@pytest.mark.asyncio
async def test_keyword_mode_uses_keyword_score_as_retrieval_score(
    service,
):
    result = make_keyword_result(keyword_score=0.75)

    service.keyword_repository.search = AsyncMock(
        return_value=[result]
    )

    response = await service.retrieve(
        RetrievalRequest(
            query="Dubai business setup",
            retrieval_mode="keyword",
        )
    )

    chunk = response.results[0]

    assert chunk.similarity_score is None
    assert chunk.keyword_score == 0.75
    assert chunk.retrieval_score == 0.75

def test_service_rejects_invalid_semantic_candidate_depth(
    session,
    embedding_provider,
):

    with pytest.raises(
        ValueError,
        match="semantic_candidate_k must be between 1 and 50",
    ):
        RetrievalService(
            session=session,
            embedding_provider=embedding_provider,
            semantic_candidate_k=0,
        )


def test_service_rejects_invalid_keyword_candidate_depth(
    session,
    embedding_provider,
):

    with pytest.raises(
        ValueError,
        match="keyword_candidate_k must be between 1 and 50",
    ):
        RetrievalService(
            session=session,
            embedding_provider=embedding_provider,
            keyword_candidate_k=51,
        )


@pytest.mark.asyncio
async def test_custom_candidate_depth_is_respected(
    session,
    embedding_provider,
):

    service = RetrievalService(
        session=session,
        embedding_provider=embedding_provider,
        semantic_candidate_k=25,
        keyword_candidate_k=30,
    )

    service.vector_repository.search = AsyncMock(return_value=[])
    service.keyword_repository.search = AsyncMock(return_value=[])

    request = RetrievalRequest(
        query="Dubai business setup",
        top_k=5,
        retrieval_mode="hybrid",
    )

    response = await service.retrieve(request)

    service.vector_repository.search.assert_awaited_once_with(
        query_embedding=[0.1] * 384,
        top_k=25,
        min_similarity=0.0,
        metadata_filters=None,
    )

    service.keyword_repository.search.assert_awaited_once_with(
        query="Dubai business setup",
        top_k=30,
        metadata_filters=None,
    )

    assert response.total_results == 0

@pytest.mark.asyncio
async def test_retrieve_passes_metadata_filters(service):

    from sales_assistant.modules.retrieval.schemas import (
        MetadataFilters,
    )

    filters = MetadataFilters(
        jurisdiction=["free_zone"],
        license_type=["professional"],
    )

    request = RetrievalRequest(
        query="Professional consultancy setup",
        retrieval_mode="semantic",
        metadata_filters=filters,
    )

    await service.retrieve(request)

    service.vector_repository.search.assert_awaited_once_with(
        query_embedding=[0.1] * 384,
        top_k=20,
        min_similarity=0.0,
        metadata_filters=filters,
    )