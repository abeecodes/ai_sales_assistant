
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from sales_assistant.infrastructure.retrieval.vector_search import (
    VectorSearchRepository,
)


@pytest.fixture
def session():
    return AsyncMock()


@pytest.fixture
def repository(session):
    return VectorSearchRepository(session)


@pytest.fixture
def valid_embedding():
    return [0.1] * 384


@pytest.mark.asyncio
async def test_search_rejects_embedding_with_wrong_dimension(
    repository,
    session,
):
    with pytest.raises(
        ValueError,
        match="Expected 384-dimensional query embedding",
    ):
        await repository.search([0.1] * 100)

    session.execute.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "embedding",
    [
        [float("nan")] * 384,
        [float("inf")] * 384,
        [float("-inf")] * 384,
        ["invalid"] * 384,
    ],
)
async def test_search_rejects_invalid_embedding_values(
    repository,
    session,
    embedding,
):
    with pytest.raises(
        ValueError,
        match="Query embedding contains invalid values",
    ):
        await repository.search(embedding)

    session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_search_executes_database_query(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    response = await repository.search(valid_embedding)

    session.execute.assert_awaited_once()
    assert response == []


@pytest.mark.asyncio
async def test_query_uses_cosine_distance(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search(valid_embedding)

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
    )

    sql = str(compiled).lower()

    # pgvector cosine distance uses the <=> operator.
    assert "<=>" in sql


@pytest.mark.asyncio
async def test_query_contains_active_version_filters(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search(valid_embedding)

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
    )

    sql = str(compiled).lower()

    assert "is_active" in sql
    assert "indexed_version_id" in sql
    assert "document_version_id" in sql
    assert "embedding" in sql


@pytest.mark.asyncio
async def test_query_applies_similarity_threshold(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search(
        valid_embedding,
        min_similarity=0.65,
    )

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
    )

    sql = str(compiled).lower()

    assert "similarity_score" in sql or "<=>" in sql
    assert 0.65 in compiled.params.values()


@pytest.mark.asyncio
async def test_query_applies_top_k_limit(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search(
        valid_embedding,
        top_k=10,
    )

    statement = session.execute.await_args.args[0]

    assert statement._limit_clause.value == 10


@pytest.mark.asyncio
async def test_query_orders_by_cosine_distance(
    repository,
    session,
    valid_embedding,
):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search(valid_embedding)

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
    )

    sql = str(compiled).lower()

    assert "order by" in sql
    assert "<=>" in sql


@pytest.mark.asyncio
async def test_search_converts_similarity_score_to_float(
    repository,
    session,
    valid_embedding,
):
    row = {
        "chunk_id": "chunk-123",
        "chunk_index": 0,
        "content": "Dubai mainland business setup",
        "token_count": 6,
        "metadata": {},
        "document_id": "document-123",
        "document_title": "Mainland Setup",
        "source_url": "https://www.inzone.ae/",
        "document_version_id": "version-123",
        "version_number": 1,
        "similarity_score": 0.85,
    }

    result = MagicMock()
    result.mappings.return_value.all.return_value = [row]

    session.execute.return_value = result

    response = await repository.search(valid_embedding)

    assert len(response) == 1
    assert response[0]["similarity_score"] == 0.85
    assert isinstance(response[0]["similarity_score"], float)


@pytest.mark.asyncio
async def test_search_preserves_chunk_data(
    repository,
    session,
    valid_embedding,
):
    row = {
        "chunk_id": "chunk-123",
        "chunk_index": 3,
        "content": "Professional licence information",
        "token_count": 5,
        "metadata": {"section": "Licensing"},
        "document_id": "document-123",
        "document_title": "Licensing Guide",
        "source_url": "https://www.inzone.ae/services/",
        "document_version_id": "version-123",
        "version_number": 2,
        "similarity_score": 0.91,
    }

    result = MagicMock()
    result.mappings.return_value.all.return_value = [row]

    session.execute.return_value = result

    response = await repository.search(valid_embedding)

    assert response[0]["content"] == row["content"]
    assert response[0]["chunk_index"] == 3
    assert response[0]["document_title"] == row["document_title"]
    assert response[0]["source_url"] == row["source_url"]
    assert response[0]["version_number"] == 2
    assert response[0]["metadata"] == row["metadata"]
