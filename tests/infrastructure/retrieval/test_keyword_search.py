
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from sales_assistant.infrastructure.retrieval.keyword_search import (
    KeywordSearchRepository,
)


@pytest.fixture
def session():
    return AsyncMock()


@pytest.fixture
def repository(session):
    return KeywordSearchRepository(session)


@pytest.mark.asyncio
async def test_empty_query_raises_error(repository, session):
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        await repository.search("   ")

    session.execute.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1, 51])
async def test_invalid_top_k_raises_error(repository, session, top_k):
    with pytest.raises(ValueError, match="top_k must be between 1 and 50"):
        await repository.search("Dubai business setup", top_k=top_k)

    session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_search_executes_query(repository, session):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    response = await repository.search(
        "Dubai mainland business setup",
        top_k=10,
    )

    session.execute.assert_awaited_once()
    assert response == []


@pytest.mark.asyncio
async def test_query_contains_full_text_search(repository, session):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search("Dubai mainland business setup")

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True},
    )

    sql = str(compiled).lower()

    assert "to_tsvector" in sql
    assert "websearch_to_tsquery" in sql
    assert "@@" in sql


@pytest.mark.asyncio
async def test_query_contains_active_document_filters(repository, session):
    result = MagicMock()
    result.mappings.return_value.all.return_value = []

    session.execute.return_value = result

    await repository.search("business setup")

    statement = session.execute.await_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True},
    )

    sql = str(compiled).lower()

    assert "is_active" in sql
    assert "indexed_version_id" in sql
    assert "document_version_id" in sql


@pytest.mark.asyncio
async def test_search_returns_keyword_scores_as_float(repository, session):
    row = {
        "chunk_id": "chunk-123",
        "chunk_index": 0,
        "content": "Dubai mainland business setup requirements",
        "token_count": 7,
        "metadata": {},
        "document_id": "document-123",
        "document_title": "Mainland Business Setup",
        "source_url": "https://www.inzone.ae/",
        "document_version_id": "version-123",
        "version_number": 1,
        "keyword_score": 0.75,
    }

    result = MagicMock()
    result.mappings.return_value.all.return_value = [row]

    session.execute.return_value = result

    response = await repository.search("Dubai mainland business setup")

    assert len(response) == 1
    assert response[0]["keyword_score"] == 0.75
    assert isinstance(response[0]["keyword_score"], float)


@pytest.mark.asyncio
async def test_search_preserves_result_data(repository, session):
    row = {
        "chunk_id": "chunk-123",
        "chunk_index": 2,
        "content": "Commercial licence information",
        "token_count": 5,
        "metadata": {"section": "Licensing"},
        "document_id": "document-123",
        "document_title": "Licensing Guide",
        "source_url": "https://www.inzone.ae/services/",
        "document_version_id": "version-123",
        "version_number": 2,
        "keyword_score": 0.5,
    }

    result = MagicMock()
    result.mappings.return_value.all.return_value = [row]

    session.execute.return_value = result

    response = await repository.search("commercial licence")

    assert response[0]["content"] == row["content"]
    assert response[0]["document_title"] == row["document_title"]
    assert response[0]["source_url"] == row["source_url"]
    assert response[0]["version_number"] == 2
