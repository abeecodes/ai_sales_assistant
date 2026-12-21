
from uuid import uuid4

import pytest

from sales_assistant.modules.retrieval.context_builder import (
    ContextBuilder,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievedChunk,
)


def make_chunk(
    index: int,
    content: str,
    document_id=None,
    version_id=None,
    score: float = 0.8,
) -> RetrievedChunk:

    return RetrievedChunk(
        chunk_id=uuid4(),
        chunk_index=index,
        content=content,
        token_count=20,
        metadata={},
        document_id=document_id or uuid4(),
        document_title="Mainland Company Formation",
        source_url="https://www.inzone.ae/product/dubai-mainland-company-formation/",
        document_version_id=version_id or uuid4(),
        version_number=1,
        similarity_score=score,
    )


def test_adjacent_chunks_are_combined():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(1, "Trade name registration.", document_id, version_id),
        make_chunk(2, "Initial approval is required.", document_id, version_id),
    ]

    result = ContextBuilder().build(
        "How do I establish a mainland company?",
        chunks,
    )

    assert result.total_chunks == 2
    assert result.total_blocks == 1
    assert result.blocks[0].chunk_indices == [1, 2]
    assert "Trade name registration." in result.context_text
    assert "Initial approval is required." in result.context_text


def test_non_adjacent_chunks_create_separate_blocks():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(1, "First section.", document_id, version_id),
        make_chunk(4, "Another section.", document_id, version_id),
    ]

    result = ContextBuilder().build("Company setup", chunks)

    assert result.total_blocks == 2


def test_duplicate_content_is_removed():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(1, "Passport copies are required.", document_id, version_id),
        make_chunk(2, "Passport copies are required.", document_id, version_id),
    ]

    result = ContextBuilder().build("Required documents", chunks)

    assert result.total_chunks == 1
    assert result.total_blocks == 1


def test_blocks_are_prioritized_by_similarity():

    chunks = [
        make_chunk(1, "Lower relevance.", score=0.60),
        make_chunk(1, "Higher relevance.", score=0.90),
    ]

    result = ContextBuilder().build("Company formation", chunks)

    assert result.blocks[0].similarity_score == 0.90


def test_context_size_limit_is_respected():

    chunks = [
        make_chunk(1, "A" * 100),
        make_chunk(1, "B" * 100),
    ]

    result = ContextBuilder(max_context_chars=120).build(
        "Company setup",
        chunks,
    )

    assert len(result.context_text) <= 120


def test_empty_query_is_rejected():

    with pytest.raises(ValueError, match="Query cannot be empty"):
        ContextBuilder().build("   ", [])


def test_empty_chunks_return_empty_context():

    result = ContextBuilder().build("Company formation", [])

    assert result.total_chunks == 0
    assert result.total_blocks == 0
    assert result.context_text == ""
    assert result.blocks == []
