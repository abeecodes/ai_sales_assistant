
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
        source_url=(
            "https://www.inzone.ae/product/"
            "dubai-mainland-company-formation/"
        ),
        document_version_id=version_id or uuid4(),
        version_number=1,
        similarity_score=score,
    )


def test_adjacent_chunks_are_combined():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(
            1,
            "Trade name registration.",
            document_id,
            version_id,
        ),
        make_chunk(
            2,
            "Initial approval is required.",
            document_id,
            version_id,
        ),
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
        make_chunk(
            1,
            "Passport copies are required.",
            document_id,
            version_id,
        ),
        make_chunk(
            2,
            "Passport copies are required.",
            document_id,
            version_id,
        ),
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
    assert "Higher relevance." in result.context_text


def test_context_size_limit_is_respected():

    chunks = [
        make_chunk(1, "A" * 100),
        make_chunk(1, "B" * 100),
    ]

    result = ContextBuilder(max_context_chars=280).build(
        "Company setup",
        chunks,
    )

    assert len(result.context_text) <= 220
    assert result.total_chunks <= 2


def test_higher_scoring_chunk_is_selected_first():

    chunks = [
        make_chunk(
            1,
            "LOW_RELEVANCE_CONTENT " * 2,
            score=0.40,
        ),
        make_chunk(
            1,
            "HIGH_RELEVANCE_CONTENT " * 2,
            score=0.95,
        ),
    ]

    result = ContextBuilder(max_context_chars=250).build(
        "Company setup",
        chunks,
    )

    assert "HIGH_RELEVANCE_CONTENT" in result.context_text
    assert "LOW_RELEVANCE_CONTENT" not in result.context_text


def test_selected_adjacent_chunks_are_grouped():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(
            1,
            "First relevant section.",
            document_id,
            version_id,
            score=0.95,
        ),
        make_chunk(
            2,
            "Second relevant section.",
            document_id,
            version_id,
            score=0.90,
        ),
        make_chunk(
            3,
            "Third relevant section.",
            document_id,
            version_id,
            score=0.85,
        ),
    ]

    result = ContextBuilder().build("Company setup", chunks)

    assert result.total_chunks == 3
    assert result.total_blocks == 1
    assert result.blocks[0].chunk_indices == [1, 2, 3]


def test_source_information_is_preserved():

    chunk = make_chunk(
        1,
        "Company formation information.",
        score=0.90,
    )

    result = ContextBuilder().build(
        "Company formation",
        [chunk],
    )

    block = result.blocks[0]

    assert block.document_title == "Mainland Company Formation"
    assert block.source_url == chunk.source_url
    assert chunk.chunk_id in block.chunk_ids


def test_empty_query_is_rejected():

    with pytest.raises(ValueError, match="Query cannot be empty"):
        ContextBuilder().build("   ", [])


def test_empty_chunks_return_empty_context():

    result = ContextBuilder().build("Company formation", [])

    assert result.total_chunks == 0
    assert result.total_blocks == 0
    assert result.context_text == ""
    assert result.blocks == []


def test_context_budget_includes_source_information():

    chunk = make_chunk(
        1,
        "Relevant company formation information.",
        score=0.90,
    )

    result = ContextBuilder(max_context_chars=1000).build(
        "Company formation",
        [chunk],
    )

    assert "Source: Mainland Company Formation" in result.context_text
    assert f"URL: {chunk.source_url}" in result.context_text
    assert len(result.context_text) <= 1000


def test_invalid_context_size_is_rejected():

    with pytest.raises(
        ValueError,
        match="max_context_chars must be positive",
    ):
        ContextBuilder(max_context_chars=0)

def test_source_diversity_selects_different_documents_first():

    document_a = uuid4()
    document_b = uuid4()

    version_a = uuid4()
    version_b = uuid4()

    chunks = [
        make_chunk(
            1,
            "A1 " * 20,
            document_a,
            version_a,
            score=0.99,
        ),
        make_chunk(
            2,
            "A2 " * 20,
            document_a,
            version_a,
            score=0.98,
        ),
        make_chunk(
            1,
            "B1 " * 20,
            document_b,
            version_b,
            score=0.80,
        ),
    ]

    builder = ContextBuilder(
        max_context_chars=1000,
        initial_chunks_per_document=1,
    )

    result = builder.build(
        "Company formation",
        chunks,
    )

    selected_documents = {
        block.document_id
        for block in result.blocks
    }

    assert document_a in selected_documents
    assert document_b in selected_documents

    assert result.total_chunks == 3


def test_context_selection_uses_actual_rendered_size():

    document_id = uuid4()
    version_id = uuid4()

    chunks = [
        make_chunk(
            1,
            "First adjacent chunk.",
            document_id,
            version_id,
            score=0.95,
        ),
        make_chunk(
            2,
            "Second adjacent chunk.",
            document_id,
            version_id,
            score=0.90,
        ),
    ]

    builder = ContextBuilder(
        max_context_chars=1000,
    )

    result = builder.build(
        "Company setup",
        chunks,
    )

    assert len(result.context_text) <= 1000

    # The source prefix should appear only once.
    assert result.context_text.count("Source:") == 1

    assert result.total_chunks == 2


def test_context_budget_is_never_exceeded():

    chunks = [
        make_chunk(
            1,
            "A" * 200,
            score=0.99,
        ),
        make_chunk(
            1,
            "B" * 200,
            score=0.90,
        ),
        make_chunk(
            1,
            "C" * 200,
            score=0.80,
        ),
    ]

    builder = ContextBuilder(
        max_context_chars=350,
    )

    result = builder.build(
        "Company setup",
        chunks,
    )

    assert len(result.context_text) <= 350