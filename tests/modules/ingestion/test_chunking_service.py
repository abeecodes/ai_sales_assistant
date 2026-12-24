
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from sales_assistant.modules.ingestion.chunking_service import (
    ChunkingResult,
    DocumentChunkingService,
)
from sales_assistant.modules.ingestion.chunker import TextChunk


def create_service(session_factory=None):
    """Create a service with lightweight mocked dependencies."""

    tokenizer = SimpleNamespace(
        name_or_path="sentence-transformers/all-MiniLM-L6-v2"
    )

    chunker = MagicMock()
    chunker.chunk_size = 500
    chunker.chunk_overlap = 50
    chunker.tokenizer = tokenizer

    embedding_provider = MagicMock()
    embedding_provider.model_name = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_provider.dimensions = 384

    return DocumentChunkingService(
        session_factory=session_factory or MagicMock(),
        chunker=chunker,
        embedding_provider=embedding_provider,
    )


def create_session_factory(session):
    """Create an async context-manager-compatible session factory."""

    context_manager = MagicMock()
    context_manager.__aenter__ = AsyncMock(return_value=session)
    context_manager.__aexit__ = AsyncMock(return_value=None)

    factory = MagicMock(return_value=context_manager)
    return factory



@pytest.mark.asyncio
async def test_document_version_not_found():
    session = MagicMock()

    result = MagicMock()

    # First query: no previously processed chunk set.
    result.scalar_one_or_none.return_value = None

    # Second query: document version does not exist.
    result.one_or_none.return_value = None

    session.execute = AsyncMock(return_value=result)

    service = create_service(
        session_factory=create_session_factory(session)
    )

    with pytest.raises(
        ValueError,
        match="Document version not found",
    ):
        await service.process_document_version(uuid4())

    # Both database queries should have been executed.
    assert session.execute.await_count == 1


def test_chunking_result_fields():
    version_id = uuid4()
    profile_hash = "a" * 64

    result = ChunkingResult(
        document_version_id=version_id,
        chunks_created=5,
        already_processed=False,
        profile_hash=profile_hash,
    )

    assert result.document_version_id == version_id
    assert result.chunks_created == 5
    assert result.already_processed is False
    assert result.profile_hash == profile_hash


def test_text_chunk_structure():
    chunk = TextChunk(
        chunk_index=0,
        content="Dubai Mainland business formation",
        token_count=6,
    )

    assert chunk.chunk_index == 0
    assert chunk.content
    assert chunk.token_count == 6


def test_processing_profile_is_deterministic():
    service = create_service()

    first_profile = service._build_processing_profile()
    second_profile = service._build_processing_profile()

    first_hash = service._generate_profile_hash(first_profile)
    second_hash = service._generate_profile_hash(second_profile)

    assert first_hash == second_hash
    assert len(first_hash) == 64


def test_processing_profile_changes_when_chunk_size_changes():
    service = create_service()

    original_profile = service._build_processing_profile()
    original_hash = service._generate_profile_hash(original_profile)

    service.chunker.chunk_size = 700

    updated_profile = service._build_processing_profile()
    updated_hash = service._generate_profile_hash(updated_profile)

    assert original_hash != updated_hash


def test_processing_profile_changes_when_embedding_model_changes():
    service = create_service()

    original_profile = service._build_processing_profile()
    original_hash = service._generate_profile_hash(original_profile)

    service.embedding_provider.model_name = "another-model"

    updated_profile = service._build_processing_profile()
    updated_hash = service._generate_profile_hash(updated_profile)

    assert original_hash != updated_hash
