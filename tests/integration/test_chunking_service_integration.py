
import asyncio
import threading
from dataclasses import dataclass
from uuid import UUID

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from sqlalchemy.orm import Session

from sales_assistant.modules.ingestion.chunking_service import (
    DocumentChunkingService,
)
from sales_assistant.modules.ingestion.chunker import TextChunk
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
)
from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
    DocumentChunkSet,
)


# ---------------------------------------------------------------------
# Deterministic test doubles
# ---------------------------------------------------------------------

class FakeTokenizer:
    name_or_path = "integration-test-tokenizer"


class FakeChunker:
    def __init__(self, chunk_size=100, chunk_overlap=10):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = FakeTokenizer()

    def chunk_text(self, text):
        # Predictable output: enough to test persistence and activation.
        paragraphs = [
            paragraph.strip()
            for paragraph in text.split("\n")
            if paragraph.strip()
        ]

        if not paragraphs:
            paragraphs = [text.strip() or "Test content"]

        return [
            TextChunk(
                chunk_index=index,
                content=paragraph,
                token_count=len(paragraph.split()),
            )
            for index, paragraph in enumerate(paragraphs)
        ]


class FakeEmbeddingProvider:
    model_name = "integration-test-embedding-model"
    dimensions = 384

    def __init__(self):
        self.calls = 0
        self.should_fail = False

    def embed_texts(self, texts):
        self.calls += 1

        if self.should_fail:
            raise RuntimeError("Simulated embedding failure")

        return [
            [0.01] * self.dimensions
            for _ in texts
        ]


class BlockingEmbeddingProvider(FakeEmbeddingProvider):
    """Pauses embedding so a newer website version can arrive."""

    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_texts(self, texts):
        self.calls += 1
        self.started.set()

        if not self.release.wait(timeout=15):
            raise TimeoutError("Test did not release embedding")

        return [
            [0.01] * self.dimensions
            for _ in texts
        ]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

async def load_document_state(session_factory, document_id):
    async with session_factory() as session:
        document = await session.get(Document, document_id)

        return {
            "current_version_id": document.current_version_id,
            "indexed_version_id": document.indexed_version_id,
        }


async def load_chunk_sets(session_factory, version_id):
    async with session_factory() as session:
        result = await session.execute(
            select(DocumentChunkSet)
            .where(
                DocumentChunkSet.document_version_id == version_id
            )
            .order_by(DocumentChunkSet.created_at)
        )
        return list(result.scalars().all())


async def load_chunks_for_set(session_factory, chunk_set_id):
    async with session_factory() as session:
        result = await session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.chunk_set_id == chunk_set_id)
            .order_by(DocumentChunk.chunk_index)
        )
        return list(result.scalars().all())


def create_service(
    session_factory,
    *,
    chunk_size=100,
    chunk_overlap=10,
    embedding_provider=None,
):
    provider = embedding_provider or FakeEmbeddingProvider()

    service = DocumentChunkingService(
        session_factory=session_factory,
        chunker=FakeChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        embedding_provider=provider,
    )

    return service, provider


# ---------------------------------------------------------------------
# 1. First processing creates and activates a chunk set
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_first_processing_creates_and_activates_chunk_set(
    integration_db,
    seed_document_version,
):
    session_factory = integration_db

    document_id, version_id = await seed_document_version(
        cleaned_content="Mainland company formation\nTrade licence requirements"
    )

    service, provider = create_service(session_factory)

    result = await service.process_document_version(version_id)

    assert result.already_processed is False
    assert result.chunks_created > 0
    assert result.profile_hash

    state = await load_document_state(session_factory, document_id)
    assert state["indexed_version_id"] == version_id

    chunk_sets = await load_chunk_sets(session_factory, version_id)

    assert len(chunk_sets) == 1
    assert chunk_sets[0].is_active is True

    chunks = await load_chunks_for_set(
        session_factory,
        chunk_sets[0].id,
    )

    assert len(chunks) == result.chunks_created
    assert all(chunk.embedding is not None for chunk in chunks)
    assert provider.calls == 1


# ---------------------------------------------------------------------
# 2. Reprocessing the same profile skips duplicate work
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_same_profile_skips_duplicate_processing(
    integration_db,
    seed_document_version,
):
    session_factory = integration_db

    _, version_id = await seed_document_version(
        cleaned_content="Mainland company formation\nLicence requirements"
    )

    service, provider = create_service(session_factory)

    first_result = await service.process_document_version(version_id)
    first_sets = await load_chunk_sets(session_factory, version_id)

    second_result = await service.process_document_version(version_id)
    second_sets = await load_chunk_sets(session_factory, version_id)

    assert first_result.already_processed is False
    assert second_result.already_processed is True

    assert len(first_sets) == 1
    assert len(second_sets) == 1

    assert first_sets[0].id == second_sets[0].id
    assert provider.calls == 1


# ---------------------------------------------------------------------
# 3. Changing the processing profile creates a new chunk set
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_profile_change_creates_new_chunk_set(
    integration_db,
    seed_document_version,
):
    session_factory = integration_db

    document_id, version_id = await seed_document_version(
        cleaned_content="Mainland company formation\nLicence requirements"
    )

    first_service, _ = create_service(
        session_factory,
        chunk_size=100,
        chunk_overlap=10,
    )

    first_result = await first_service.process_document_version(version_id)
    first_sets = await load_chunk_sets(session_factory, version_id)

    second_service, _ = create_service(
        session_factory,
        chunk_size=150,
        chunk_overlap=20,
    )

    second_result = await second_service.process_document_version(version_id)
    second_sets = await load_chunk_sets(session_factory, version_id)

    assert first_result.profile_hash != second_result.profile_hash
    assert second_result.already_processed is False

    assert len(second_sets) == 2

    active_sets = [chunk_set for chunk_set in second_sets if chunk_set.is_active]
    assert len(active_sets) == 1

    assert active_sets[0].profile_hash == second_result.profile_hash

    state = await load_document_state(session_factory, document_id)
    assert state["indexed_version_id"] == version_id


# ---------------------------------------------------------------------
# 4. Embedding failure preserves the previous active chunk set
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_failure_preserves_previous_active_set(
    integration_db,
    seed_document_version,
):
    session_factory = integration_db

    document_id, version_id = await seed_document_version(
        cleaned_content="Mainland company formation\nLicence requirements"
    )

    first_service, _ = create_service(
        session_factory,
        chunk_size=100,
        chunk_overlap=10,
    )

    await first_service.process_document_version(version_id)

    original_sets = await load_chunk_sets(session_factory, version_id)
    original_active = next(item for item in original_sets if item.is_active)

    original_chunks = await load_chunks_for_set(
        session_factory,
        original_active.id,
    )

    failing_provider = FakeEmbeddingProvider()
    failing_provider.should_fail = True

    second_service, _ = create_service(
        session_factory,
        chunk_size=150,
        chunk_overlap=20,
        embedding_provider=failing_provider,
    )

    with pytest.raises(RuntimeError, match="Simulated embedding failure"):
        await second_service.process_document_version(version_id)

    sets_after_failure = await load_chunk_sets(
        session_factory,
        version_id,
    )

    active_after_failure = [
        item for item in sets_after_failure if item.is_active
    ]

    assert len(active_after_failure) == 1
    assert active_after_failure[0].id == original_active.id

    chunks_after_failure = await load_chunks_for_set(
        session_factory,
        original_active.id,
    )

    assert len(chunks_after_failure) == len(original_chunks)

    state = await load_document_state(session_factory, document_id)
    assert state["indexed_version_id"] == version_id


# ---------------------------------------------------------------------
# 5. A newer website version arriving during embedding blocks stale activation
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_newer_version_prevents_stale_activation(
    integration_db,
    seed_document_version,
    seed_new_document_version,
):
    session_factory = integration_db

    document_id, old_version_id = await seed_document_version(
        cleaned_content="Old website content\nOld licence requirements"
    )

    blocking_provider = BlockingEmbeddingProvider()

    service, _ = create_service(
        session_factory,
        embedding_provider=blocking_provider,
    )

    processing_task = asyncio.create_task(
        service.process_document_version(old_version_id)
    )

    embedding_started = await asyncio.to_thread(
        blocking_provider.started.wait,
        10,
    )

    assert embedding_started, "Embedding did not start"

    try:
        new_version_id = await seed_new_document_version(
            document_id=document_id,
            cleaned_content="New website content\nUpdated licence requirements",
        )

        blocking_provider.release.set()

        # The service should detect that old_version_id is no longer current.
        with pytest.raises((ValueError, RuntimeError)):
            await processing_task

    finally:
        blocking_provider.release.set()

        if not processing_task.done():
            await processing_task

    state = await load_document_state(session_factory, document_id)

    assert state["current_version_id"] == new_version_id
    assert state["indexed_version_id"] is None

    old_sets = await load_chunk_sets(session_factory, old_version_id)
    assert not any(item.is_active for item in old_sets)


# ---------------------------------------------------------------------
# 6. Failed database transaction rolls back new chunks and activation
# ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_database_failure_rolls_back_new_chunk_set(
    integration_db,
    seed_document_version,
):
    session_factory = integration_db

    document_id, version_id = await seed_document_version(
        cleaned_content="Mainland company formation\nLicence requirements"
    )

    initial_service, _ = create_service(
        session_factory,
        chunk_size=100,
        chunk_overlap=10,
    )

    await initial_service.process_document_version(version_id)

    before_sets = await load_chunk_sets(session_factory, version_id)
    original_active = next(item for item in before_sets if item.is_active)

    before_chunks = await load_chunks_for_set(
        session_factory,
        original_active.id,
    )

    failing_service, _ = create_service(
        session_factory,
        chunk_size=150,
        chunk_overlap=20,
    )

    def fail_before_flush(session, flush_context, instances):
        if any(
            isinstance(obj, DocumentChunk)
            for obj in session.new
        ):
            raise RuntimeError("Simulated database insertion failure")

    event.listen(Session, "before_flush", fail_before_flush)

    try:
        with pytest.raises(
            RuntimeError,
            match="Simulated database insertion failure",
        ):
            await failing_service.process_document_version(version_id)
    finally:
        event.remove(Session, "before_flush", fail_before_flush)

    after_sets = await load_chunk_sets(session_factory, version_id)

    active_after = [item for item in after_sets if item.is_active]

    assert len(active_after) == 1
    assert active_after[0].id == original_active.id

    # No second chunk set should have been committed.
    assert len(after_sets) == 1

    after_chunks = await load_chunks_for_set(
        session_factory,
        original_active.id,
    )

    assert len(after_chunks) == len(before_chunks)

    state = await load_document_state(session_factory, document_id)
    assert state["indexed_version_id"] == version_id
