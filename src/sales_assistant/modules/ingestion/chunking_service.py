from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from sales_assistant.core.config import settings
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
)
from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
    DocumentChunkSet,
)
from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)
from sales_assistant.modules.ingestion.chunker import DocumentChunker
from sales_assistant.modules.ingestion.hashing import generate_content_hash


SessionFactory = async_sessionmaker[AsyncSession]


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    document_version_id: UUID
    chunks_created: int
    already_processed: bool
    profile_hash: str


class DocumentChunkingService:
    """
    Processes the latest ingested document version.

    A chunk set is activated only after all chunks and embeddings
    have been persisted successfully.

    The document's indexed_version_id is updated in the same
    transaction as chunk-set activation.
    """

    CHUNKER_VERSION = "1.1.0"

    def __init__(
        self,
        session_factory: SessionFactory,
        chunker: DocumentChunker,
        embedding_provider: HuggingFaceEmbeddingProvider,
    ) -> None:
        self.session_factory = session_factory
        self.chunker = chunker
        self.embedding_provider = embedding_provider

    
    def _build_processing_profile(
        self,
        metadata_hash: str = "unclassified",
    ) -> dict[str, Any]:
        """Return the complete configuration used for processing."""

        return {
            "chunker": {
                "name": "paragraph_aware_token_chunker",
                "version": self.CHUNKER_VERSION,
                "chunk_size": self.chunker.chunk_size,
                "chunk_overlap": self.chunker.chunk_overlap,
                "tokenizer": getattr(
                    self.chunker.tokenizer,
                    "name_or_path",
                    settings.embedding_model,
                ),
            },
            "embedding": {
                "provider": "sentence_transformers",
                "model": self.embedding_provider.model_name,
                "dimensions": self.embedding_provider.dimensions,
                "normalized": True,
            },
            "metadata": {
                "metadata_hash": metadata_hash,
                "schema_version": "1.0.0",
                "extractor_version": "1.0.0",
            },
        }

    def _generate_profile_hash(
        self,
        profile: dict[str, Any],
    ) -> str:
        """Generate a deterministic SHA-256 processing-profile hash."""

        serialized = json.dumps(
            profile,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return generate_content_hash(serialized)

    
    def _generate_metadata_hash(
        self,
        extraction_metadata: dict[str, Any],
    ) -> str:
        """
        Generate a deterministic hash of business metadata.

        Only business metadata and its provenance affect
        the chunk processing profile.
        """

        metadata_payload = {
            "business_metadata": extraction_metadata.get(
                "business_metadata",
                {},
            ),
            "metadata_provenance": extraction_metadata.get(
                "metadata_provenance",
                {},
            ),
        }

        serialized = json.dumps(
            metadata_payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return generate_content_hash(serialized)


    async def process_document_version(
        self,
        document_version_id: UUID,
    ) -> ChunkingResult:
        """
        Chunk, embed and atomically activate a document version.

        Only the document's latest ingested version can be processed.
        """


        # ---------------------------------------------------------
        # 1. Read document content.
        # ---------------------------------------------------------

        async with self.session_factory() as session:
            result = await session.execute(
                select(
                    Document.id,
                    Document.current_version_id,
                    Document.title,
                    DocumentVersion.cleaned_content,
                    DocumentVersion.extraction_metadata,
                )
                .join(
                    DocumentVersion,
                    DocumentVersion.document_id == Document.id,
                )
                .where(
                    DocumentVersion.id == document_version_id,
                )
            )

            document_data = result.one_or_none()

            if document_data is None:
                raise ValueError(
                    f"Document version not found: {document_version_id}"
                )

            if document_data.current_version_id != document_version_id:
                raise ValueError(
                    "Cannot process an outdated document version. "
                    "Only the latest ingested version may be indexed."
                )

            document_id = document_data.id
            cleaned_content = document_data.cleaned_content
            extraction_metadata = (
                document_data.extraction_metadata or {}
            )
            document_title = document_data.title
        # ---------------------------------------------------------
        # Build metadata-aware processing profile.
        # ---------------------------------------------------------

        metadata_hash = self._generate_metadata_hash(
            extraction_metadata
        )

        profile = self._build_processing_profile(
            metadata_hash
        )

        profile_hash = self._generate_profile_hash(profile)

        # Skip processing only when both content version and
        # metadata-aware processing profile are already indexed.
        if await self._is_already_processed(
            document_version_id,
            profile_hash,
        ):
            return ChunkingResult(
                document_version_id=document_version_id,
                chunks_created=0,
                already_processed=True,
                profile_hash=profile_hash,
            )

        # ---------------------------------------------------------
        # 2. Generate chunks.
        # ---------------------------------------------------------

        chunks = self.chunker.chunk_text(cleaned_content)

        if not chunks:
            raise ValueError(
                "Document produced no chunks. "
                "The document will not be activated."
            )

        # ---------------------------------------------------------
        # 3. Generate embeddings outside the DB transaction.
        # ---------------------------------------------------------

        embeddings = await asyncio.to_thread(
            self.embedding_provider.embed_texts,
            [chunk.content for chunk in chunks],
        )

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

        embedding_array = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(chunks),
            self.embedding_provider.dimensions,
        )

        if embedding_array.shape != expected_shape:
            raise ValueError(
                f"Invalid embedding shape: {embedding_array.shape}; "
                f"expected {expected_shape}."
            )

        if not np.isfinite(embedding_array).all():
            raise ValueError(
                "Embeddings contain NaN or infinite values."
            )

        source_url = extraction_metadata.get("source_url")

        business_metadata = extraction_metadata.get(
            "business_metadata",
            {},
        )

        metadata_provenance = extraction_metadata.get(
            "metadata_provenance",
            {},
        )

        records: list[DocumentChunk] = []

        for chunk, embedding in zip(chunks, embeddings):
            records.append(
                DocumentChunk(
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    embedding=embedding,
                    content_hash=generate_content_hash(chunk.content),
                    chunk_metadata={
                        "document_title": document_title,
                        "source_url": source_url,
                        "chunk_index": chunk.chunk_index,
                        "chunk_size": self.chunker.chunk_size,
                        "chunk_overlap": self.chunker.chunk_overlap,

                        # Business metadata inherited from the page.
                        "business_metadata": business_metadata,

                        # Metadata classifier information.
                        "metadata_provenance": metadata_provenance,
                        "metadata_hash": metadata_hash,

                        # Processing information.
                        "processing_profile_hash": profile_hash,
                        "embedding_model": self.embedding_provider.model_name,
                        "embedding_dimensions": self.embedding_provider.dimensions,
                    },
                )
            )

        # ---------------------------------------------------------
        # 4. Persist and activate atomically.
        # ---------------------------------------------------------

        async with self.session_factory() as session:
            async with session.begin():

                # Lock the document so concurrent processing cannot
                # activate competing versions for the same document.
                document = await session.scalar(
                    select(Document)
                    .where(Document.id == document_id)
                    .with_for_update()
                )

                if document is None:
                    raise ValueError(
                        f"Document no longer exists: {document_id}"
                    )

                # Recheck freshness after embedding generation.
                if document.current_version_id != document_version_id:
                    raise ValueError(
                        "The document changed while embeddings were "
                        "being generated. Discarding stale processing."
                    )

                # Check whether this exact profile already exists.
                chunk_set = await session.scalar(
                    select(DocumentChunkSet)
                    .where(
                        DocumentChunkSet.document_version_id
                        == document_version_id,
                        DocumentChunkSet.profile_hash == profile_hash,
                    )
                    .with_for_update()
                )

                if chunk_set is not None and chunk_set.is_active:
                    existing_count = await session.scalar(
                        select(func.count())
                        .select_from(DocumentChunk)
                        .where(
                            DocumentChunk.chunk_set_id == chunk_set.id
                        )
                    )

                    if existing_count and existing_count > 0:
                        document.indexed_version_id = document_version_id

                        return ChunkingResult(
                            document_version_id=document_version_id,
                            chunks_created=0,
                            already_processed=True,
                            profile_hash=profile_hash,
                        )

                # Reuse an existing inactive set if one exists.
                if chunk_set is None:
                    chunk_set = DocumentChunkSet(
                        document_version_id=document_version_id,
                        profile_hash=profile_hash,
                        processing_profile=profile,
                        is_active=False,
                    )
                    session.add(chunk_set)
                    await session.flush()

                else:
                    # Remove incomplete or obsolete chunks belonging
                    # to this inactive processing profile.
                    await session.execute(
                        delete(DocumentChunk).where(
                            DocumentChunk.chunk_set_id == chunk_set.id
                        )
                    )

                    chunk_set.processing_profile = profile

                # Assign the new chunk set to every record.
                for record in records:
                    record.chunk_set_id = chunk_set.id

                session.add_all(records)
                await session.flush()

                # Verify persisted chunk count before activation.
                persisted_count = await session.scalar(
                    select(func.count())
                    .select_from(DocumentChunk)
                    .where(
                        DocumentChunk.chunk_set_id == chunk_set.id
                    )
                )

                if persisted_count != len(records):
                    raise RuntimeError(
                        "Persisted chunk count does not match "
                        "the expected chunk count."
                    )

                # Deactivate all previously active chunk sets belonging
                # to other versions of this document.
                await session.execute(
                    update(DocumentChunkSet)
                    .where(
                        DocumentChunkSet.document_version_id.in_(
                            select(DocumentVersion.id).where(
                                DocumentVersion.document_id == document_id
                            )
                        ),
                        DocumentChunkSet.id != chunk_set.id,
                        DocumentChunkSet.is_active.is_(True),
                    )
                    .values(is_active=False)
                )

                # Activate the successfully persisted chunk set.
                chunk_set.is_active = True

                # Publish the successfully indexed version.
                document.indexed_version_id = document_version_id

                await session.flush()

        return ChunkingResult(
            document_version_id=document_version_id,
            chunks_created=len(records),
            already_processed=False,
            profile_hash=profile_hash,
        )
    
    
    async def _is_already_processed(
        self,
        document_version_id: UUID,
        profile_hash: str,
    ) -> bool:
        async with self.session_factory() as session:
            result = await session.execute(
                select(DocumentChunkSet.id)
                .join(
                    DocumentVersion,
                    DocumentVersion.id
                    == DocumentChunkSet.document_version_id,
                )
                .join(
                    Document,
                    Document.id == DocumentVersion.document_id,
                )
                .where(
                    DocumentChunkSet.document_version_id
                    == document_version_id,
                    DocumentChunkSet.profile_hash == profile_hash,
                    DocumentChunkSet.is_active.is_(True),
                    Document.indexed_version_id == document_version_id,
                    Document.current_version_id == document_version_id,
                )
            )

            return result.scalar_one_or_none() is not None
