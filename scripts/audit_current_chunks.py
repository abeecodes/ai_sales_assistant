from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from sales_assistant.core.config import settings

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
)
from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunkSet,
    DocumentChunk,
)
from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)
from sales_assistant.modules.ingestion.chunker import (
    get_document_chunker,
)
from sales_assistant.modules.ingestion.chunking_service import (
    DocumentChunkingService,
)
from sales_assistant.modules.ingestion.hashing import (
    generate_content_hash,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
)

REPORT_FILE = REPORT_DIR / "current_chunk_integrity_audit.json"

EXPECTED_DIMENSIONS = settings.embedding_dimensions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def get_embedding_dimension(embedding: Any) -> int | None:
    """Return the stored embedding dimension without modifying it."""

    if embedding is None:
        return None

    try:
        return len(embedding)
    except TypeError:
        return None


def add_issue(
    issues: list[dict[str, Any]],
    code: str,
    message: str,
    **details: Any,
) -> None:
    issues.append(
        {
            "code": code,
            "message": message,
            **details,
        }
    )


# ---------------------------------------------------------
# MAIN AUDIT
# ---------------------------------------------------------

async def run_audit() -> dict[str, Any]:

    logger.info("Starting current-version chunk integrity audit.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Use the same tokenizer and chunk configuration as ingestion.
    chunker = get_document_chunker()

    # This constructor does not load the SentenceTransformer model.
    embedding_provider = HuggingFaceEmbeddingProvider()

    # Reuse the production processing-profile implementation.
    chunking_service = DocumentChunkingService(
        session_factory=AsyncSessionLocal,
        chunker=chunker,
        embedding_provider=embedding_provider,
    )

    current_profile = chunking_service._build_processing_profile()
    expected_profile_hash = (
        chunking_service._generate_profile_hash(current_profile)
    )

    issues: list[dict[str, Any]] = []

    summary = {
        "current_documents": 0,
        "documents_with_indexed_current_version": 0,
        "documents_with_active_chunk_set": 0,
        "documents_with_matching_profile": 0,
        "documents_with_matching_chunk_count": 0,
        "documents_with_matching_chunk_content": 0,
        "expected_chunks_total": 0,
        "stored_chunks_total": 0,
        "chunks_with_matching_content": 0,
        "chunks_with_mismatched_content": 0,
        "chunks_with_missing_embeddings": 0,
        "chunks_with_invalid_embedding_dimensions": 0,
        "chunks_with_invalid_content_hash": 0,
        "chunks_with_invalid_token_count": 0,
    }

    # -----------------------------------------------------
    # 1. Fetch current document versions.
    # -----------------------------------------------------

    async with AsyncSessionLocal() as session:

        result = await session.execute(
            select(
                Document.id,
                Document.title,
                Document.current_version_id,
                Document.indexed_version_id,
                DocumentVersion.id.label("version_id"),
                DocumentVersion.version_number,
                DocumentVersion.cleaned_content,
            )
            .join(
                DocumentVersion,
                DocumentVersion.id == Document.current_version_id,
            )
            .where(
                Document.current_version_id.is_not(None),
            )
            .order_by(Document.id)
        )

        current_documents = result.all()

        summary["current_documents"] = len(current_documents)

        logger.info(
            "Found %s current document versions.",
            len(current_documents),
        )

        # -------------------------------------------------
        # 2. Fetch active chunk sets for current versions.
        # -------------------------------------------------

        version_ids = [
            row.version_id
            for row in current_documents
        ]

        active_sets_result = await session.execute(
            select(DocumentChunkSet)
            .where(
                DocumentChunkSet.document_version_id.in_(version_ids),
                DocumentChunkSet.is_active.is_(True),
            )
        )

        active_sets = active_sets_result.scalars().all()

        active_sets_by_version = {
            chunk_set.document_version_id: chunk_set
            for chunk_set in active_sets
        }

        # -------------------------------------------------
        # 3. Fetch all chunks belonging to active sets.
        # -------------------------------------------------

        active_set_ids = [
            chunk_set.id
            for chunk_set in active_sets
        ]

        chunks_by_set: dict[Any, list[DocumentChunk]] = {}

        if active_set_ids:

            chunks_result = await session.execute(
                select(DocumentChunk)
                .where(
                    DocumentChunk.chunk_set_id.in_(active_set_ids)
                )
                .order_by(
                    DocumentChunk.chunk_set_id,
                    DocumentChunk.chunk_index,
                )
            )

            stored_chunks = chunks_result.scalars().all()

            for stored_chunk in stored_chunks:
                chunks_by_set.setdefault(
                    stored_chunk.chunk_set_id,
                    [],
                ).append(stored_chunk)

        # -------------------------------------------------
        # 4. Audit every current document version.
        # -------------------------------------------------

        for document in current_documents:

            document_id = str(document.id)
            version_id = str(document.version_id)

            document_title = document.title or "Untitled"

            logger.info(
                "Auditing: %s | Version %s",
                document_title,
                document.version_number,
            )

            document_issues_before = len(issues)

            # ---------------------------------------------
            # Check indexed version pointer.
            # ---------------------------------------------

            if document.indexed_version_id == document.version_id:
                summary[
                    "documents_with_indexed_current_version"
                ] += 1
            else:
                add_issue(
                    issues,
                    "INDEXED_VERSION_MISMATCH",
                    "Indexed version does not match current version.",
                    document_id=document_id,
                    version_id=version_id,
                    indexed_version_id=(
                        str(document.indexed_version_id)
                        if document.indexed_version_id
                        else None
                    ),
                )

            # ---------------------------------------------
            # Check active chunk set.
            # ---------------------------------------------

            chunk_set = active_sets_by_version.get(
                document.version_id
            )

            if chunk_set is None:

                add_issue(
                    issues,
                    "MISSING_ACTIVE_CHUNK_SET",
                    "Current version has no active chunk set.",
                    document_id=document_id,
                    version_id=version_id,
                )

                continue

            summary["documents_with_active_chunk_set"] += 1

            # ---------------------------------------------
            # Check processing profile.
            # ---------------------------------------------

            stored_profile = chunk_set.processing_profile or {}

            if chunk_set.profile_hash == expected_profile_hash:
                summary["documents_with_matching_profile"] += 1
            else:
                add_issue(
                    issues,
                    "PROFILE_HASH_MISMATCH",
                    "Active chunk set uses a different processing profile.",
                    document_id=document_id,
                    version_id=version_id,
                    stored_profile_hash=chunk_set.profile_hash,
                    expected_profile_hash=expected_profile_hash,
                    stored_profile=stored_profile,
                    expected_profile=current_profile,
                )

            if stored_profile != current_profile:
                add_issue(
                    issues,
                    "PROCESSING_PROFILE_CONTENT_MISMATCH",
                    "Stored processing profile differs from current configuration.",
                    document_id=document_id,
                    version_id=version_id,
                )

            # ---------------------------------------------
            # Regenerate expected chunks.
            # ---------------------------------------------

            expected_chunks = chunker.chunk_text(
                document.cleaned_content
            )

            stored_version_chunks = chunks_by_set.get(
                chunk_set.id,
                [],
            )

            summary["expected_chunks_total"] += len(expected_chunks)
            summary["stored_chunks_total"] += len(
                stored_version_chunks
            )

            if not expected_chunks:
                add_issue(
                    issues,
                    "NO_EXPECTED_CHUNKS",
                    "Current cleaned content generated no chunks.",
                    document_id=document_id,
                    version_id=version_id,
                )

            if not stored_version_chunks:
                add_issue(
                    issues,
                    "EMPTY_ACTIVE_CHUNK_SET",
                    "Active chunk set contains no stored chunks.",
                    document_id=document_id,
                    version_id=version_id,
                )

            # ---------------------------------------------
            # Compare chunk counts.
            # ---------------------------------------------

            if len(expected_chunks) == len(stored_version_chunks):
                summary[
                    "documents_with_matching_chunk_count"
                ] += 1
            else:
                add_issue(
                    issues,
                    "CHUNK_COUNT_MISMATCH",
                    "Stored chunk count differs from regenerated chunk count.",
                    document_id=document_id,
                    version_id=version_id,
                    expected_count=len(expected_chunks),
                    stored_count=len(stored_version_chunks),
                )

            # ---------------------------------------------
            # Compare each chunk.
            # ---------------------------------------------

            max_chunks = max(
                len(expected_chunks),
                len(stored_version_chunks),
            )

            document_content_matches = True

            for index in range(max_chunks):

                expected = (
                    expected_chunks[index]
                    if index < len(expected_chunks)
                    else None
                )

                stored = (
                    stored_version_chunks[index]
                    if index < len(stored_version_chunks)
                    else None
                )

                if expected is None:
                    document_content_matches = False

                    add_issue(
                        issues,
                        "EXTRA_STORED_CHUNK",
                        "Stored chunk has no corresponding regenerated chunk.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                        stored_chunk_id=str(stored.id),
                    )

                    continue

                if stored is None:
                    document_content_matches = False

                    add_issue(
                        issues,
                        "MISSING_STORED_CHUNK",
                        "Expected chunk is missing from the active chunk set.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                    )

                    continue

                # Check actual index.
                if stored.chunk_index != expected.chunk_index:

                    document_content_matches = False

                    add_issue(
                        issues,
                        "CHUNK_INDEX_MISMATCH",
                        "Stored chunk index differs from expected index.",
                        document_id=document_id,
                        version_id=version_id,
                        expected_index=expected.chunk_index,
                        stored_index=stored.chunk_index,
                        stored_chunk_id=str(stored.id),
                    )

                # Compare exact regenerated content.
                if stored.content != expected.content:

                    document_content_matches = False

                    add_issue(
                        issues,
                        "CHUNK_CONTENT_MISMATCH",
                        "Stored content differs from regenerated content.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                        stored_chunk_id=str(stored.id),
                        expected_preview=expected.content[:200],
                        stored_preview=stored.content[:200],
                    )
                else:
                    summary["chunks_with_matching_content"] += 1

                # Compare token count.
                if stored.token_count != expected.token_count:

                    summary["chunks_with_invalid_token_count"] += 1

                    add_issue(
                        issues,
                        "TOKEN_COUNT_MISMATCH",
                        "Stored token count differs from regenerated token count.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                        expected_token_count=expected.token_count,
                        stored_token_count=stored.token_count,
                    )

                # Verify content hash.
                expected_hash = generate_content_hash(
                    expected.content
                )

                if stored.content_hash != expected_hash:

                    summary["chunks_with_invalid_content_hash"] += 1

                    add_issue(
                        issues,
                        "CONTENT_HASH_MISMATCH",
                        "Stored chunk content hash is incorrect.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                        expected_hash=expected_hash,
                        stored_hash=stored.content_hash,
                    )

                # Verify embedding exists.
                if stored.embedding is None:

                    summary["chunks_with_missing_embeddings"] += 1

                    add_issue(
                        issues,
                        "MISSING_EMBEDDING",
                        "Stored chunk has no embedding.",
                        document_id=document_id,
                        version_id=version_id,
                        chunk_index=index,
                        stored_chunk_id=str(stored.id),
                    )

                else:

                    dimension = get_embedding_dimension(
                        stored.embedding
                    )

                    if dimension != EXPECTED_DIMENSIONS:

                        summary[
                            "chunks_with_invalid_embedding_dimensions"
                        ] += 1

                        add_issue(
                            issues,
                            "INVALID_EMBEDDING_DIMENSION",
                            "Stored embedding dimension is incorrect.",
                            document_id=document_id,
                            version_id=version_id,
                            chunk_index=index,
                            expected_dimension=EXPECTED_DIMENSIONS,
                            actual_dimension=dimension,
                        )

            if document_content_matches:
                summary[
                    "documents_with_matching_chunk_content"
                ] += 1

            if len(issues) == document_issues_before:
                logger.info("PASS: %s", document_title)
            else:
                logger.warning(
                    "ISSUES FOUND: %s",
                    document_title,
                )

    # -----------------------------------------------------
    # 5. Build final report.
    # -----------------------------------------------------

    issue_counts: dict[str, int] = {}

    for issue in issues:
        code = issue["code"]
        issue_counts[code] = issue_counts.get(code, 0) + 1

    report = {
        "audit_metadata": {
            "audit_name": "current_version_chunk_integrity_audit",
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "read_only": True,
            "expected_embedding_dimensions": EXPECTED_DIMENSIONS,
            "expected_processing_profile_hash": expected_profile_hash,
            "processing_profile": current_profile,
        },
        "summary": summary,
        "issue_counts": issue_counts,
        "total_issues": len(issues),
        "status": "PASS" if not issues else "FAIL",
        "issues": issues,
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    logger.info("----------------------------------------")
    logger.info("AUDIT COMPLETED")
    logger.info("Status: %s", report["status"])
    logger.info("Current documents: %s", summary["current_documents"])
    logger.info("Expected chunks: %s", summary["expected_chunks_total"])
    logger.info("Stored chunks: %s", summary["stored_chunks_total"])
    logger.info("Total issues: %s", len(issues))
    logger.info("Report: %s", REPORT_FILE)
    logger.info("----------------------------------------")

    return report


if __name__ == "__main__":

    try:
        asyncio.run(run_audit())

    except Exception:
        logger.exception("Chunk integrity audit failed.")
        raise