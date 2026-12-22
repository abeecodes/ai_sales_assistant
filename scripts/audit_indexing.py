
from __future__ import annotations
from pathlib import Path
import asyncio
import json
from collections import defaultdict
from typing import Any
from uuid import UUID

from sqlalchemy import func, select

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


async def audit_database() -> dict[str, Any]:
    report: dict[str, Any] = {
        "summary": {},
        "issues": {
            "missing_current_version": [],
            "missing_indexed_version": [],
            "version_pointer_mismatch": [],
            "invalid_current_version_owner": [],
            "invalid_indexed_version_owner": [],
            "missing_active_chunk_set": [],
            "empty_active_chunk_set": [],
            "missing_embeddings": [],
        },
    }

    async with AsyncSessionLocal() as session:

        # --------------------------------------------------
        # 1. Load documents and their version pointers.
        # --------------------------------------------------

        documents_result = await session.execute(
            select(
                Document.id,
                Document.current_version_id,
                Document.indexed_version_id,
                Document.is_active,
                Document.title,
            )
        )

        documents = documents_result.all()

        # --------------------------------------------------
        # 2. Load version ownership.
        # --------------------------------------------------

        versions_result = await session.execute(
            select(
                DocumentVersion.id,
                DocumentVersion.document_id,
            )
        )

        version_owner: dict[UUID, UUID] = {
            version_id: document_id
            for version_id, document_id in versions_result.all()
        }

        # --------------------------------------------------
        # 3. Aggregate chunk-set information.
        # --------------------------------------------------

        chunk_sets_result = await session.execute(
            select(
                DocumentChunkSet.id,
                DocumentChunkSet.document_version_id,
                DocumentChunkSet.is_active,
                func.count(DocumentChunk.id).label("chunk_count"),
                func.count(
                    DocumentChunk.id
                ).filter(
                    DocumentChunk.embedding.is_(None)
                ).label("missing_embedding_count"),
            )
            .outerjoin(
                DocumentChunk,
                DocumentChunk.chunk_set_id == DocumentChunkSet.id,
            )
            .group_by(
                DocumentChunkSet.id,
                DocumentChunkSet.document_version_id,
                DocumentChunkSet.is_active,
            )
        )

        chunk_sets_by_version: dict[UUID, list[dict[str, Any]]] = (
            defaultdict(list)
        )

        all_chunk_sets = chunk_sets_result.all()

        for row in all_chunk_sets:
            chunk_sets_by_version[row.document_version_id].append(
                {
                    "chunk_set_id": str(row.id),
                    "is_active": row.is_active,
                    "chunk_count": row.chunk_count,
                    "missing_embedding_count": (
                        row.missing_embedding_count
                    ),
                }
            )

        # --------------------------------------------------
        # 4. Document-level checks.
        # --------------------------------------------------

        for document in documents:
            document_id = document.id
            current_id = document.current_version_id
            indexed_id = document.indexed_version_id

            details = {
                "document_id": str(document_id),
                "title": document.title,
            }

            if current_id is None:
                report["issues"]["missing_current_version"].append(
                    details
                )
                continue

            if indexed_id is None:
                report["issues"]["missing_indexed_version"].append(
                    details
                )

            if (
                indexed_id is not None
                and current_id != indexed_id
            ):
                report["issues"]["version_pointer_mismatch"].append(
                    {
                        **details,
                        "current_version_id": str(current_id),
                        "indexed_version_id": str(indexed_id),
                    }
                )

            if version_owner.get(current_id) != document_id:
                report["issues"][
                    "invalid_current_version_owner"
                ].append(details)

            if (
                indexed_id is not None
                and version_owner.get(indexed_id) != document_id
            ):
                report["issues"][
                    "invalid_indexed_version_owner"
                ].append(details)

            # --------------------------------------------------
            # 5. Check the current version's active chunk set.
            # --------------------------------------------------

            current_sets = chunk_sets_by_version.get(
                current_id,
                [],
            )

            active_sets = [
                chunk_set
                for chunk_set in current_sets
                if chunk_set["is_active"]
            ]

            valid_active_sets = [
                chunk_set
                for chunk_set in active_sets
                if chunk_set["chunk_count"] > 0
            ]

            if not active_sets:
                report["issues"][
                    "missing_active_chunk_set"
                ].append(details)

            elif not valid_active_sets:
                report["issues"][
                    "empty_active_chunk_set"
                ].append(
                    {
                        **details,
                        "active_chunk_sets": active_sets,
                    }
                )

            # Report active sets containing chunks with NULL vectors.
            for chunk_set in valid_active_sets:
                if chunk_set["missing_embedding_count"] > 0:
                    report["issues"]["missing_embeddings"].append(
                        {
                            **details,
                            **chunk_set,
                        }
                    )

        # --------------------------------------------------
        # 6. Calculate overall statistics.
        # --------------------------------------------------

        total_chunks = sum(
            chunk_set["chunk_count"]
            for sets in chunk_sets_by_version.values()
            for chunk_set in sets
        )

        active_sets = [
            chunk_set
            for sets in chunk_sets_by_version.values()
            for chunk_set in sets
            if chunk_set["is_active"]
        ]

        inactive_sets = [
            chunk_set
            for sets in chunk_sets_by_version.values()
            for chunk_set in sets
            if not chunk_set["is_active"]
        ]

        report["summary"] = {
            "total_documents": len(documents),
            "total_versions": len(version_owner),
            "documents_with_current_version": sum(
                document.current_version_id is not None
                for document in documents
            ),
            "documents_with_indexed_version": sum(
                document.indexed_version_id is not None
                for document in documents
            ),
            "documents_with_matching_version_pointers": sum(
                document.current_version_id is not None
                and document.current_version_id
                == document.indexed_version_id
                for document in documents
            ),
            "total_chunk_sets": len(all_chunk_sets),
            "active_chunk_sets": len(active_sets),
            "inactive_chunk_sets": len(inactive_sets),
            "total_chunks": total_chunks,
            "chunks_with_missing_embeddings": sum(
                chunk_set["missing_embedding_count"]
                for sets in chunk_sets_by_version.values()
                for chunk_set in sets
            ),
        }

        report["issue_counts"] = {
            name: len(items)
            for name, items in report["issues"].items()
        }

    return report


async def main() -> None:
    report = await audit_database()

    print("\n========== DATABASE INDEXING AUDIT ==========\n")

    print(json.dumps(report, indent=4, default=str))

        # --------------------------------------------------
    # Save audit report inside reports/evaluations.
    # --------------------------------------------------

    output_dir = Path("reports") / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "indexing_audit_report.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print(f"\nAudit report saved to: {output_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
