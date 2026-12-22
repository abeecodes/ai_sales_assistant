
from __future__ import annotations

import asyncio
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from sqlalchemy import func, select

# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

REPORT_DIR = PROJECT_ROOT / "reports" / "evaluations"
REPORT_PATH = REPORT_DIR / "document_quality_audit.csv"

# ---------------------------------------------------------
# Configurable quality thresholds
# ---------------------------------------------------------

MIN_CONTENT_LENGTH = 300
REVIEW_CONTENT_LENGTH = 800
MIN_AVERAGE_CHUNK_LENGTH = 150

ARCHIVE_PATHS = (
    "/tag/",
    "/category/",
    "/author/",
)

# ---------------------------------------------------------
# Database models
# ---------------------------------------------------------

from sales_assistant.infrastructure.database.session import AsyncSessionLocal

from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
)

from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunkSet,
    DocumentChunk,
)


def classify_document(
    url: str,
    content_length: int,
    chunk_count: int,
    average_chunk_length: float,
    duplicate_count: int,
) -> tuple[str, list[str]]:

    reasons = []
    normalized_url = url.lower()

    # Archive pages are usually not useful as knowledge documents.
    if any(path in normalized_url for path in ARCHIVE_PATHS):
        reasons.append("archive_url")

    if content_length == 0:
        reasons.append("empty_content")

    if chunk_count == 0:
        reasons.append("no_active_chunks")

    # Strong exclusion indicators.
    if any(
        reason in reasons
        for reason in (
            "archive_url",
            "empty_content",
            "no_active_chunks",
        )
    ):
        return "EXCLUDE", reasons

    # Content quality warnings.
    if content_length < MIN_CONTENT_LENGTH:
        reasons.append("very_short_content")

    elif content_length < REVIEW_CONTENT_LENGTH:
        reasons.append("short_content")

    if (
        chunk_count > 0
        and average_chunk_length > 0
        and average_chunk_length < MIN_AVERAGE_CHUNK_LENGTH
    ):
        reasons.append("short_average_chunk_length")

    if duplicate_count > 1:
        reasons.append("duplicate_content_hash")

    if reasons:
        return "REVIEW", reasons

    return "KEEP", ["no_issue_detected"]


async def audit_documents():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    async with AsyncSessionLocal() as session:

        # -------------------------------------------------
        # 1. Fetch documents and their current versions
        # -------------------------------------------------

        document_query = (
            select(Document, WebsitePage, DocumentVersion)
            .join(WebsitePage, Document.page_id == WebsitePage.id)
            .outerjoin(
                DocumentVersion,
                Document.current_version_id == DocumentVersion.id,
            )
        )

        result = await session.execute(document_query)
        document_rows = result.all()

        print(f"Documents fetched: {len(document_rows)}")

        # -------------------------------------------------
        # 2. Get active chunk statistics by version
        # -------------------------------------------------

        chunk_query = (
            select(
                DocumentChunkSet.document_version_id,
                func.count(DocumentChunk.id).label("chunk_count"),
                func.avg(
                    func.length(DocumentChunk.content)
                ).label("average_chunk_length"),
            )
            .join(
                DocumentChunkSet,
                DocumentChunk.chunk_set_id == DocumentChunkSet.id,
            )
            .where(DocumentChunkSet.is_active.is_(True))
            .group_by(DocumentChunkSet.document_version_id)
        )

        chunk_result = await session.execute(chunk_query)

        chunk_stats = {
            str(row.document_version_id): {
                "chunk_count": int(row.chunk_count or 0),
                "average_chunk_length": float(
                    row.average_chunk_length or 0
                ),
            }
            for row in chunk_result.all()
        }

        # -------------------------------------------------
        # 3. Identify duplicate current-version content
        # -------------------------------------------------

        content_hashes = [
            version.content_hash
            for _, _, version in document_rows
            if version is not None and version.content_hash
        ]

        duplicate_hash_counts = Counter(content_hashes)

        # -------------------------------------------------
        # 4. Classify documents
        # -------------------------------------------------

        audit_rows = []

        for document, page, version in document_rows:

            url = page.normalized_url or page.url or ""

            if version is None:
                content_length = 0
                content_hash = None
                version_id = None
            else:
                content_length = len(version.cleaned_content or "")
                content_hash = version.content_hash
                version_id = str(version.id)

            stats = chunk_stats.get(
                version_id,
                {
                    "chunk_count": 0,
                    "average_chunk_length": 0,
                },
            )

            chunk_count = stats["chunk_count"]
            average_chunk_length = stats["average_chunk_length"]

            duplicate_count = (
                duplicate_hash_counts.get(content_hash, 0)
                if content_hash
                else 0
            )

            classification, reasons = classify_document(
                url=url,
                content_length=content_length,
                chunk_count=chunk_count,
                average_chunk_length=average_chunk_length,
                duplicate_count=duplicate_count,
            )

            audit_rows.append({
                "document_id": str(document.id),
                "version_id": version_id or "",
                "title": document.title or "",
                "source_url": page.url or "",
                "normalized_url": page.normalized_url or "",
                "is_active": document.is_active,
                "content_length": content_length,
                "chunk_count": chunk_count,
                "average_chunk_length": round(
                    average_chunk_length, 2
                ),
                "content_hash": content_hash or "",
                "duplicate_count": duplicate_count,
                "classification": classification,
                "reason": "; ".join(reasons),
            })

    # -----------------------------------------------------
    # 5. Write CSV report
    # -----------------------------------------------------

    fieldnames = [
        "document_id",
        "version_id",
        "title",
        "source_url",
        "normalized_url",
        "is_active",
        "content_length",
        "chunk_count",
        "average_chunk_length",
        "content_hash",
        "duplicate_count",
        "classification",
        "reason",
    ]

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(audit_rows)

    # -----------------------------------------------------
    # 6. Print summary
    # -----------------------------------------------------

    classifications = Counter(
        row["classification"] for row in audit_rows
    )

    print("\n========== DOCUMENT QUALITY AUDIT ==========")

    print(f"Total documents: {len(audit_rows)}")
    print(f"KEEP: {classifications['KEEP']}")
    print(f"REVIEW: {classifications['REVIEW']}")
    print(f"EXCLUDE: {classifications['EXCLUDE']}")

    print("\n========== REPORT ==========")
    print(f"Saved to: {REPORT_PATH}")

    print("\nAudit completed. No database records were modified.")


if __name__ == "__main__":
    asyncio.run(audit_documents())
