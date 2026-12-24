
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.source import (
    WebsitePage,
    Document,
    DocumentVersion,
)


@dataclass(frozen=True)
class VersioningResult:
    document_id: UUID
    version_id: UUID
    version_number: int
    content_changed: bool
    metadata_changed: bool = False


async def save_document_version(
    session: AsyncSession,
    *,
    page_id: UUID,
    document_type: str,
    title: str | None,
    content_hash: str,
    cleaned_content: str,
    raw_content: str | None = None,
    extraction_metadata: dict[str, Any] | None = None,
    http_status: int = 200,
) -> VersioningResult:

    if not 200 <= http_status < 300:
        raise ValueError(
            f"Cannot version unsuccessful HTTP response: {http_status}"
        )

    if len(content_hash) != 64:
        raise ValueError(
            "content_hash must be a SHA-256 hexadecimal hash"
        )

    if not cleaned_content.strip():
        raise ValueError("cleaned_content cannot be empty")

    metadata = extraction_metadata or {}

    async with session.begin():

        # Lock page to serialize ingestion attempts.
        page_result = await session.execute(
            select(WebsitePage)
            .where(WebsitePage.id == page_id)
            .with_for_update()
        )

        page = page_result.scalar_one_or_none()

        if page is None:
            raise ValueError(f"WebsitePage not found: {page_id}")

        # Find the document belonging to this page.
        document_result = await session.execute(
            select(Document)
            .where(
                Document.page_id == page.id,
                Document.document_type == document_type,
            )
            .with_for_update()
        )

        document = document_result.scalar_one_or_none()

        if document is None:
            document = Document(
                page_id=page.id,
                document_type=document_type,
                title=title,
                is_active=True,
            )

            session.add(document)
            await session.flush()

        else:
            document.title = title

        # Retrieve latest version.
        latest_result = await session.execute(
            select(DocumentVersion)
            .where(DocumentVersion.document_id == document.id)
            .order_by(DocumentVersion.version_number.desc())
            .limit(1)
        )

        latest_version = latest_result.scalar_one_or_none()

        # --------------------------------------------------
        # Content unchanged: update metadata if necessary.
        # --------------------------------------------------

        if (
            latest_version is not None
            and latest_version.content_hash == content_hash
        ):

            existing_metadata = (
                latest_version.extraction_metadata or {}
            )

            metadata_changed = existing_metadata != metadata

            if metadata_changed:
                latest_version.extraction_metadata = metadata

            page.content_hash = content_hash
            page.http_status = http_status
            page.crawl_status = "completed"
            page.last_crawled_at = datetime.now(timezone.utc)
            page.error_message = None

            return VersioningResult(
                document_id=document.id,
                version_id=latest_version.id,
                version_number=latest_version.version_number,
                content_changed=False,
                metadata_changed=metadata_changed,
            )

        # --------------------------------------------------
        # Content changed: create a new document version.
        # --------------------------------------------------

        next_version_number = (
            latest_version.version_number + 1
            if latest_version is not None
            else 1
        )

        new_version = DocumentVersion(
            document_id=document.id,
            version_number=next_version_number,
            content_hash=content_hash,
            raw_content=raw_content,
            cleaned_content=cleaned_content,
            extraction_metadata=metadata,
        )

        session.add(new_version)
        await session.flush()

        document.current_version_id = new_version.id

        page.content_hash = content_hash
        page.http_status = http_status
        page.crawl_status = "completed"
        page.last_crawled_at = datetime.now(timezone.utc)
        page.error_message = None

        return VersioningResult(
            document_id=document.id,
            version_id=new_version.id,
            version_number=new_version.version_number,
            content_changed=True,
            metadata_changed=False,
        )
