
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.scraping.html_parser import (
    parse_html,
)

from sales_assistant.modules.ingestion.normalizer import (
    normalize_blocks,
    normalize_text,
    build_cleaned_content,
    serialize_blocks,
)

from sales_assistant.modules.ingestion.hashing import (
    generate_content_hash,
)

from sales_assistant.modules.ingestion.metadata_extractor import (
    BusinessMetadataExtractor,
)

from sales_assistant.modules.ingestion.versioning import (
    VersioningResult,
    save_document_version,
)


@dataclass(frozen=True)
class IngestionResult:
    page_id: UUID
    title: str
    versioning: VersioningResult
    block_count: int
    heading_count: int
    table_count: int
    link_count: int


def extract_heading_texts(headings: list[Any]) -> list[str]:
    """
    Convert parser heading objects into plain text.

    Supports both string headings and dictionary-based headings.
    """

    result = []

    for heading in headings:

        if isinstance(heading, str):
            value = heading

        elif isinstance(heading, dict):
            value = (
                heading.get("text")
                or heading.get("content")
                or heading.get("title")
                or ""
            )

        else:
            value = ""

        value = normalize_text(str(value))

        if value:
            result.append(value)

    return result


async def ingest_html_page(
    session: AsyncSession,
    *,
    page_id: UUID,
    page_url: str,
    html: str,
    http_status: int,
) -> IngestionResult:

    """
    Process an already-fetched HTML page.

    Steps:
        1. Validate HTTP response.
        2. Parse HTML.
        3. Normalize extracted blocks.
        4. Build readable content.
        5. Generate content hash.
        6. Extract business metadata.
        7. Save document version and metadata.

    The versioning function owns the database transaction.
    The supplied session must not have an active transaction.
    """

    # --------------------------------------------------
    # 1. Validate HTTP response
    # --------------------------------------------------

    if not 200 <= http_status < 300:
        raise ValueError(
            f"Cannot ingest unsuccessful HTTP response: {http_status}"
        )

    if not html or not html.strip():
        raise ValueError("HTML response is empty")

    # --------------------------------------------------
    # 2. Parse HTML
    # --------------------------------------------------

    parsed = parse_html(
        html,
        page_url=page_url,
    )

    title = normalize_text(parsed.get("title", ""))

    extracted_blocks = parsed.get("blocks", [])

    # --------------------------------------------------
    # 3. Normalize structured content
    # --------------------------------------------------

    normalized_blocks = normalize_blocks(
        extracted_blocks
    )

    if not normalized_blocks:
        raise ValueError(
            f"No meaningful content extracted from: {page_url}"
        )

    # --------------------------------------------------
    # 4. Build readable document content
    # --------------------------------------------------

    cleaned_content = build_cleaned_content(
        normalized_blocks
    )

    if not cleaned_content.strip():
        raise ValueError(
            f"Normalized content is empty: {page_url}"
        )

    # --------------------------------------------------
    # 5. Generate deterministic content hash
    # --------------------------------------------------

    serialized_content = serialize_blocks(
        normalized_blocks
    )

    content_hash = generate_content_hash(
        serialized_content
    )

    # --------------------------------------------------
    # 6. Extract page structure
    # --------------------------------------------------

    headings = parsed.get("headings", [])
    tables = parsed.get("tables", [])
    links = parsed.get("links", [])

    heading_texts = extract_heading_texts(headings)

    # --------------------------------------------------
    # 7. Extract business metadata
    # --------------------------------------------------

    metadata_extractor = BusinessMetadataExtractor()

    page_metadata = metadata_extractor.extract(
        source_url=page_url,
        title=title,
        headings=heading_texts,
        content=cleaned_content,
    )

    extraction_metadata: dict[str, Any] = {
        "source_url": page_url,
        "document_type": "html",
        "title": title,
        "heading_count": len(headings),
        "block_count": len(normalized_blocks),
        "table_count": len(tables),
        "link_count": len(links),
        "content_hash_algorithm": "sha256",

        # Structured business metadata.
        "business_metadata": (
            page_metadata.business_metadata.model_dump()
        ),

        # Classifier provenance.
        "metadata_provenance": (
            page_metadata.provenance.model_dump()
        ),
    }

    # --------------------------------------------------
    # 8. Save document version
    # --------------------------------------------------

    versioning_result = await save_document_version(
        session,
        page_id=page_id,
        document_type="html",
        title=title or None,
        content_hash=content_hash,
        cleaned_content=cleaned_content,
        raw_content=html,
        extraction_metadata=extraction_metadata,
        http_status=http_status,
    )

    # --------------------------------------------------
    # 9. Return result
    # --------------------------------------------------

    return IngestionResult(
        page_id=page_id,
        title=title,
        versioning=versioning_result,
        block_count=len(normalized_blocks),
        heading_count=len(headings),
        table_count=len(tables),
        link_count=len(links),
    )
