
from uuid import UUID

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)
from sales_assistant.modules.ingestion.hashing import generate_content_hash
from sales_assistant.modules.ingestion.versioning import save_document_version


async def create_test_page(session: AsyncSession) -> WebsitePage:
    source = WebsiteSource(
        name="Test Website",
        base_url="https://example.com",
        source_slot="primary",
        is_active=True,
        crawl_config={},
    )
    session.add(source)
    await session.flush()

    page = WebsitePage(
        source_id=source.id,
        url="https://example.com/test-page",
        normalized_url="https://example.com/test-page",
        page_type="html",
    )
    session.add(page)
    await session.commit()

    return page


@pytest.mark.asyncio
async def test_first_ingestion_creates_version_one(db_session: AsyncSession):
    page = await create_test_page(db_session)

    content = "Dubai Mainland Company Formation"
    content_hash = generate_content_hash(content)

    result = await save_document_version(
        db_session,
        page_id=page.id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=content_hash,
        cleaned_content=content,
    )

    assert result.version_number == 1
    assert result.content_changed is True

    document = await db_session.get(Document, result.document_id)

    assert document is not None
    assert document.current_version_id == result.version_id

    version = await db_session.get(DocumentVersion, result.version_id)

    assert version is not None
    assert version.cleaned_content == content


@pytest.mark.asyncio
async def test_unchanged_content_does_not_create_new_version(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    content = "Dubai Mainland Company Formation"
    content_hash = generate_content_hash(content)

    first_result = await save_document_version(
        db_session,
        page_id=page.id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=content_hash,
        cleaned_content=content,
    )

    second_result = await save_document_version(
        db_session,
        page_id=page.id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=content_hash,
        cleaned_content=content,
    )

    assert first_result.version_id == second_result.version_id
    assert second_result.version_number == 1
    assert second_result.content_changed is False

    version_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentVersion)
        .where(DocumentVersion.document_id == first_result.document_id)
    )

    assert version_count == 1



@pytest.mark.asyncio
async def test_changed_content_creates_new_version(db_session: AsyncSession):
    page = await create_test_page(db_session)
    page_id = page.id

    first_content = "Dubai Mainland Company Formation"
    second_content = "Updated Dubai Mainland Company Formation"

    first_result = await save_document_version(
        db_session,
        page_id=page_id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=generate_content_hash(first_content),
        cleaned_content=first_content,
    )

    second_result = await save_document_version(
        db_session,
        page_id=page_id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=generate_content_hash(second_content),
        cleaned_content=second_content,
    )

    assert second_result.version_number == 2
    assert second_result.content_changed is True
    assert first_result.version_id != second_result.version_id

    document = await db_session.get(Document, first_result.document_id)

    assert document is not None
    assert document.current_version_id == second_result.version_id

    first_version = await db_session.get(DocumentVersion, first_result.version_id)

    assert first_version is not None
    assert first_version.cleaned_content == first_content

    version_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentVersion)
        .where(DocumentVersion.document_id == first_result.document_id)
    )

    assert version_count == 2

@pytest.mark.asyncio
async def test_failed_http_response_preserves_existing_version(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    content = "Dubai Mainland Company Formation"

    first_result = await save_document_version(
        db_session,
        page_id=page.id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=generate_content_hash(content),
        cleaned_content=content,
    )

    with pytest.raises(ValueError, match="unsuccessful HTTP response"):
        await save_document_version(
            db_session,
            page_id=page.id,
            document_type="html",
            title="Dubai Mainland",
            content_hash=generate_content_hash("Failed updated content"),
            cleaned_content="Failed updated content",
            http_status=500,
        )

    document = await db_session.get(Document, first_result.document_id)

    assert document is not None
    assert document.current_version_id == first_result.version_id

    version_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentVersion)
        .where(DocumentVersion.document_id == first_result.document_id)
    )

    assert version_count == 1


@pytest.mark.asyncio
async def test_database_failure_rolls_back_new_version(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)
    page_id = page.id

    original_content = "Dubai Mainland Company Formation"

    first_result = await save_document_version(
        db_session,
        page_id=page.id,
        document_type="html",
        title="Dubai Mainland",
        content_hash=generate_content_hash(original_content),
        cleaned_content=original_content,
    )

    with pytest.raises(StatementError):
        await save_document_version(
            db_session,
            page_id=page.id,
            document_type="html",
            title="Dubai Mainland",
            content_hash=generate_content_hash("Changed content"),
            cleaned_content="Changed content",
            extraction_metadata={"invalid": object()},
        )

    document = await db_session.get(Document, first_result.document_id)

    assert document is not None
    assert document.current_version_id == first_result.version_id

    version_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentVersion)
        .where(DocumentVersion.document_id == first_result.document_id)
    )

    assert version_count == 1

    page = await db_session.get(WebsitePage, page_id)

    assert page is not None
    assert page.content_hash == generate_content_hash(original_content)
    assert page.crawl_status == "completed"
