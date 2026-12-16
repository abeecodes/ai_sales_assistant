
import pytest

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)

from sales_assistant.modules.ingestion.service import (
    ingest_html_page,
)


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


SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Dubai Mainland Business Setup</title>
</head>
<body>
    <nav>Navigation content</nav>
    <main>
        <h1>Dubai Mainland Company Formation</h1>
        <p>
            Establishing a mainland company in Dubai
            allows businesses to operate in the UAE market.
        </p>
        <h2>Requirements</h2>
        <ul>
            <li>Passport copy</li>
            <li>Business activity selection</li>
        </ul>
    </main>
    <footer>Footer content</footer>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_successful_html_ingestion(db_session: AsyncSession):
    page = await create_test_page(db_session)

    result = await ingest_html_page(
        db_session,
        page_id=page.id,
        page_url=page.url,
        html=SAMPLE_HTML,
        http_status=200,
    )

    assert result.title == "Dubai Mainland Business Setup"
    assert result.block_count > 0
    assert result.heading_count == 2
    assert result.versioning.version_number == 1
    assert result.versioning.content_changed is True

    document = await db_session.get(
        Document,
        result.versioning.document_id,
    )

    assert document is not None
    assert document.current_version_id == result.versioning.version_id

    version = await db_session.get(
        DocumentVersion,
        result.versioning.version_id,
    )

    assert version is not None
    assert "Dubai Mainland Company Formation" in version.cleaned_content
    assert "Navigation content" not in version.cleaned_content
    assert "Footer content" not in version.cleaned_content


@pytest.mark.asyncio
async def test_unchanged_html_does_not_create_new_version(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    first = await ingest_html_page(
        db_session,
        page_id=page.id,
        page_url=page.url,
        html=SAMPLE_HTML,
        http_status=200,
    )

    second = await ingest_html_page(
        db_session,
        page_id=page.id,
        page_url=page.url,
        html=SAMPLE_HTML,
        http_status=200,
    )

    assert first.versioning.version_id == second.versioning.version_id
    assert second.versioning.version_number == 1
    assert second.versioning.content_changed is False


@pytest.mark.asyncio
async def test_changed_html_creates_new_version(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    first = await ingest_html_page(
        db_session,
        page_id=page.id,
        page_url=page.url,
        html=SAMPLE_HTML,
        http_status=200,
    )

    updated_html = SAMPLE_HTML.replace(
        "Passport copy",
        "Passport copy and Emirates ID",
    )

    second = await ingest_html_page(
        db_session,
        page_id=page.id,
        page_url=page.url,
        html=updated_html,
        http_status=200,
    )

    assert second.versioning.version_number == 2
    assert second.versioning.content_changed is True
    assert first.versioning.version_id != second.versioning.version_id

    version_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentVersion)
        .where(
            DocumentVersion.document_id
            == first.versioning.document_id
        )
    )

    assert version_count == 2


@pytest.mark.asyncio
async def test_empty_html_is_rejected(db_session: AsyncSession):
    page = await create_test_page(db_session)

    with pytest.raises(ValueError, match="HTML response is empty"):
        await ingest_html_page(
            db_session,
            page_id=page.id,
            page_url=page.url,
            html="",
            http_status=200,
        )


@pytest.mark.asyncio
async def test_failed_http_response_is_rejected(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    with pytest.raises(
        ValueError,
        match="unsuccessful HTTP response",
    ):
        await ingest_html_page(
            db_session,
            page_id=page.id,
            page_url=page.url,
            html=SAMPLE_HTML,
            http_status=500,
        )


@pytest.mark.asyncio
async def test_empty_extraction_is_rejected(
    db_session: AsyncSession,
):
    page = await create_test_page(db_session)

    empty_html = """
    <html>
        <head><title>Empty Page</title></head>
        <body>
            <nav>Navigation</nav>
            <footer>Footer</footer>
        </body>
    </html>
    """

    with pytest.raises(
        ValueError,
        match="No meaningful content extracted",
    ):
        await ingest_html_page(
            db_session,
            page_id=page.id,
            page_url=page.url,
            html=empty_html,
            http_status=200,
        )
