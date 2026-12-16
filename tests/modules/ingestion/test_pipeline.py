
import pytest

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)
from sales_assistant.modules.ingestion.pipeline import (
    IngestionPipeline,
)


SAMPLE_HTML = """
<html>
<head>
    <title>Dubai Mainland Formation</title>
</head>
<body>
    <main>
        <h1>Dubai Mainland Company Formation</h1>
        <p>Information about setting up a mainland company.</p>
        <h2>Requirements</h2>
        <ul>
            <li>Passport copy</li>
            <li>Business activity selection</li>
        </ul>
    </main>
</body>
</html>
"""


class MockCrawler:

    def __init__(self, pages=None):
        self.pages = pages or []

    async def crawl(self):
        return {
            "initial_url": "https://www.inzone.ae/product/dubai-mainland-company-formation/",
            "allowed_hostname": "www.inzone.ae",
            "pages_crawled": len(self.pages),
            "pdfs_discovered": 0,
            "pages": self.pages,
            "pdf_urls": [],
            "errors": [],
        }


def make_page(url, html=SAMPLE_HTML):
    return {
        "url": url,
        "status_code": 200,
        "html": html,
        "title": "Dubai Mainland Formation",
        "headings": [],
        "text": "",
        "blocks": [],
        "tables": [],
        "links": [],
    }


@pytest.mark.asyncio
async def test_pipeline_ingests_pages(db_session_factory):

    url = "https://www.inzone.ae/test-page"

    crawler = MockCrawler([
        make_page(url),
    ])

    pipeline = IngestionPipeline(
        session_factory=db_session_factory,
        crawler=crawler,
    )

    result = await pipeline.run()

    assert result["pages_discovered"] == 1
    assert result["pages_ingested"] == 1
    assert result["versions_created"] == 1
    assert result["failed_pages"] == 0

    async with db_session_factory() as session:

        source_count = await session.scalar(
            select(func.count()).select_from(WebsiteSource)
        )

        page_count = await session.scalar(
            select(func.count()).select_from(WebsitePage)
        )

        document_count = await session.scalar(
            select(func.count()).select_from(Document)
        )

        version_count = await session.scalar(
            select(func.count()).select_from(DocumentVersion)
        )

    assert source_count == 1
    assert page_count == 1
    assert document_count == 1
    assert version_count == 1


@pytest.mark.asyncio
async def test_pipeline_rerun_does_not_duplicate_versions(
    db_session_factory,
):

    url = "https://www.inzone.ae/test-page"

    crawler = MockCrawler([
        make_page(url),
    ])

    pipeline = IngestionPipeline(
        session_factory=db_session_factory,
        crawler=crawler,
    )

    first_result = await pipeline.run()
    second_result = await pipeline.run()

    assert first_result["versions_created"] == 1
    assert second_result["versions_created"] == 0
    assert second_result["unchanged_pages"] == 1

    async with db_session_factory() as session:

        version_count = await session.scalar(
            select(func.count()).select_from(DocumentVersion)
        )

    assert version_count == 1


@pytest.mark.asyncio
async def test_pipeline_continues_after_page_failure(
    db_session_factory,
):

    valid_url = "https://www.inzone.ae/valid-page"
    invalid_url = "https://www.inzone.ae/empty-page"

    crawler = MockCrawler([
        make_page(invalid_url, html=""),
        make_page(valid_url),
    ])

    pipeline = IngestionPipeline(
        session_factory=db_session_factory,
        crawler=crawler,
    )

    result = await pipeline.run()

    assert result["pages_ingested"] == 1
    assert result["failed_pages"] == 1
    assert result["versions_created"] == 1

    async with db_session_factory() as session:

        pages = (
            await session.execute(
                select(WebsitePage)
            )
        ).scalars().all()

    statuses = {
        page.url: page.crawl_status
        for page in pages
    }

    assert statuses[invalid_url] == "failed"
    assert statuses[valid_url] == "completed"
