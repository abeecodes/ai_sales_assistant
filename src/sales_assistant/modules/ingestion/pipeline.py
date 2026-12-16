
from __future__ import annotations

from typing import Any
from uuid import UUID
from urllib.parse import urlsplit

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from sales_assistant.core.config import settings
from sales_assistant.infrastructure.database.models.source import (
    WebsitePage,
    WebsiteSource,
)
from sales_assistant.infrastructure.scraping.crawler import (
    WebsiteCrawler,
)
from sales_assistant.infrastructure.scraping.url_normalizer import (
    normalize_url,
)
from sales_assistant.modules.ingestion.service import (
    ingest_html_page,
)


SessionFactory = async_sessionmaker[AsyncSession]


class IngestionPipeline:

    def __init__(
        self,
        session_factory: SessionFactory,
        crawler: WebsiteCrawler | None = None,
    ):
        self.session_factory = session_factory
        self.crawler = crawler or WebsiteCrawler()

    
    async def get_or_create_source(self) -> UUID:
        """Retrieve or create the primary website source."""

        parsed_url = urlsplit(settings.source_website_url)

        if not parsed_url.scheme or not parsed_url.netloc:
            raise ValueError(
                "SOURCE_WEBSITE_URL must be an absolute URL."
            )

        base_url = f"{parsed_url.scheme}://{parsed_url.netloc}/"

        crawl_config = {
            "max_pages": settings.scraper_max_pages,
            "delay_seconds": settings.scraper_delay_seconds,
            "user_agent": settings.scraper_user_agent,
        }

        async with self.session_factory() as session:
            async with session.begin():

                result = await session.execute(
                    select(WebsiteSource).where(
                        WebsiteSource.source_slot == "primary"
                    )
                )

                source = result.scalar_one_or_none()

                if source is None:
                    source = WebsiteSource(
                        source_slot="primary",
                        name="InZone",
                        base_url=base_url,
                        is_active=True,
                        crawl_config=crawl_config,
                    )

                    session.add(source)
                    await session.flush()

                else:
                    # Keep source metadata synchronized with configuration.
                    source.base_url = base_url
                    source.crawl_config = crawl_config

                source_id = source.id

            return source_id

    async def get_or_create_page(
        self,
        source_id: UUID,
        url: str,
        http_status: int,
    ) -> UUID:
        """Register a discovered page or retrieve its existing record."""

        normalized_url = normalize_url(url)

        async with self.session_factory() as session:
            async with session.begin():

                result = await session.execute(
                    select(WebsitePage).where(
                        WebsitePage.source_id == source_id,
                        WebsitePage.normalized_url == normalized_url,
                    )
                )

                page = result.scalar_one_or_none()

                if page is None:
                    page = WebsitePage(
                        source_id=source_id,
                        url=url,
                        normalized_url=normalized_url,
                        page_type="html",
                        crawl_status="pending",
                        http_status=http_status,
                    )

                    session.add(page)
                    await session.flush()

                else:
                    page.url = url
                    page.http_status = http_status
                    page.crawl_status = "pending"
                    page.error_message = None

                page_id = page.id

            return page_id

    async def mark_page_failed(
        self,
        page_id: UUID,
        error: str,
        http_status: int | None = None,
    ) -> None:
        """Record a failure without modifying existing document versions."""

        async with self.session_factory() as session:
            async with session.begin():

                page = await session.get(WebsitePage, page_id)

                if page is None:
                    return

                page.crawl_status = "failed"
                page.error_message = error

                if http_status is not None:
                    page.http_status = http_status

    async def run(self) -> dict[str, Any]:
        """Execute the complete crawl-to-database workflow."""

        result: dict[str, Any] = {
            "initial_url": settings.source_website_url,
            "pages_discovered": 0,
            "pages_ingested": 0,
            "versions_created": 0,
            "unchanged_pages": 0,
            "failed_pages": 0,
            "pdfs_discovered": 0,
            "errors": [],
            "page_results": [],
        }

        # 1. Crawl the website.
        crawl_result = await self.crawler.crawl()

        result["initial_url"] = crawl_result["initial_url"]
        result["pages_discovered"] = crawl_result["pages_crawled"]
        result["pdfs_discovered"] = crawl_result["pdfs_discovered"]
        result["errors"].extend(crawl_result["errors"])

        # 2. Register the website source.
        source_id = await self.get_or_create_source()

        # 3. Ingest each HTML page independently.
        for crawled_page in crawl_result["pages"]:

            page_url = crawled_page["url"]
            html = crawled_page["html"]
            http_status = crawled_page["status_code"]

            page_id = None

            try:
                page_id = await self.get_or_create_page(
                    source_id=source_id,
                    url=page_url,
                    http_status=http_status,
                )

                async with self.session_factory() as session:
                    ingestion_result = await ingest_html_page(
                        session,
                        page_id=page_id,
                        page_url=page_url,
                        html=html,
                        http_status=http_status,
                    )

                versioning = ingestion_result.versioning

                result["pages_ingested"] += 1

                if versioning.content_changed:
                    result["versions_created"] += 1
                else:
                    result["unchanged_pages"] += 1

                result["page_results"].append({
                    "url": page_url,
                    "status": "completed",
                    "title": ingestion_result.title,
                    "document_id": str(versioning.document_id),
                    "version_id": str(versioning.version_id),
                    "version_number": versioning.version_number,
                    "content_changed": versioning.content_changed,
                })

            except Exception as exc:
                result["failed_pages"] += 1

                result["errors"].append({
                    "url": page_url,
                    "error": str(exc),
                })

                if page_id is not None:
                    try:
                        await self.mark_page_failed(
                            page_id=page_id,
                            error=str(exc),
                            http_status=http_status,
                        )
                    except Exception as status_exc:
                        result["errors"].append({
                            "url": page_url,
                            "error": (
                                "Could not record failure status: "
                                f"{status_exc}"
                            ),
                        })

                result["page_results"].append({
                    "url": page_url,
                    "status": "failed",
                    "error": str(exc),
                })

        return result
