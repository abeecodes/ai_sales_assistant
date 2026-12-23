
from __future__ import annotations

import asyncio
from collections import deque

import httpx

from sales_assistant.core.config import settings
from sales_assistant.infrastructure.scraping.client import WebsiteClient
from sales_assistant.infrastructure.scraping.url_normalizer import (
    normalize_url,
)
from sales_assistant.infrastructure.scraping.domain_validator import (
    DomainValidator,
)
from sales_assistant.infrastructure.scraping.html_parser import (
    parse_html,
)
from sales_assistant.infrastructure.scraping.link_discoverer import (
    discover_internal_links,
)
from sales_assistant.infrastructure.scraping.pdf_discoverer import (
    is_pdf_url,
)
from sales_assistant.infrastructure.scraping.page_validator import (
    validate_html_page,
    is_archive_url,
)
from sales_assistant.infrastructure.scraping.url_scope import (
    is_excluded_url,
)


class WebsiteCrawler:

    def __init__(self):
        self.initial_url = normalize_url(
            settings.source_website_url
        )

        self.validator = DomainValidator(
            self.initial_url
        )

        self.max_pages = settings.scraper_max_pages
        self.delay = settings.scraper_delay_seconds

    async def crawl(self) -> dict:

        queue = deque([self.initial_url])

        visited = set()
        processed_urls = set()

        pages = []
        pdf_urls = set()
        errors = []
        rejected_pages = []

        async with WebsiteClient() as client:

            while queue and len(visited) < self.max_pages:

                current_url = queue.popleft()

                if current_url in visited:
                    continue

                if is_excluded_url(current_url):
                    print(
                        f"  OUT OF SCOPE: {current_url}",
                        flush=True,
                    )
                    continue

                if not self.validator.is_allowed(current_url):
                    continue

                visited.add(current_url)

                print(
                    f"[{len(visited)}/{self.max_pages}] "
                    f"Fetching: {current_url}",
                    flush=True,
                )

                try:
                    response = await client.fetch(current_url)

                    final_url = normalize_url(
                        str(response.url)
                    )

                    if not self.validator.is_allowed(final_url):
                        errors.append({
                            "url": current_url,
                            "redirected_to": final_url,
                            "error": "Redirect outside allowed domain",
                        })

                        print(
                            f"  BLOCKED REDIRECT: {final_url}",
                            flush=True,
                        )
                        continue

                    if is_excluded_url(final_url):
                        print(
                            f"  REDIRECTED TO EXCLUDED URL: {final_url}",
                            flush=True,
                        )
                        continue

                    if final_url in processed_urls:
                        print(
                            f"  DUPLICATE: Already processed {final_url}",
                            flush=True,
                        )
                        continue

                    content_type = response.headers.get(
                        "content-type",
                        "",
                    ).lower()

                    # PDF discovery
                    if (
                        "application/pdf" in content_type
                        or is_pdf_url(final_url)
                    ):
                        pdf_urls.add(final_url)
                        processed_urls.add(final_url)

                        print(
                            f"  PDF DISCOVERED: {final_url}",
                            flush=True,
                        )
                        continue

                    # Ignore unsupported content types.
                    if not any(
                        content_type.startswith(allowed)
                        for allowed in (
                            "text/html",
                            "application/xhtml+xml",
                        )
                    ):
                        continue

                    html = response.text

                    parsed = parse_html(
                        html,
                        page_url=final_url,
                    )

                    # Discover links BEFORE validating the page.
                    # Rejected archive pages can still expose
                    # useful article and service URLs.
                    links = parsed.get("links", [])

                    for link in links:
                        normalized_link = normalize_url(link)

                        if is_excluded_url(normalized_link):
                            continue

                        if not self.validator.is_allowed(
                            normalized_link
                        ):
                            continue

                        if normalized_link in visited:
                            continue

                        if normalized_link in processed_urls:
                            continue

                        if normalized_link not in queue:
                            queue.append(normalized_link)

                    # Validate the page before ingestion.
                    validation = validate_html_page(
                        url=final_url,
                        status_code=response.status_code,
                        html=html,
                        title=parsed.get("title", ""),
                        extracted_text=parsed.get("text", ""),
                    )

                    processed_urls.add(final_url)

                    if not validation.is_valid:

                        rejection = {
                            "url": final_url,
                            "status_code": response.status_code,
                            "reason": validation.reason,
                            "is_archive": validation.is_archive,
                            "meaningful_character_count": (
                                validation.meaningful_character_count
                            ),
                        }

                        rejected_pages.append(rejection)

                        print(
                            f"  REJECTED: {validation.reason} "
                            f"({validation.meaningful_character_count} chars) "
                            f"{final_url}",
                            flush=True,
                        )

                        continue

                    # Only validated pages enter the accepted list.
                    pages.append({
                        "url": final_url,
                        "status_code": response.status_code,
                        "html": html,
                        "title": parsed.get("title", ""),
                        "headings": parsed.get("headings", []),
                        "text": parsed.get("text", ""),
                        "blocks": parsed.get("blocks", []),
                        "tables": parsed.get("tables", []),
                        "links": links,
                    })

                    print(
                        f"  SUCCESS: {parsed.get('title', '')}",
                        flush=True,
                    )

                except httpx.HTTPStatusError as exc:

                    status_code = exc.response.status_code

                    failed_url = normalize_url(
                        str(exc.response.url)
                    )

                    archive = is_archive_url(failed_url)

                    reason = (
                        "broken_archive_page"
                        if archive and status_code == 404
                        else "http_status_error"
                    )

                    processed_urls.add(failed_url)

                    rejected_pages.append({
                        "url": failed_url,
                        "status_code": status_code,
                        "reason": reason,
                        "is_archive": archive,
                        "meaningful_character_count": 0,
                    })

                    print(
                        f"  HTTP REJECTED: {status_code} "
                        f"{reason} {failed_url}",
                        flush=True,
                    )

                except httpx.RequestError as exc:

                    errors.append({
                        "url": current_url,
                        "error": str(exc),
                    })

                    print(
                        f"  REQUEST ERROR: {current_url} | {exc}",
                        flush=True,
                    )

                except Exception as exc:

                    errors.append({
                        "url": current_url,
                        "error": str(exc),
                    })

                    print(
                        f"  PROCESSING ERROR: {current_url} | {exc}",
                        flush=True,
                    )

                if self.delay > 0:
                    await asyncio.sleep(self.delay)

        result = {
            "initial_url": self.initial_url,
            "allowed_hostname": self.validator.hostname,
            "pages_crawled": len(pages),
            "pages_visited": len(visited),
            "pdfs_discovered": len(pdf_urls),
            "rejected_pages_count": len(rejected_pages),
            "errors": errors,
            "pages": pages,
            "pdf_urls": sorted(pdf_urls),
            "rejected_pages": rejected_pages,
            "queue_remaining": len(queue),
            "max_pages": self.max_pages,
        }

        return result
