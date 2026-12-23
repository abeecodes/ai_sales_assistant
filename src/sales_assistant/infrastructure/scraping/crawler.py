
import asyncio
from collections import deque
from urllib.parse import urlsplit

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

        # URLs that have already been requested.
        visited = set()

        # Final canonical URLs already processed.
        processed_urls = set()

        pages = []
        pdf_urls = set()
        errors = []

        async with WebsiteClient() as client:

            while queue and len(visited) < self.max_pages:

                current_url = queue.popleft()

                if current_url in visited:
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

                    # Reject redirects outside the approved hostname.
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

                    # Avoid processing the same final URL twice.
                    if final_url in processed_urls:
                        print(
                            f"  DUPLICATE: Already processed {final_url}",
                            flush=True,
                        )
                        continue

                    content_type = response.headers.get(
                        "content-type", ""
                    ).lower()

                    # Detect PDFs using the URL or response headers.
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

                    if not any(
                        content_type.startswith(allowed)
                        for allowed in (
                            "text/html",
                            "application/xhtml+xml",
                        )
                    ):
                        continue

                    processed_urls.add(final_url)

                    html = response.text
                    parsed = parse_html(
                        html,
                        page_url=final_url,
                    )

                    pages.append({
                        "url": final_url,
                        "status_code": response.status_code,
                        "html":html,
                        "title": parsed["title"],
                        "headings": parsed["headings"],
                        "text": parsed["text"],
                        "blocks": parsed["blocks"],
                        "tables": parsed["tables"],
                        "links": parsed["links"],
                    })

                    print(
                        f"  SUCCESS: {parsed['title']}",
                        flush=True,
                    )

                    links = discover_internal_links(
                        html=html,
                        page_url=final_url,
                        validator=self.validator,
                    )

                    for link in links:

                        if link in visited or link in processed_urls:
                            continue

                        if link not in queue:
                            queue.append(link)

                except Exception as exc:
                    errors.append({
                        "url": current_url,
                        "error": str(exc),
                    })

                    print(
                        f"  ERROR: {exc}",
                        flush=True,
                    )

                if queue:
                    await asyncio.sleep(self.delay)

        return {
            "initial_url": self.initial_url,
            "allowed_hostname": self.validator.allowed_hostname,
            "pages_crawled": len(pages),
            "pdfs_discovered": len(pdf_urls),
            "pages": pages,
            "pdf_urls": sorted(pdf_urls),
            "errors": errors,
        }
