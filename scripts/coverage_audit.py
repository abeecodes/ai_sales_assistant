
from __future__ import annotations

import asyncio
import csv
import json
import logging
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from sales_assistant.core.config import settings
from sales_assistant.infrastructure.scraping.url_normalizer import (
    normalize_url,
)
from sales_assistant.infrastructure.scraping.url_scope import (
    is_excluded_url,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent

CRAWL_RESULTS_FILE = PROJECT_ROOT / "crawl_test_results.json"
JSON_REPORT_FILE = PROJECT_ROOT / "coverage_audit.json"
CSV_REPORT_FILE = PROJECT_ROOT / "coverage_audit.csv"


def get_sitemap_url() -> str:
    """
    Build the standard sitemap URL from SOURCE_WEBSITE_URL.
    """
    parsed = urlsplit(settings.source_website_url)

    return f"{parsed.scheme}://{parsed.netloc}/sitemap_index.xml"


def extract_sitemap_locations(xml_content: bytes) -> tuple[list[str], list[str]]:
    """
    Return:
      - URLs from a urlset
      - nested sitemap URLs from a sitemapindex
    """
    root = ElementTree.fromstring(xml_content)

    urls = []
    nested_sitemaps = []

    for element in root.iter():
        tag = element.tag.split("}")[-1]

        if tag == "loc" and element.text:
            value = element.text.strip()

            parent_tag = ""

            # Find whether the loc belongs to a sitemap or URL entry.
            for parent in root.iter():
                if element in list(parent):
                    parent_tag = parent.tag.split("}")[-1]
                    break

            if parent_tag == "sitemap":
                nested_sitemaps.append(value)

            elif parent_tag == "url":
                urls.append(value)

    return urls, nested_sitemaps


async def fetch_sitemap_urls(
    sitemap_url: str,
    client: httpx.AsyncClient,
    visited_sitemaps: set[str] | None = None,
) -> set[str]:
    """
    Recursively read sitemap indexes and their child sitemaps.
    """
    if visited_sitemaps is None:
        visited_sitemaps = set()

    sitemap_url = normalize_url(sitemap_url)

    if sitemap_url in visited_sitemaps:
        return set()

    visited_sitemaps.add(sitemap_url)

    response = await client.get(sitemap_url)
    response.raise_for_status()

    urls, nested_sitemaps = extract_sitemap_locations(
        response.content
    )

    collected = {
        normalize_url(url)
        for url in urls
    }

    for nested_url in nested_sitemaps:
        nested_urls = await fetch_sitemap_urls(
            nested_url,
            client,
            visited_sitemaps,
        )

        collected.update(nested_urls)

    return collected


def load_crawl_results(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Crawl results file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_coverage_audit(
    sitemap_urls: set[str],
    crawl_result: dict,
) -> dict:

    # Technical URLs are excluded from the coverage denominator.
    excluded_sitemap_urls = {
        url
        for url in sitemap_urls
        if is_excluded_url(url)
    }

    in_scope_sitemap_urls = (
        sitemap_urls - excluded_sitemap_urls
    )

    all_accepted_urls = {
        normalize_url(page["url"])
        for page in crawl_result.get("pages", [])
        if page.get("url")
    }

    accepted_urls = (
        all_accepted_urls & in_scope_sitemap_urls
    )

    crawled_not_in_sitemap = (
        all_accepted_urls - in_scope_sitemap_urls
    )

    rejected_records = crawl_result.get(
        "rejected_pages",
        [],
    )

    rejected_by_url = {}

    for item in rejected_records:
        url = item.get("url")

        if not url:
            continue

        rejected_by_url[normalize_url(url)] = item

    rejected_urls = set(rejected_by_url)

    # URLs may be in both sets due to redirects or repeated results.
    accepted_urls.intersection_update(in_scope_sitemap_urls)
    rejected_urls.intersection_update(in_scope_sitemap_urls)

    processed_urls = accepted_urls | rejected_urls

    not_discovered_urls = (
        in_scope_sitemap_urls - processed_urls
    )


    denominator = len(in_scope_sitemap_urls)

    accepted_coverage = (
        len(accepted_urls) / denominator * 100
        if denominator
        else 0
    )

    processed_coverage = (
        len(processed_urls) / denominator * 100
        if denominator
        else 0
    )

    report = {
        "summary": {
            "sitemap_urls_total": len(sitemap_urls),
            "excluded_technical_sitemap_urls": len(
                excluded_sitemap_urls
            ),
            "in_scope_sitemap_urls": denominator,
            "accepted_urls_from_sitemap": len(accepted_urls),
            "rejected_urls_from_sitemap": len(rejected_urls),
            "processed_urls_from_sitemap": len(processed_urls),
            "not_discovered_urls": len(not_discovered_urls),
            "crawled_not_in_sitemap": len(crawled_not_in_sitemap),
            "accepted_coverage_percentage": round(
                accepted_coverage,
                2,
            ),
            "processed_coverage_percentage": round(
                processed_coverage,
                2,
            ),
        },
        "excluded_technical_urls": sorted(
            excluded_sitemap_urls
        ),
        "accepted_urls": sorted(accepted_urls),
        "rejected_urls": [
            {
                "url": url,
                "status": "rejected",
                "reason": rejected_by_url[url].get(
                    "reason",
                    "unknown",
                ),
                "status_code": rejected_by_url[url].get(
                    "status_code"
                ),
                "meaningful_character_count": (
                    rejected_by_url[url].get(
                        "meaningful_character_count"
                    )
                ),
            }
            for url in sorted(rejected_urls)
        ],
        "not_discovered_urls": [
            {
                "url": url,
                "status": "not_discovered",
                "reason": "not_found_in_crawl_results",
            }
            for url in sorted(not_discovered_urls)
        ],
        "crawled_not_in_sitemap": sorted(
            crawled_not_in_sitemap
        ),
    }

    return report


def save_json_report(report: dict) -> None:
    with JSON_REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )


def save_csv_report(report: dict) -> None:
    rows = []

    for url in report["accepted_urls"]:
        rows.append({
            "url": url,
            "status": "accepted",
            "reason": "",
        })

    for item in report["rejected_urls"]:
        rows.append({
            "url": item["url"],
            "status": "rejected",
            "reason": item["reason"],
        })

    for item in report["not_discovered_urls"]:
        rows.append({
            "url": item["url"],
            "status": "not_discovered",
            "reason": item["reason"],
        })

    for url in report["excluded_technical_urls"]:
        rows.append({
            "url": url,
            "status": "excluded_technical",
            "reason": "technical_endpoint_or_asset",
        })

    for url in report["crawled_not_in_sitemap"]:
        rows.append({
            "url": url,
            "status": "crawled_not_in_sitemap",
            "reason": "",
        })

    with CSV_REPORT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "url",
                "status",
                "reason",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


async def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    crawl_result = load_crawl_results(
        CRAWL_RESULTS_FILE
    )

    sitemap_url = get_sitemap_url()

    async with httpx.AsyncClient(
        timeout=30,
        follow_redirects=True,
    ) as client:

        sitemap_urls = await fetch_sitemap_urls(
            sitemap_url,
            client,
        )

    report = build_coverage_audit(
        sitemap_urls=sitemap_urls,
        crawl_result=crawl_result,
    )

    save_json_report(report)
    save_csv_report(report)

    print("\n========== COVERAGE AUDIT ==========")

    print(
        json.dumps(
            report["summary"],
            indent=4,
        )
    )

    print("\nJSON report:", JSON_REPORT_FILE)
    print("CSV report:", CSV_REPORT_FILE)

    print("====================================")


if __name__ == "__main__":
    asyncio.run(main())
