
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import select

from sales_assistant.infrastructure.database.session import AsyncSessionLocal
from sales_assistant.infrastructure.database.models.source import (
    Document,
    WebsitePage,
    WebsiteSource,
)
from sales_assistant.infrastructure.scraping.url_normalizer import (
    normalize_url,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CRAWL_FILE = PROJECT_ROOT / "crawl_test_results.json"
REPORT_DIR = PROJECT_ROOT / "reports" / "reconciliation"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_crawl_snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Crawl file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data.get("pages"), list):
        raise ValueError("Crawl file does not contain a valid pages list.")

    if not data["pages"]:
        raise ValueError("Crawl snapshot is empty. Refusing reconciliation.")

    return data


def build_crawl_url_map(pages: list[dict]) -> dict[str, list[dict]]:
    url_map: dict[str, list[dict]] = defaultdict(list)

    for page in pages:
        url = page.get("url")
        status = page.get("status_code")
        html = page.get("html")

        if not url:
            continue

        normalized = normalize_url(url)

        url_map[normalized].append({
            "url": url,
            "status_code": status,
            "has_html": bool(html and html.strip()),
            "title": page.get("title", ""),
        })

    return dict(url_map)


async def fetch_database_snapshot() -> dict[str, Any]:
    async with AsyncSessionLocal() as session:
        source_result = await session.execute(
            select(WebsiteSource).where(
                WebsiteSource.source_slot == "primary"
            )
        )
        source = source_result.scalar_one_or_none()

        if source is None:
            raise RuntimeError("Primary website source was not found.")

        result = await session.execute(
            select(
                WebsitePage.id,
                WebsitePage.url,
                WebsitePage.normalized_url,
                WebsitePage.crawl_status,
                Document.id,
                Document.title,
                Document.is_active,
            )
            .join(
                Document,
                Document.page_id == WebsitePage.id,
                isouter=True,
            )
            .where(WebsitePage.source_id == source.id)
        )

        rows = result.all()

        return {
            "source_id": str(source.id),
            "source_name": source.name,
            "rows": rows,
        }


async def run_dry_run(crawl_file: Path) -> dict[str, Any]:
    logger.info("Loading crawl snapshot: %s", crawl_file)

    crawl_data = load_crawl_snapshot(crawl_file)
    crawl_pages = crawl_data["pages"]

    crawl_map = build_crawl_url_map(crawl_pages)
    crawl_urls = set(crawl_map)

    logger.info(
        "Crawl records: %s | Unique normalized URLs: %s",
        len(crawl_pages),
        len(crawl_urls),
    )

    database = await fetch_database_snapshot()
    rows = database["rows"]

    database_map: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        (
            page_id,
            page_url,
            normalized_url,
            crawl_status,
            document_id,
            title,
            is_active,
        ) = row

        database_map[normalized_url].append({
            "page_id": str(page_id),
            "page_url": page_url,
            "crawl_status": crawl_status,
            "document_id": str(document_id) if document_id else None,
            "title": title,
            "is_active": is_active,
        })

    database_urls = set(database_map)

    present_in_both = crawl_urls & database_urls
    missing_from_database = crawl_urls - database_urls
    absent_from_crawl = database_urls - crawl_urls

    proposed_deactivations = []

    for normalized_url in sorted(absent_from_crawl):
        for record in database_map[normalized_url]:
            if record["document_id"] and record["is_active"]:
                proposed_deactivations.append({
                    "normalized_url": normalized_url,
                    **record,
                    "action": "WOULD_DEACTIVATE",
                })

    crawl_duplicates = {
        url: records
        for url, records in crawl_map.items()
        if len(records) > 1
    }

    database_duplicates = {
        url: records
        for url, records in database_map.items()
        if len(records) > 1
    }

    report = {
        "mode": "DRY_RUN",
        "database_modified": False,
        "source_id": database["source_id"],
        "source_name": database["source_name"],
        "crawl_file": str(crawl_file),
        "crawl_records": len(crawl_pages),
        "unique_crawl_urls": len(crawl_urls),
        "database_rows": len(rows),
        "unique_database_urls": len(database_urls),
        "urls_present_in_both": len(present_in_both),
        "crawl_urls_missing_from_database": len(missing_from_database),
        "database_urls_absent_from_crawl": len(absent_from_crawl),
        "proposed_document_deactivations": len(proposed_deactivations),
        "crawl_duplicate_url_count": len(crawl_duplicates),
        "database_duplicate_url_count": len(database_duplicates),
        "missing_from_database": sorted(missing_from_database),
        "absent_from_crawl": sorted(absent_from_crawl),
        "proposed_deactivations": proposed_deactivations,
        "crawl_duplicates": crawl_duplicates,
        "database_duplicates": database_duplicates,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORT_DIR / "reconciliation_dry_run.json"
    csv_path = REPORT_DIR / "proposed_deactivations.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        fieldnames = [
            "normalized_url",
            "page_url",
            "page_id",
            "document_id",
            "title",
            "crawl_status",
            "is_active",
            "action",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(proposed_deactivations)

    print("\n========== RECONCILIATION DRY RUN ==========")
    print(f"Source:                         {database['source_name']}")
    print(f"Crawl records:                  {len(crawl_pages)}")
    print(f"Unique crawl URLs:              {len(crawl_urls)}")
    print(f"Database rows:                  {len(rows)}")
    print(f"Unique database URLs:           {len(database_urls)}")
    print(f"URLs present in both:           {len(present_in_both)}")
    print(f"Crawl URLs missing in DB:       {len(missing_from_database)}")
    print(f"DB URLs absent from crawl:      {len(absent_from_crawl)}")
    print(f"Documents proposed for deactivation: {len(proposed_deactivations)}")
    print(f"Crawl duplicate URL identities: {len(crawl_duplicates)}")
    print(f"Database duplicate URL identities: {len(database_duplicates)}")
    print("\nDatabase modified: NO")
    print(f"\nJSON report: {json_path}")
    print(f"CSV report:  {csv_path}")
    print("============================================\n")

    if absent_from_crawl:
        print("DATABASE URLS ABSENT FROM CRAWL:")
        for url in sorted(absent_from_crawl):
            print(f"  {url}")

    return report


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare saved crawl snapshot with the database."
    )
    parser.add_argument(
        "--crawl-file",
        type=Path,
        default=DEFAULT_CRAWL_FILE,
        help="Path to crawl_test_results.json",
    )
    args = parser.parse_args()

    await run_dry_run(args.crawl_file)


if __name__ == "__main__":
    asyncio.run(main())
