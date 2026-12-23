
import asyncio
import json

from sales_assistant.infrastructure.scraping.crawler import WebsiteCrawler


async def main():
    crawler = WebsiteCrawler()
    result = await crawler.crawl()

    print("\n========== CRAWL SUMMARY ==========")
    print("Initial URL:", result["initial_url"])
    print("Allowed hostname:", result["allowed_hostname"])
    print("Pages crawled:", result["pages_crawled"])
    print("PDFs discovered:", result["pdfs_discovered"])
    print("Rejected pages:", len(result["rejected_pages"]))
    print("Errors:", len(result["errors"]))

    print("\n========== REJECTED PAGES ==========")

    for page in result["rejected_pages"]:
        print("URL:", page["url"])
        print("Status:", page.get("status_code"))
        print("Reason:", page["reason"])
        print("Archive URL:", page.get("is_archive_url"))
        print("-" * 60)

    print("\n========== DISCOVERED PAGES ==========")

    for page in result["pages"]:
        print(
            page["status_code"],
            page["title"],
            page["url"],
        )

    print("\n========== DISCOVERED PDFS ==========")

    for pdf in result["pdf_urls"]:
        print(pdf)

    with open(
        "crawl_test_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nResults saved to crawl_test_results.json")


if __name__ == "__main__":
    asyncio.run(main())
