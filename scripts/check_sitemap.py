
import asyncio
import httpx

DOMAINS = [
    "https://www.inzone.ae",
    "https://inzone.ae",
]

PATHS = [
    "/robots.txt",
    "/sitemap.xml",
    "/sitemap_index.xml",
    "/sitemap-index.xml",
    "/wp-sitemap.xml",
    "/sitemap.xml.gz",
    "/sitemaps.xml",
]

async def main():
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    ) as client:

        for domain in DOMAINS:
            print(f"\n{'=' * 70}")
            print(f"DOMAIN: {domain}")
            print("=" * 70)

            for path in PATHS:
                url = domain + path

                try:
                    response = await client.get(url)

                    content_type = response.headers.get(
                        "content-type", "unknown"
                    )

                    print(f"\nURL: {url}")
                    print(f"Status: {response.status_code}")
                    print(f"Final URL: {response.url}")
                    print(f"Content-Type: {content_type}")

                    if path == "/robots.txt":
                        print("CONTENT:")
                        print(response.text[:5000])

                    else:
                        print("BODY PREVIEW:")
                        print(response.text[:500])

                except Exception as exc:
                    print(f"\nURL: {url}")
                    print(f"ERROR: {type(exc).__name__}: {exc}")

if __name__ == "__main__":
    asyncio.run(main())
