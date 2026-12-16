
import httpx

from sales_assistant.core.config import settings


class WebsiteClient:
    def __init__(self):
        self.client = httpx.AsyncClient(
            headers={
                "User-Agent": settings.scraper_user_agent,
                "Accept": (
                    "text/html,application/pdf,"
                    "application/xhtml+xml,*/*"
                ),
            },
            timeout=settings.scraper_request_timeout_seconds,
            follow_redirects=True,
            max_redirects=5,
        )

    async def fetch(self, url: str) -> httpx.Response:
        response = await self.client.get(url)
        response.raise_for_status()
        return response

    async def close(self):
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()
