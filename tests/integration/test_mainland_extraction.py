
import asyncio

import pytest

from sales_assistant.infrastructure.scraping.client import WebsiteClient
from sales_assistant.infrastructure.scraping.html_parser import parse_html
from sales_assistant.core.config import settings


@pytest.mark.asyncio
async def test_inzone_mainland_extraction():

    url = settings.source_website_url

    async with WebsiteClient() as client:
        response = await client.fetch(url)

    response.raise_for_status()

    result = parse_html(
        response.text,
        page_url=str(response.url),
    )

    assert result["title"]
    assert result["headings"]
    assert result["text"]

    print("\nTITLE:", result["title"])
    print("\nHEADING COUNT:", len(result["headings"]))
    print("\nBLOCK COUNT:", len(result["blocks"]))
    print("\nTABLE COUNT:", len(result["tables"]))
    print("\nLINK COUNT:", len(result["links"]))

    print("\nEXTRACTED TEXT PREVIEW:")
    print(result["text"][:3000])
