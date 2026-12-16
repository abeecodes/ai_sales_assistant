
from urllib.parse import urlsplit

from .domain_validator import DomainValidator
from .url_normalizer import normalize_url


def is_pdf_url(url: str) -> bool:
    path = urlsplit(url).path.lower()
    return path.endswith(".pdf")


def discover_pdf_links(
    links: list[str],
    validator: DomainValidator,
) -> list[str]:

    pdf_urls = set()

    for link in links:
        try:
            normalized = normalize_url(link)
        except ValueError:
            continue

        if (
            validator.is_allowed(normalized)
            and is_pdf_url(normalized)
        ):
            pdf_urls.add(normalized)

    return sorted(pdf_urls)
