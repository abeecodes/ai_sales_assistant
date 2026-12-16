
from urllib.parse import parse_qsl, urlsplit

from bs4 import BeautifulSoup

from .url_normalizer import normalize_url
from .domain_validator import DomainValidator


EXCLUDED_PATH_PARTS = {
    "/cart/",
    "/checkout/",
    "/my-account/",
    "/wp-admin/",
    "/wp-login.php",
}

EXCLUDED_QUERY_KEYS = {
    "add-to-cart",
}


def discover_internal_links(
    html: str,
    page_url: str,
    validator: DomainValidator,
) -> list[str]:

    soup = BeautifulSoup(html, "lxml")
    discovered = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()

        if not href:
            continue

        try:
            normalized = normalize_url(
                href,
                base_url=page_url,
            )
        except (ValueError, TypeError):
            continue

        if not validator.is_allowed(normalized):
            continue

        parsed = urlsplit(normalized)
        path = parsed.path.lower()

        if any(part in path for part in EXCLUDED_PATH_PARTS):
            continue

        query_keys = {
            key.lower()
            for key, _ in parse_qsl(parsed.query)
        }

        if query_keys.intersection(EXCLUDED_QUERY_KEYS):
            continue

        discovered.add(normalized)

    return sorted(discovered)
