
from urllib.parse import (
    urljoin,
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode,
)


TRACKING_PARAMETERS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
}

TRACKING_PREFIXES = ("utm_",)


def normalize_url(url: str, base_url: str | None = None) -> str:
    """Normalize a URL for consistent crawling and deduplication."""

    if base_url:
        url = urljoin(base_url, url)

    parsed = urlsplit(url.strip())

    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()

    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {scheme}")

    if not hostname:
        raise ValueError("URL has no hostname")

    # Remove default ports.
    port = parsed.port
    if port and not (
        (scheme == "http" and port == 80)
        or (scheme == "https" and port == 443)
    ):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    # Remove tracking parameters, but preserve meaningful query parameters.
    query_items = [
        (key, value)
        for key, value in parse_qsl(
            parsed.query,
            keep_blank_values=True,
        )
        if key.lower() not in TRACKING_PARAMETERS
        and not key.lower().startswith(TRACKING_PREFIXES)
    ]

    query = urlencode(query_items, doseq=True)

    path = parsed.path or "/"

    # Remove duplicate slashes in the path.
    while "//" in path:
        path = path.replace("//", "/")

    # Normalize trailing slash.
    if path != "/":
        path = path.rstrip("/") + "/"

    return urlunsplit(
        (
            scheme,
            netloc,
            path,
            query,
            "",  # Remove fragment.
        )
    )
