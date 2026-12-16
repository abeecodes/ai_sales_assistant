
from urllib.parse import urlsplit


class DomainValidator:
    def __init__(self, initial_url: str):
        parsed = urlsplit(initial_url)

        if not parsed.hostname:
            raise ValueError("Initial URL must have a hostname")

        self.allowed_hostname = parsed.hostname.lower()

    def is_allowed(self, url: str) -> bool:
        parsed = urlsplit(url)

        if parsed.scheme not in {"http", "https"}:
            return False

        hostname = (parsed.hostname or "").lower()

        # Exact hostname match.
        # This rejects external domains and unapproved subdomains.
        return hostname == self.allowed_hostname

    def validate(self, url: str) -> None:
        if not self.is_allowed(url):
            raise ValueError(f"URL outside allowed domain: {url}")
