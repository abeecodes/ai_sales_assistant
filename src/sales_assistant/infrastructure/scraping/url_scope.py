
from __future__ import annotations

from urllib.parse import urlsplit


# These are technical or machine-generated endpoints,
# not service categories.
EXCLUDED_PATHS = {
    "wp-admin",
    "wp-json",
    "xmlrpc.php",
}

EXCLUDED_FILE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".ttf",
    ".ico",
    ".mp4",
    ".mp3",
    ".zip",
}


def is_excluded_url(url: str) -> bool:
    """
    Exclude only technical endpoints and static assets.

    Do not add service names such as wills, citizenship,
    attestation, freezone, mainland, offshore or product names.
    """
    parsed = urlsplit(url)
    path = parsed.path.casefold().rstrip("/")

    if not path:
        return False

    segments = [
        segment
        for segment in path.split("/")
        if segment
    ]

    if any(
        segment in EXCLUDED_PATHS
        for segment in segments
    ):
        return True

    filename = segments[-1] if segments else ""

    if any(
        filename.endswith(extension)
        for extension in EXCLUDED_FILE_EXTENSIONS
    ):
        return True

    return False
