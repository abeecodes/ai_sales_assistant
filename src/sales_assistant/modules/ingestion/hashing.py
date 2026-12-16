
import hashlib


def generate_content_hash(content: str) -> str:
    """
    Generate a deterministic SHA-256 content hash.
    """
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()
