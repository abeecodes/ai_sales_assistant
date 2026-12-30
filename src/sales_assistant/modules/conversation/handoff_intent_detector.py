import re
import unicodedata

HANDOFF_PATTERNS = [
    # Want / would like to speak to someone
    r"\b(?:i\s+)?want\s+to\s+(?:speak|talk)\s+to\s+"
    r"(?:a|an|the|your)?\s*"
    r"(?:human|person|agent|sales(?:person)?|"
    r"sales\s+representative|representative|advisor|consultant|someone)\b",
    r"\b(?:i'd\s+like|i\s+would\s+like)\s+"
    r"(?:to\s+)?(?:speak|talk)\s+to\s+"
    r"(?:a|an|the|your)?\s*"
    r"(?:human|person|agent|sales|representative|advisor|consultant|someone)\b",
    # Need a human / agent
    r"\b(?:i\s+)?need\s+(?:a|an|the)?\s*"
    r"(?:human|real\s+person|person|agent|salesperson|"
    r"representative|advisor|consultant)\b",
    # Connect me
    r"\b(?:please\s+)?connect\s+me\s+(?:to|with)\s+"
    r"(?:a|an|the|your)?\s*"
    r"(?:human|person|agent|sales|your\s+team|"
    r"someone|representative|advisor|consultant)\b",
    r"\bcan\s+you\s+connect\s+me\s+(?:to|with)\s+"
    r"(?:a|an|the|your)?\s*"
    r"(?:human|person|agent|sales|your\s+team|someone)\b",
    # Transfer / put me through
    r"\b(?:transfer|put)\s+me\s+"
    r"(?:through\s+(?:to\s+)?|to\s+|with\s+)"
    r"(?:a|an|the|your)?\s*"
    r"(?:human|person|agent|sales|team|someone)\b",
    # Call / contact requests
    r"\bcan\s+(?:someone|a\s+person|your\s+team|an?\s+agent)"
    r"\s+(?:call|contact|speak|talk)\s+me\b",
    # Get me in touch
    r"\b(?:get|put)\s+me\s+in\s+touch\s+with\s+"
    r"(?:your\s+)?(?:team|sales|an?\s+agent|someone|"
    r"a\s+representative)\b",
    # Short direct requests
    r"\b(?:human|real\s+person|live\s+agent|"
    r"sales\s+representative)\s+please\b",
]


NEGATIVE_PATTERNS = [
    r"\b(?:i\s+)?(?:do\s+not|don't|dont|never)\s+"
    r"(?:want|need|wish)\s+to\s+(?:speak|talk)\s+to\b",
    r"\bno\s+(?:human|agent|salesperson|representative)\s+"
    r"(?:needed|required|please)\b",
    r"\bnot\s+interested\s+in\s+(?:a\s+)?"
    r"(?:call|meeting|consultation|human|agent)\b",
    r"\b(?:i\s+)?(?:don't|dont|do\s+not|never)\s+"
    r"(?:need|want)\s+(?:a|an|the)?\s*"
    r"(?:human|person|agent|salesperson|representative|advisor|consultant)\b",
]


def normalize_message(message: str) -> str:
    """Normalize customer text for deterministic intent matching."""
    message = unicodedata.normalize("NFKC", message)
    message = message.lower().strip()
    return re.sub(r"\s+", " ", message)


def is_explicit_handoff_request(message: str) -> bool:
    """
    Detect clear customer requests for human or sales assistance.

    Contextual responses such as 'yes' or 'sure' are handled
    separately by MeetingIntentExtractor.
    """
    if not message or not message.strip():
        return False

    normalized = normalize_message(message)

    if any(re.search(pattern, normalized, re.IGNORECASE) for pattern in NEGATIVE_PATTERNS):
        return False

    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in HANDOFF_PATTERNS)
