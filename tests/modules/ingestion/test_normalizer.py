
from sales_assistant.modules.ingestion.normalizer import (
    normalize_text,
    normalize_blocks,
    build_cleaned_content,
)


def test_normalize_text():
    text = "  Dubai   Mainland \r\n\r\n Company Setup  "

    result = normalize_text(text)

    assert result == "Dubai Mainland\n\nCompany Setup"


def test_normalize_blocks_preserves_table():
    blocks = [
        {
            "type": "table",
            "caption": "Pricing",
            "rows": [
                [
                    {"text": "License", "type": "td"},
                    {"text": " AED 10,000 ", "type": "td"},
                ]
            ],
        }
    ]

    result = normalize_blocks(blocks)

    assert result[0]["caption"] == "Pricing"
    assert result[0]["rows"][0][1]["text"] == "AED 10,000"


def test_build_cleaned_content():
    blocks = [
        {"type": "heading", "text": "Required Documents"},
        {"type": "list", "items": ["Passport copy", "Visa copy"]},
    ]

    result = build_cleaned_content(blocks)

    assert "Required Documents" in result
    assert "- Passport copy" in result
    assert "- Visa copy" in result
