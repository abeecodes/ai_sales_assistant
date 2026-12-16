
from sales_assistant.modules.ingestion.hashing import (
    generate_content_hash,
)


def test_same_content_produces_same_hash():
    assert generate_content_hash("Dubai Mainland") == (
        generate_content_hash("Dubai Mainland")
    )


def test_changed_content_produces_different_hash():
    assert generate_content_hash("Dubai Mainland") != (
        generate_content_hash("Abu Dhabi Mainland")
    )


def test_hash_length():
    assert len(generate_content_hash("Test")) == 64
