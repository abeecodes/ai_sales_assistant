
import pytest

from transformers import AutoTokenizer

from sales_assistant.modules.ingestion.chunker import (
    DocumentChunker,
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@pytest.fixture
def chunker(tokenizer):
    return DocumentChunker(
        tokenizer=tokenizer,
        chunk_size=50,
        chunk_overlap=10,
    )


def test_empty_text_returns_no_chunks(chunker):
    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_short_text_returns_one_chunk(chunker):
    text = "Dubai Mainland company formation requires a trade license."

    chunks = chunker.chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content
    assert chunks[0].token_count > 0


def test_long_text_creates_multiple_chunks(chunker):
    text = " ".join(
        ["Dubai company formation requirements"] * 100
    )

    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk.chunk_index == index
        assert chunk.token_count <= 50


def test_overlap_is_present(tokenizer):
    chunker = DocumentChunker(
        tokenizer=tokenizer,
        chunk_size=30,
        chunk_overlap=10,
    )

    text = " ".join(
        [f"requirement{i}" for i in range(100)]
    )

    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1

    first_tokens = tokenizer.encode(
        chunks[0].content,
        add_special_tokens=False,
    )

    second_tokens = tokenizer.encode(
        chunks[1].content,
        add_special_tokens=False,
    )

    assert first_tokens[-10:] == second_tokens[:10]


def test_invalid_chunk_configuration(tokenizer):
    with pytest.raises(ValueError):
        DocumentChunker(
            tokenizer=tokenizer,
            chunk_size=50,
            chunk_overlap=50,
        )

def test_chunks_never_exceed_configured_size(chunker):
    text = "\n".join([
        "A " * 45,
        "B " * 45,
        "C " * 45,
    ])

    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.token_count <= chunker.chunk_size