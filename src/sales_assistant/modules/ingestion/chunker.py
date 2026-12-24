
from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sales_assistant.core.config import settings


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_index: int
    content: str
    token_count: int


class DocumentChunker:
    """
    Splits document content into overlapping token-based chunks.

    Original text formatting, including paragraph boundaries,
    is preserved wherever possible.

    Long documents are divided into token windows with overlap.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[TextChunk]:
        """
        Create overlapping token windows while preserving original text.

        Token offsets are used to extract text from the original input,
        rather than decoding token IDs and losing formatting.
        """

        if not text or not text.strip():
            return []

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )

        token_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]

        if not token_ids:
            return []

        if len(token_ids) != len(offsets):
            raise ValueError(
                "Tokenizer returned mismatched token IDs and offsets."
            )

        chunks: list[TextChunk] = []

        step = self.chunk_size - self.chunk_overlap

        start_token = 0

        while start_token < len(token_ids):

            end_token = min(
                start_token + self.chunk_size,
                len(token_ids),
            )

            start_char = offsets[start_token][0]
            end_char = offsets[end_token - 1][1]

            content = text[start_char:end_char].strip()

            if content:
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        content=content,
                        token_count=end_token - start_token,
                    )
                )

            if end_token >= len(token_ids):
                break

            start_token += step

        return chunks


def get_document_chunker() -> DocumentChunker:
    """Create a chunker using the configured embedding tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        settings.embedding_model
    )

    if not tokenizer.is_fast:
        raise ValueError(
            "DocumentChunker requires a fast tokenizer "
            "to preserve original text boundaries."
        )

    return DocumentChunker(
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
