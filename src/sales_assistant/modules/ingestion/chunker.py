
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

    Paragraph boundaries are preserved wherever possible.
    Long paragraphs are split into smaller token windows.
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
        """Split text into overlapping chunks without exceeding chunk_size."""

        if not text or not text.strip():
            return []

        paragraphs = [
            paragraph.strip()
            for paragraph in text.split("\n")
            if paragraph.strip()
        ]

        chunks: list[TextChunk] = []
        current_tokens: list[int] = []

        def save_chunk(tokens: list[int]) -> None:
            if not tokens:
                return

            content = self.tokenizer.decode(
                tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()

            if content:
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        content=content,
                        token_count=len(tokens),
                    )
                )

        def get_overlap(tokens: list[int]) -> list[int]:
            if self.chunk_overlap == 0:
                return []

            return tokens[-self.chunk_overlap:]

        for paragraph in paragraphs:

            paragraph_tokens = self.tokenizer.encode(
                paragraph,
                add_special_tokens=False,
            )

            if not paragraph_tokens:
                continue

            remaining_tokens = paragraph_tokens

            while remaining_tokens:

                available_space = self.chunk_size - len(current_tokens)

                # If the current chunk is full, save it and carry overlap.
                if available_space <= 0:
                    save_chunk(current_tokens)
                    current_tokens = get_overlap(current_tokens)
                    available_space = self.chunk_size - len(current_tokens)

                # Fill only the available space.
                tokens_to_add = remaining_tokens[:available_space]

                current_tokens.extend(tokens_to_add)
                remaining_tokens = remaining_tokens[len(tokens_to_add):]

                # If more paragraph tokens remain, start another chunk.
                if remaining_tokens:
                    save_chunk(current_tokens)
                    current_tokens = get_overlap(current_tokens)

        if current_tokens:
            save_chunk(current_tokens)

        return chunks



def get_document_chunker() -> DocumentChunker:
    """Create a chunker using the configured embedding tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        settings.embedding_model
    )

    return DocumentChunker(
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
