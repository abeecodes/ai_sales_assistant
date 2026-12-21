
import re

from sales_assistant.modules.retrieval.schemas import (
    RetrievedChunk,
    ContextBlock,
    AssembledContext,
)


class ContextBuilder:
    """
    Builds a context from the most relevant retrieved chunks.

    Processing order:
    1. Validate the query.
    2. Remove duplicate chunks.
    3. Rank individual chunks by similarity.
    4. Select chunks within the context character budget.
    5. Group selected adjacent chunks from the same document version.
    6. Rank the resulting blocks and build the final context.

    The character budget includes source titles, URLs, labels and content.
    """

    def __init__(self, max_context_chars: int = 12000) -> None:
        if max_context_chars < 1:
            raise ValueError("max_context_chars must be positive.")

        self.max_context_chars = max_context_chars

    @staticmethod
    def _normalize(content: str) -> str:
        return re.sub(r"\s+", " ", content).strip().casefold()

    @staticmethod
    def _get_source_prefix(chunk: RetrievedChunk) -> str:
        return (
            f"Source: {chunk.document_title or 'Untitled'}\n"
            f"URL: {chunk.source_url}\n"
            f"Content:\n"
        )

    def _remove_duplicates(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        unique_chunks = []
        seen_ids = set()
        seen_content = set()

        for chunk in chunks:
            normalized = self._normalize(chunk.content)

            if not normalized:
                continue

            if chunk.chunk_id in seen_ids:
                continue

            if normalized in seen_content:
                continue

            seen_ids.add(chunk.chunk_id)
            seen_content.add(normalized)
            unique_chunks.append(chunk)

        return unique_chunks

    def _select_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """
        Select the highest-scoring individual chunks that fit the budget.

        Each chunk is initially budgeted as a separate block. Grouping
        adjacent chunks afterwards can only reduce source-header overhead.
        """

        
        ranked_chunks = sorted(
            chunks,
            key=lambda chunk: (
                chunk.retrieval_score
                if chunk.retrieval_score is not None
                else (
                    chunk.similarity_score
                    if chunk.similarity_score is not None
                    else 0.0
                )
            ),
            reverse=True,
        )

        selected_chunks = []
        used_chars = 0

        for chunk in ranked_chunks:
            prefix = self._get_source_prefix(chunk)
            separator = "\n\n" if selected_chunks else ""

            required_chars = (
                len(separator)
                + len(prefix)
                + len(chunk.content.strip())
            )

            if used_chars + required_chars > self.max_context_chars:
                continue

            selected_chunks.append(chunk)
            used_chars += required_chars

        return selected_chunks

    def _group_adjacent_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[ContextBlock]:
        grouped = {}

        for chunk in chunks:
            key = (
                chunk.document_id,
                chunk.document_version_id,
            )

            grouped.setdefault(key, []).append(chunk)

        candidate_blocks = []

        for document_chunks in grouped.values():
            document_chunks.sort(
                key=lambda chunk: chunk.chunk_index
            )

            current_group = []

            for chunk in document_chunks:
                if (
                    current_group
                    and chunk.chunk_index
                    != current_group[-1].chunk_index + 1
                ):
                    candidate_blocks.append(
                        self._create_block(current_group)
                    )
                    current_group = []

                current_group.append(chunk)

            if current_group:
                candidate_blocks.append(
                    self._create_block(current_group)
                )

        
        candidate_blocks.sort(
            key=lambda block: (
                block.retrieval_score
                if block.retrieval_score is not None
                else (
                    block.similarity_score
                    if block.similarity_score is not None
                    else 0.0
                )
            ),
            reverse=True,
        )
        return candidate_blocks

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> AssembledContext:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Step 1: Remove duplicate chunks.
        unique_chunks = self._remove_duplicates(chunks)

        # Step 2: Rank and select individual chunks.
        selected_chunks = self._select_chunks(unique_chunks)

        # Step 3: Group only the selected adjacent chunks.
        candidate_blocks = self._group_adjacent_chunks(
            selected_chunks
        )

        # Step 4: Build the final context.
        final_blocks = []
        context_parts = []

        for block in candidate_blocks:
            prefix = (
                f"Source: {block.document_title or 'Untitled'}\n"
                f"URL: {block.source_url}\n"
                f"Content:\n"
            )

            separator = "\n\n" if context_parts else ""

            final_blocks.append(block)
            context_parts.append(
                separator + prefix + block.content
            )

        context_text = "".join(context_parts)

        # Defensive check: the selection algorithm should already
        # guarantee that the final context fits the character budget.
        if len(context_text) > self.max_context_chars:
            raise RuntimeError(
                "ContextBuilder exceeded its character budget."
            )

        return AssembledContext(
            query=query.strip(),
            total_chunks=sum(
                len(block.chunk_ids) for block in final_blocks
            ),
            total_blocks=len(final_blocks),
            context_text=context_text,
            blocks=final_blocks,
        )
    
    @staticmethod
    def _create_block(
        chunks: list[RetrievedChunk],
    ) -> ContextBlock:

        first = chunks[0]

        semantic_scores = [
            chunk.similarity_score
            for chunk in chunks
            if chunk.similarity_score is not None
        ]

        retrieval_scores = [
            chunk.retrieval_score
            for chunk in chunks
            if chunk.retrieval_score is not None
        ]

        return ContextBlock(
            document_id=first.document_id,
            document_version_id=first.document_version_id,
            document_title=first.document_title,
            source_url=first.source_url,
            chunk_ids=[
                chunk.chunk_id for chunk in chunks
            ],
            chunk_indices=[
                chunk.chunk_index for chunk in chunks
            ],
            content="\n\n".join(
                chunk.content.strip() for chunk in chunks
            ),
            similarity_score=(
                max(semantic_scores)
                if semantic_scores
                else None
            ),
            retrieval_score=(
                max(retrieval_scores)
                if retrieval_scores
                else None
            ),
        )
