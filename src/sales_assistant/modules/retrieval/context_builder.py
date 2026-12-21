
import re

from sales_assistant.modules.retrieval.schemas import (
    RetrievedChunk,
    ContextBlock,
    AssembledContext,
)


class ContextBuilder:
    """
    Combines retrieved chunks into coherent context blocks.

    Features:
    - Removes duplicate chunks.
    - Groups adjacent chunks from the same document version.
    - Preserves the original chunk order.
    - Retains source information.
    - Limits the total context size.
    """

    def __init__(self, max_context_chars: int = 12000) -> None:
        if max_context_chars < 1:
            raise ValueError("max_context_chars must be positive.")

        self.max_context_chars = max_context_chars

    @staticmethod
    def _normalize(content: str) -> str:
        return re.sub(r"\s+", " ", content).strip().casefold()

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> AssembledContext:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Step 1: Remove duplicate chunks.
        unique_chunks = []
        seen_ids = set()
        seen_content = set()

        for chunk in chunks:
            normalized = self._normalize(chunk.content)

            if chunk.chunk_id in seen_ids or normalized in seen_content:
                continue

            seen_ids.add(chunk.chunk_id)
            seen_content.add(normalized)
            unique_chunks.append(chunk)

        # Step 2: Group chunks by document version.
        grouped = {}

        for chunk in unique_chunks:
            key = (
                chunk.document_id,
                chunk.document_version_id,
            )

            grouped.setdefault(key, []).append(chunk)

        # Step 3: Sort chunks and combine adjacent chunks.
        candidate_blocks = []

        for document_chunks in grouped.values():

            document_chunks.sort(key=lambda item: item.chunk_index)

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

        # Step 4: Prioritize blocks by their best similarity score.
        candidate_blocks.sort(
            key=lambda block: block.similarity_score,
            reverse=True,
        )
        
        # Step 5: Apply the context size limit,
        # including source headers and URLs.
        final_blocks = []
        context_parts = []
        remaining_chars = self.max_context_chars

        for block in candidate_blocks:

            prefix = (
                f"Source: {block.document_title or 'Untitled'}\n"
                f"URL: {block.source_url}\n"
                f"Content:\n"
            )

            separator = "\n\n" if context_parts else ""
            available_chars = (
                remaining_chars - len(separator) - len(prefix)
            )

            if available_chars <= 0:
                break

            content = block.content

            if len(content) > available_chars:
                content = content[:available_chars].rsplit(" ", 1)[0]

            if not content.strip():
                break

            final_block = block.model_copy(
                update={"content": content}
            )

            final_blocks.append(final_block)
            context_parts.append(separator + prefix + content)

            remaining_chars -= len(separator + prefix + content)

        # Step 6: Build the final context.
        context_text = "".join(context_parts)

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

        return ContextBlock(
            document_id=first.document_id,
            document_version_id=first.document_version_id,
            document_title=first.document_title,
            source_url=first.source_url,
            chunk_ids=[chunk.chunk_id for chunk in chunks],
            chunk_indices=[chunk.chunk_index for chunk in chunks],
            content="\n\n".join(
                chunk.content.strip() for chunk in chunks
            ),
            similarity_score=max(
                chunk.similarity_score for chunk in chunks
            ),
        )
