
import re
from collections import defaultdict
from typing import Any

from sales_assistant.modules.retrieval.schemas import (
    RetrievedChunk,
    ContextBlock,
    AssembledContext,
)


class ContextBuilder:
    """
    Builds context using relevance-aware, source-diverse selection.

    Processing:
    1. Validate query.
    2. Remove duplicate chunk IDs and empty content.
    3. Rank chunks by retrieval score.
    4. Select one chunk per document where possible.
    5. Select additional chunks by retrieval score.
    6. Group adjacent chunks.
    7. Build final context.
    8. Generate selection diagnostics.

    The character budget includes source titles, URLs,
    labels, separators and chunk content.
    """

    def __init__(
        self,
        max_context_chars: int = 12000,
        initial_chunks_per_document: int = 1,
    ) -> None:

        if max_context_chars < 1:
            raise ValueError(
                "max_context_chars must be positive."
            )

        if initial_chunks_per_document < 1:
            raise ValueError(
                "initial_chunks_per_document must be positive."
            )

        self.max_context_chars = max_context_chars
        self.initial_chunks_per_document = (
            initial_chunks_per_document
        )

    @staticmethod
    def _normalize(content: str) -> str:
        return re.sub(
            r"\s+",
            " ",
            content,
        ).strip().casefold()

    @staticmethod
    def _get_source_prefix(
        chunk: RetrievedChunk,
    ) -> str:

        return (
            f"Source: {chunk.document_title or 'Untitled'}\n"
            f"URL: {chunk.source_url}\n"
            f"Content:\n"
        )

    @staticmethod
    def _get_document_key(
        chunk: RetrievedChunk,
    ) -> tuple:

        return (
            chunk.document_id,
            chunk.document_version_id,
        )

    @staticmethod
    def _get_score(
        chunk: RetrievedChunk,
    ) -> float:

        if chunk.retrieval_score is not None:
            return chunk.retrieval_score

        if chunk.similarity_score is not None:
            return chunk.similarity_score

        if chunk.keyword_score is not None:
            return chunk.keyword_score

        return 0.0

    def _get_chunk_cost(
        self,
        chunk: RetrievedChunk,
        needs_separator: bool,
    ) -> int:

        separator_cost = 2 if needs_separator else 0

        return (
            separator_cost
            + len(self._get_source_prefix(chunk))
            + len(chunk.content.strip())
        )

    def _remove_duplicates(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:

        unique_chunks = []
        seen_ids = set()

        for chunk in chunks:

            if not self._normalize(chunk.content):
                continue

            if chunk.chunk_id in seen_ids:
                continue

            seen_ids.add(chunk.chunk_id)
            unique_chunks.append(chunk)

        return unique_chunks

    def _select_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:

        ranked_chunks = sorted(
            chunks,
            key=self._get_score,
            reverse=True,
        )

        selected_chunks = []
        selection_diagnostics = []

        selected_ids = set()
        selected_document_counts = defaultdict(int)

        used_chars = 0

        def try_select(
            chunk: RetrievedChunk,
            selection_stage: str,
        ) -> bool:

            nonlocal used_chars

            needs_separator = bool(selected_chunks)

            required_chars = self._get_chunk_cost(
                chunk,
                needs_separator,
            )

            remaining_chars = (
                self.max_context_chars - used_chars
            )

            if required_chars > remaining_chars:

                selection_diagnostics.append({
                    "chunk_id": str(chunk.chunk_id),
                    "document_title": chunk.document_title,
                    "source_url": chunk.source_url,
                    "chunk_index": chunk.chunk_index,
                    "retrieval_score": self._get_score(chunk),
                    "characters_required": required_chars,
                    "remaining_budget": remaining_chars,
                    "selected": False,
                    "reason": "character_budget_exceeded",
                    "stage": selection_stage,
                })

                return False

            selected_chunks.append(chunk)
            selected_ids.add(chunk.chunk_id)

            selected_document_counts[
                self._get_document_key(chunk)
            ] += 1

            used_chars += required_chars

            selection_diagnostics.append({
                "chunk_id": str(chunk.chunk_id),
                "document_title": chunk.document_title,
                "source_url": chunk.source_url,
                "chunk_index": chunk.chunk_index,
                "retrieval_score": self._get_score(chunk),
                "characters_required": required_chars,
                "remaining_budget": (
                    self.max_context_chars - used_chars
                ),
                "selected": True,
                "reason": "selected",
                "stage": selection_stage,
            })

            return True

        # Stage 1: Give each document an initial opportunity.
        documents_seen = set()

        for chunk in ranked_chunks:

            document_key = self._get_document_key(chunk)

            if document_key in documents_seen:
                continue

            documents_seen.add(document_key)

            try_select(
                chunk,
                selection_stage="source_diversity",
            )

        # Stage 2: Fill remaining budget using relevance ranking.
        for chunk in ranked_chunks:

            if chunk.chunk_id in selected_ids:
                continue

            try_select(
                chunk,
                selection_stage="relevance_fill",
            )

        return selected_chunks, selection_diagnostics

    def _group_adjacent_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[ContextBlock]:

        grouped = defaultdict(list)

        for chunk in chunks:

            key = self._get_document_key(chunk)

            grouped[key].append(chunk)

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
                else 0.0
            ),
            reverse=True,
        )

        return candidate_blocks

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
                chunk.chunk_id
                for chunk in chunks
            ],

            chunk_indices=[
                chunk.chunk_index
                for chunk in chunks
            ],

            content="\n\n".join(
                chunk.content.strip()
                for chunk in chunks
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

    def _build_document_contributions(
        self,
        retrieved_chunks: list[RetrievedChunk],
        selected_chunks: list[RetrievedChunk],
        final_blocks: list[ContextBlock],
    ) -> list[dict[str, Any]]:

        retrieved_by_document = defaultdict(list)
        selected_by_document = defaultdict(list)
        characters_by_document = defaultdict(int)

        for chunk in retrieved_chunks:

            retrieved_by_document[
                self._get_document_key(chunk)
            ].append(chunk)

        for chunk in selected_chunks:

            selected_by_document[
                self._get_document_key(chunk)
            ].append(chunk)

        for block in final_blocks:

            key = (
                block.document_id,
                block.document_version_id,
            )

            prefix = (
                f"Source: {block.document_title or 'Untitled'}\n"
                f"URL: {block.source_url}\n"
                f"Content:\n"
            )

            characters_by_document[key] += (
                len(prefix) + len(block.content)
            )

        contributions = []

        for key, retrieved in retrieved_by_document.items():

            selected = selected_by_document.get(key, [])

            first = retrieved[0]

            contributions.append({
                "document_id": str(first.document_id),
                "document_version_id": str(
                    first.document_version_id
                ),
                "document_title": first.document_title,
                "source_url": first.source_url,
                "retrieved_chunks": len(retrieved),
                "selected_chunks": len(selected),
                "excluded_chunks": (
                    len(retrieved) - len(selected)
                ),
                "context_characters": (
                    characters_by_document.get(key, 0)
                ),
            })

        contributions.sort(
            key=lambda item: item["context_characters"],
            reverse=True,
        )

        return contributions

    def _build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[AssembledContext, dict[str, Any]]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        unique_chunks = self._remove_duplicates(chunks)

        selected_chunks, selection_diagnostics = (
            self._select_chunks(unique_chunks)
        )

        candidate_blocks = self._group_adjacent_chunks(
            selected_chunks
        )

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

        if len(context_text) > self.max_context_chars:

            raise RuntimeError(
                "ContextBuilder exceeded its character budget."
            )

        assembled_context = AssembledContext(
            query=query.strip(),

            total_chunks=sum(
                len(block.chunk_ids)
                for block in final_blocks
            ),

            total_blocks=len(final_blocks),
            context_text=context_text,
            blocks=final_blocks,
        )

        original_document_keys = {
            self._get_document_key(chunk)
            for chunk in chunks
        }

        unique_document_keys = {
            self._get_document_key(chunk)
            for chunk in unique_chunks
        }

        selected_document_keys = {
            self._get_document_key(chunk)
            for chunk in selected_chunks
        }

        diagnostics = {
            "original_chunks": len(chunks),
            "unique_chunks": len(unique_chunks),

            "duplicate_or_empty_chunks": (
                len(chunks) - len(unique_chunks)
            ),

            "selected_chunks": len(selected_chunks),

            "excluded_chunks": (
                len(unique_chunks) - len(selected_chunks)
            ),

            "original_documents": len(original_document_keys),
            "unique_documents": len(unique_document_keys),
            "selected_documents": len(selected_document_keys),

            "context_blocks": len(final_blocks),

            "total_context_characters": len(context_text),
            "max_context_characters": self.max_context_chars,

            "remaining_context_characters": (
                self.max_context_chars - len(context_text)
            ),

            "selection_diagnostics": selection_diagnostics,

            "document_contributions": (
                self._build_document_contributions(
                    retrieved_chunks=unique_chunks,
                    selected_chunks=selected_chunks,
                    final_blocks=final_blocks,
                )
            ),
        }

        return assembled_context, diagnostics

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> AssembledContext:

        context, _ = self._build(query, chunks)

        return context

    def build_with_diagnostics(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[AssembledContext, dict[str, Any]]:

        return self._build(query, chunks)
