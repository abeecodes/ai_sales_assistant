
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
    Builds context using query relevance, source diversity and a
    strict rendered-character budget.

    Processing:
    1. Validate query.
    2. Remove duplicate chunk IDs and empty content.
    3. Calculate query relevance for each chunk.
    4. Select query-relevant chunks first.
    5. Give other documents an opportunity to contribute.
    6. Fill remaining budget by relevance and retrieval score.
    7. Group adjacent chunks.
    8. Build final context and diagnostics.

    The character budget includes source titles, URLs, labels,
    separators and chunk content.
    """

    # Common words that generally provide little retrieval value.
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "been",
        "being", "by", "can", "could", "do", "does", "during",
        "for", "from", "how", "i", "in", "into", "is", "it",
        "its", "may", "might", "of", "on", "or", "should",
        "the", "their", "them", "there", "these", "this",
        "those", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "would",
    }

    # Broad domain terms that are common across many InZone pages.
    GENERIC_TERMS = {
        "business", "businesses", "company", "companies",
        "dubai", "uae", "setup", "formation",
    }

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
    def _tokenize(content: str) -> set[str]:
        """
        Extract searchable terms while preserving hyphenated words
        as individual tokens too.

        Example:
        'pre-approvals' -> {'pre-approvals', 'pre', 'approvals'}
        """

        normalized = content.casefold()

        tokens = set(
            re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized)
        )

        for token in list(tokens):
            if "-" in token:
                tokens.update(token.split("-"))

        return tokens

    @classmethod
    def _get_query_terms(cls, query: str) -> set[str]:
        terms = cls._tokenize(query)

        return {
            term
            for term in terms
            if term not in cls.STOPWORDS
            and term not in cls.GENERIC_TERMS
            and len(term) > 1
        }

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

    @classmethod
    def _calculate_query_relevance(
        cls,
        query: str,
        content: str,
    ) -> dict[str, Any]:
        """
        Calculate lightweight lexical relevance.

        This is a context-selection signal, not a replacement
        for semantic retrieval or Reciprocal Rank Fusion.
        """

        query_terms = cls._get_query_terms(query)
        content_terms = cls._tokenize(content)

        if not query_terms:
            return {
                "score": 0.0,
                "matched_terms": [],
                "unmatched_terms": [],
            }

        matched_terms = sorted(
            query_terms.intersection(content_terms)
        )

        unmatched_terms = sorted(
            query_terms.difference(content_terms)
        )

        score = len(matched_terms) / len(query_terms)

        # Reward exact matching of informative multi-word phrases.
        normalized_query = cls._normalize(query)
        normalized_content = cls._normalize(content)

        query_words = [
            word
            for word in re.findall(r"[a-z0-9]+", normalized_query)
            if word not in cls.STOPWORDS
            and word not in cls.GENERIC_TERMS
            and len(word) > 1
        ]

        matched_phrases = []

        for index in range(len(query_words) - 1):
            phrase = (
                query_words[index]
                + " "
                + query_words[index + 1]
            )

            if phrase in normalized_content:
                matched_phrases.append(phrase)

        if query_words:
            phrase_bonus = min(
                0.15,
                0.05 * len(matched_phrases),
            )
        else:
            phrase_bonus = 0.0

        score = min(1.0, score + phrase_bonus)

        return {
            "score": round(score, 4),
            "matched_terms": matched_terms,
            "unmatched_terms": unmatched_terms,
            "matched_phrases": matched_phrases,
        }

    def _remove_duplicates(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:

        unique_chunks = []
        seen_ids = set()
        seen_content = set()

        for chunk in chunks:
            normalized_content = self._normalize(
                chunk.content
            )

            if not normalized_content:
                continue

            if chunk.chunk_id in seen_ids:
                continue

            if normalized_content in seen_content:
                continue

            seen_ids.add(chunk.chunk_id)
            seen_content.add(normalized_content)
            unique_chunks.append(chunk)

        return unique_chunks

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

    def _render_blocks(
        self,
        blocks: list[ContextBlock],
    ) -> str:
        """Render blocks exactly as they appear in final context."""

        context_parts = []

        for block in blocks:
            prefix = (
                f"Source: {block.document_title or 'Untitled'}\n"
                f"URL: {block.source_url}\n"
                f"Content:\n"
            )

            separator = "\n\n" if context_parts else ""

            context_parts.append(
                separator + prefix + block.content
            )

        return "".join(context_parts)

    def _select_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:

        relevance_by_id = {}

        for chunk in chunks:
            relevance_by_id[chunk.chunk_id] = (
                self._calculate_query_relevance(
                    query=query,
                    content=chunk.content,
                )
            )

        # Query relevance is the primary selection signal.
        # Retrieval score breaks ties.
        ranked_chunks = sorted(
            chunks,
            key=lambda chunk: (
                relevance_by_id[chunk.chunk_id]["score"],
                self._get_score(chunk),
            ),
            reverse=True,
        )

        selected_chunks: list[RetrievedChunk] = []
        selected_ids = set()

        selected_per_document = defaultdict(int)
        selection_diagnostics = []

        def try_select(
            chunk: RetrievedChunk,
            stage: str,
        ) -> bool:

            proposed_chunks = selected_chunks + [chunk]

            proposed_blocks = self._group_adjacent_chunks(
                proposed_chunks
            )

            proposed_context = self._render_blocks(
                proposed_blocks
            )

            required_chars = len(proposed_context)
            fits = required_chars <= self.max_context_chars

            relevance = relevance_by_id[chunk.chunk_id]

            diagnostic = {
                "chunk_id": str(chunk.chunk_id),
                "document_title": chunk.document_title,
                "source_url": chunk.source_url,
                "chunk_index": chunk.chunk_index,
                "retrieval_score": self._get_score(chunk),
                "query_relevance_score": relevance["score"],
                "matched_query_terms": relevance["matched_terms"],
                "unmatched_query_terms": relevance["unmatched_terms"],
                "matched_query_phrases": relevance.get(
                    "matched_phrases", []
                ),
                "characters_required": required_chars,
                "remaining_budget": (
                    self.max_context_chars - required_chars
                ),
                "selected": fits,
                "reason": (
                    "selected"
                    if fits
                    else "character_budget_exceeded"
                ),
                "stage": stage,
            }

            selection_diagnostics.append(diagnostic)

            if not fits:
                return False

            selected_chunks.append(chunk)
            selected_ids.add(chunk.chunk_id)

            document_key = self._get_document_key(chunk)
            selected_per_document[document_key] += 1

            return True

        # Stage 1:
        # Select chunks with actual query-term overlap first.
        query_relevant_chunks = [
            chunk
            for chunk in ranked_chunks
            if relevance_by_id[chunk.chunk_id]["score"] > 0
        ]

        for chunk in query_relevant_chunks:
            try_select(
                chunk=chunk,
                stage="query_relevance",
            )

        # Stage 2:
        # Give other documents an opportunity to contribute.
        # This stage only considers chunks without query-term overlap.
        for chunk in ranked_chunks:

            if chunk.chunk_id in selected_ids:
                continue

            if relevance_by_id[chunk.chunk_id]["score"] > 0:
                continue

            document_key = self._get_document_key(chunk)

            if (
                selected_per_document[document_key]
                >= self.initial_chunks_per_document
            ):
                continue

            try_select(
                chunk=chunk,
                stage="source_diversity",
            )

        # Stage 3:
        # Fill any remaining budget by relevance and retrieval score.
        for chunk in ranked_chunks:

            if chunk.chunk_id in selected_ids:
                continue

            try_select(
                chunk=chunk,
                stage="relevance_ranked",
            )

        return selected_chunks, selection_diagnostics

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
            self._select_chunks(
                query=query.strip(),
                chunks=unique_chunks,
            )
        )

        final_blocks = self._group_adjacent_chunks(
            selected_chunks
        )

        context_text = self._render_blocks(
            final_blocks
        )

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
