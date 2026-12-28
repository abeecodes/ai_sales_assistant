
import logging
import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)
from sales_assistant.infrastructure.retrieval.rrf import (
    ReciprocalRankFusion,
)
from sales_assistant.modules.query_understanding import (
    QueryUnderstandingRequest,
    QueryUnderstandingService,
)
from sales_assistant.modules.query_understanding.metadata_filter_builder import (
    build_metadata_filters,
)
from sales_assistant.modules.retrieval.context_builder import (
    ContextBuilder,
)
from sales_assistant.modules.retrieval.schemas import (
    AssembledContext,
    RetrievalRequest,
    RetrievedChunk,
)
from sales_assistant.modules.retrieval.service import (
    RetrievalService,
)

logger = logging.getLogger(__name__)


class QueryEnhancedRetrievalPipeline:
    """
    Query understanding followed by multi-query hybrid retrieval.

    Original query and expanded queries are independently
    searched using semantic and keyword retrieval.

    All ranked lists are combined using RRF before
    context assembly.
    """

    def __init__(
        self,
        session: AsyncSession | None = None,
        embedding_provider: HuggingFaceEmbeddingProvider | None = None,
        retrieval_service: RetrievalService | None = None,
        query_understanding_service: QueryUnderstandingService | None = None,
        context_builder: ContextBuilder | None = None,
        rrf: ReciprocalRankFusion | None = None,
        max_query_variants: int = 3,
        candidate_multiplier: int = 3,
    ) -> None:

        if retrieval_service is None and session is None:
            raise ValueError(
                "A database session is required when no "
                "retrieval service is provided."
            )

        if max_query_variants < 1:
            raise ValueError(
                "max_query_variants must be at least 1."
            )

        if candidate_multiplier < 1:
            raise ValueError(
                "candidate_multiplier must be at least 1."
            )

        self.retrieval_service = (
            retrieval_service
            or RetrievalService(
                session=session,
                embedding_provider=embedding_provider,
            )
        )

        self.query_understanding_service = (
            query_understanding_service
            or QueryUnderstandingService()
        )

        self.context_builder = context_builder or ContextBuilder()

        self.rrf = rrf or ReciprocalRankFusion(k=60)

        self.max_query_variants = max_query_variants
        self.candidate_multiplier = candidate_multiplier

    @staticmethod
    def _unique_queries(
        original_query: str,
        expanded_queries: list[str],
        limit: int,
    ) -> list[str]:
        """
        Preserve the original query and remove duplicate expansions.
        """

        queries = []
        seen = set()

        for query in [original_query, *expanded_queries]:

            normalized = " ".join(query.split())
            key = normalized.casefold()

            if not normalized or key in seen:
                continue

            seen.add(key)
            queries.append(normalized)

            if len(queries) >= limit:
                break

        return queries

    
    async def _understand_query_with_filters(
        self,
        query: str,
    ) -> tuple[list[str], Any]:
        """
        Understand the query and generate metadata filters.

        Returns query variants and optional metadata filters.
        Falls back to the original query without filters on failure.
        """

        try:
            understanding = (
                await self.query_understanding_service.understand(
                    QueryUnderstandingRequest(query=query)
                )
            )

            queries = self._unique_queries(
                original_query=query,
                expanded_queries=understanding.expanded_queries,
                limit=self.max_query_variants,
            )

            metadata_filters = build_metadata_filters(understanding)

            logger.info(
                "Query understanding completed. Intent=%s, filters=%s",
                getattr(understanding, "intent", "unknown"),
                (
                    metadata_filters.model_dump()
                    if metadata_filters is not None
                    else None
                ),
            )

            return queries, metadata_filters

        except Exception:
            logger.exception(
                "Query understanding failed. "
                "Falling back to unfiltered retrieval."
            )

            return [query], None


    async def _understand_query(
        self,
        query: str,
    ) -> list[str]:
        """
        Preserve the original method contract.

        Returns only query variants, maintaining compatibility
        with existing callers and tests.
        """

        queries, _ = await self._understand_query_with_filters(query)

        return queries


    async def _retrieve_multiple_queries(
        self,
        queries: list[str],
        request: RetrievalRequest,
    ) -> tuple[list[list[dict[str, Any]]], dict]:

        ranked_lists = []
        scores_by_chunk = {}

        candidate_top_k = min(
            max(request.top_k * self.candidate_multiplier, 10),
            50,
        )

        modes = (
            ["semantic", "keyword"]
            if request.retrieval_mode == "hybrid"
            else [request.retrieval_mode]
        )

        for query_index, query in enumerate(queries, start=1):

            for mode in modes:

                retrieval_request = RetrievalRequest(
                    query=query,
                    top_k=candidate_top_k,
                    min_similarity=request.min_similarity,
                    retrieval_mode=mode,
                    metadata_filters=request.metadata_filters,
                )

                started_at = time.perf_counter()

                # Keep sequential execution because the searches
                # share the same SQLAlchemy AsyncSession.
                response = await self.retrieval_service.retrieve(
                    retrieval_request
                )

                elapsed = time.perf_counter() - started_at

                candidates = []

                for chunk in response.results:

                    candidate = chunk.model_dump()
                    candidates.append(candidate)

                    chunk_id = candidate["chunk_id"]

                    if chunk_id not in scores_by_chunk:
                        scores_by_chunk[chunk_id] = {
                            "similarity_score": None,
                            "keyword_score": None,
                        }

                    score_data = scores_by_chunk[chunk_id]

                    similarity = candidate.get("similarity_score")
                    keyword = candidate.get("keyword_score")

                    if similarity is not None:
                        current = score_data["similarity_score"]
                        score_data["similarity_score"] = (
                            similarity
                            if current is None
                            else max(current, similarity)
                        )

                    if keyword is not None:
                        current = score_data["keyword_score"]
                        score_data["keyword_score"] = (
                            keyword
                            if current is None
                            else max(current, keyword)
                        )

                ranked_lists.append(candidates)

                logger.info(
                    "Enhanced retrieval | query=%s/%s | mode=%s | "
                    "candidates=%s | duration=%.3fs",
                    query_index,
                    len(queries),
                    mode,
                    len(candidates),
                    elapsed,
                )

        logger.info(
            "Enhanced retrieval summary | query_variants=%s | "
            "ranked_lists=%s | unique_chunks=%s",
            len(queries),
            len(ranked_lists),
            len(scores_by_chunk),
        )

        return ranked_lists, scores_by_chunk

    async def run(
        self,
        request: RetrievalRequest,
    ) -> AssembledContext:

        original_query = request.query.strip()

        if not original_query:
            raise ValueError("Search query cannot be empty.")

        # Step 1: Understand the customer's question.
        queries, metadata_filters = (
            await self._understand_query_with_filters(original_query)
        )

        # Step 2: Attach metadata filters to the retrieval request.
        filtered_request = request.model_copy(
            update={
                "metadata_filters": metadata_filters,
            }
        )
        # Step 3: Retrieve candidates for every query variant.
        ranked_lists, scores_by_chunk = (
            await self._retrieve_multiple_queries(
                queries=queries,
                request=filtered_request,
            )
        )

        # Step 4: Fuse all ranked lists.
        fused_results = self.rrf.fuse(
            ranked_lists=ranked_lists,
            top_k=request.top_k,
        )

        # Step 5: Restore original score information and
        # assign the final RRF score.
        final_chunks = []

        for result in fused_results:

            chunk_id = result["chunk_id"]

            score_data = scores_by_chunk.get(
                chunk_id,
                {},
            )

            result["similarity_score"] = score_data.get(
                "similarity_score"
            )

            result["keyword_score"] = score_data.get(
                "keyword_score"
            )

            result["retrieval_score"] = result["rrf_score"]

            final_chunks.append(
                RetrievedChunk.model_validate(result)
            )

        # Step 6: Build context using the original question.
        return self.context_builder.build(
            query=original_query,
            chunks=final_chunks,
        )
