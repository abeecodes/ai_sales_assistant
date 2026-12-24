
import asyncio
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)
from sales_assistant.infrastructure.retrieval.vector_search import (
    VectorSearchRepository,
)
from sales_assistant.infrastructure.retrieval.keyword_search import (
    KeywordSearchRepository,
)
from sales_assistant.infrastructure.retrieval.rrf import (
    ReciprocalRankFusion,
)
from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    RetrievedChunk,
    RetrievalResponse,
)


class RetrievalService:
    def __init__(
        self,
        session: AsyncSession,
        embedding_provider: HuggingFaceEmbeddingProvider | None = None,
        rrf: ReciprocalRankFusion | None = None,
        semantic_candidate_k: int = 20,
        keyword_candidate_k: int = 20,
    ) -> None:

        if not 1 <= semantic_candidate_k <= 50:
            raise ValueError(
                "semantic_candidate_k must be between 1 and 50."
            )

        if not 1 <= keyword_candidate_k <= 50:
            raise ValueError(
                "keyword_candidate_k must be between 1 and 50."
            )

        self.session = session

        self.embedding_provider = (
            embedding_provider or HuggingFaceEmbeddingProvider()
        )

        self.vector_repository = VectorSearchRepository(session)
        self.keyword_repository = KeywordSearchRepository(session)

        self.rrf = rrf or ReciprocalRankFusion(k=60)

        self.semantic_candidate_k = semantic_candidate_k
        self.keyword_candidate_k = keyword_candidate_k

    async def _retrieve_candidates(
        self,
        request: RetrievalRequest,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        """Retrieve candidates and produce the final ranked results."""

        query = request.query.strip()

        if not query:
            raise ValueError("Search query cannot be empty.")

        semantic_results = []
        keyword_results = []
        fused_results = []

        if request.retrieval_mode in ("semantic", "hybrid"):
            query_embedding = await asyncio.to_thread(
                self.embedding_provider.embed_text,
                query,
            )

            semantic_results = await self.vector_repository.search(
                query_embedding=query_embedding,
                top_k=self.semantic_candidate_k,
                min_similarity=request.min_similarity,
                metadata_filters=request.metadata_filters,
            )

        if request.retrieval_mode in ("keyword", "hybrid"):
            keyword_results = await self.keyword_repository.search(
                query=query,
                top_k=self.keyword_candidate_k,
                metadata_filters=request.metadata_filters,
            )

        if request.retrieval_mode == "semantic":
            final_results = [
                {
                    **result,
                    "retrieval_score": result["similarity_score"],
                }
                for result in semantic_results
            ]

        elif request.retrieval_mode == "keyword":
            final_results = [
                {
                    **result,
                    "similarity_score": None,
                    "retrieval_score": result["keyword_score"],
                }
                for result in keyword_results
            ]

        else:
            fused_results = self.rrf.fuse(
                ranked_lists=[
                    semantic_results,
                    keyword_results,
                ],
                top_k=request.top_k,
            )

            semantic_scores = {
                result["chunk_id"]: result["similarity_score"]
                for result in semantic_results
            }

            keyword_scores = {
                result["chunk_id"]: result["keyword_score"]
                for result in keyword_results
            }

            final_results = [
                {
                    **result,
                    "similarity_score": semantic_scores.get(
                        result["chunk_id"]
                    ),
                    "keyword_score": keyword_scores.get(
                        result["chunk_id"]
                    ),
                    "retrieval_score": result["rrf_score"],
                }
                for result in fused_results
            ]

        return (
            semantic_results,
            keyword_results,
            fused_results,
            final_results,
        )

    @staticmethod
    def _build_response(
        query: str,
        results: list[dict[str, Any]],
    ) -> RetrievalResponse:
        retrieved_chunks = [
            RetrievedChunk(**result)
            for result in results
        ]

        return RetrievalResponse(
            query=query,
            total_results=len(retrieved_chunks),
            results=retrieved_chunks,
        )

    async def retrieve(
        self,
        request: RetrievalRequest,
    ) -> RetrievalResponse:
        """Normal retrieval interface used by the application."""

        (
            _,
            _,
            _,
            final_results,
        ) = await self._retrieve_candidates(request)

        return self._build_response(
            query=request.query.strip(),
            results=final_results,
        )

    async def retrieve_with_diagnostics(
        self,
        request: RetrievalRequest,
    ) -> tuple[RetrievalResponse, dict[str, Any]]:
        """
        Retrieve normally while exposing intermediate ranking details.

        This method is intended for development and evaluation.
        """

        (
            semantic_results,
            keyword_results,
            fused_results,
            final_results,
        ) = await self._retrieve_candidates(request)

        response = self._build_response(
            query=request.query.strip(),
            results=final_results,
        )

        
        def describe_candidates(
            candidates: list[dict[str, Any]],
            score_key: str,
        ) -> list[dict[str, Any]]:
            described = []

            for rank, candidate in enumerate(candidates, start=1):
                described.append({
                    "rank": rank,
                    "chunk_id": candidate.get("chunk_id"),
                    "document_id": candidate.get("document_id"),
                    "document_version_id": candidate.get(
                        "document_version_id"
                    ),
                    "chunk_index": candidate.get("chunk_index"),
                    "document_title": candidate.get("document_title"),
                    "source_url": candidate.get("source_url"),
                    "score": candidate.get(score_key),
                    "content_preview": candidate.get(
                        "content", ""
                    )[:500],
                })

            return described

        diagnostics = {
            "query": request.query.strip(),
            "retrieval_mode": request.retrieval_mode,
            "requested_top_k": request.top_k,
            "semantic_candidates": describe_candidates(
                semantic_results,
                "similarity_score",
            ),
            "keyword_candidates": describe_candidates(
                keyword_results,
                "keyword_score",
            ),
            
            "fused_candidates": [
                {
                    "rank": rank,
                    "chunk_id": candidate.get("chunk_id"),
                    "document_title": candidate.get("document_title"),
                    "source_url": candidate.get("source_url"),
                    "rrf_score": candidate.get("rrf_score"),
                    "semantic_rank": candidate.get(
                        "retrieval_ranks", {}
                    ).get(0),
                    "keyword_rank": candidate.get(
                        "retrieval_ranks", {}
                    ).get(1),
                    "content_preview": candidate.get(
                        "content", ""
                    )[:500],
                }
                for rank, candidate in enumerate(
                    fused_results,
                    start=1,
                )
            ],
            "final_result_chunk_ids": [
                candidate.get("chunk_id")
                for candidate in final_results
            ],
            "metadata_filters": (
                request.metadata_filters.model_dump()
                if request.metadata_filters is not None
                else None
            ),
        }

        return response, diagnostics
