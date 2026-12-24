
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)

from sales_assistant.modules.retrieval.context_builder import (
    ContextBuilder,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    AssembledContext,
)

from sales_assistant.modules.retrieval.service import (
    RetrievalService,
)


class RetrievalPipeline:
    """
    Coordinates retrieval and context assembly.

    Flow:
    User query -> Retrieval -> Context assembly
    """

    def __init__(
        self,
        session: AsyncSession | None = None,
        embedding_provider: HuggingFaceEmbeddingProvider | None = None,
        context_builder: ContextBuilder | None = None,
        retrieval_service: RetrievalService | None = None,
    ) -> None:

        if retrieval_service is None and session is None:
            raise ValueError(
                "A database session is required when no "
                "retrieval service is provided."
            )

        self.retrieval_service = retrieval_service or RetrievalService(
            session=session,
            embedding_provider=embedding_provider,
        )

        self.context_builder = context_builder or ContextBuilder()

    async def run(
        self,
        request: RetrievalRequest,
    ) -> AssembledContext:

        retrieval_response = await self.retrieval_service.retrieve(
            request
        )

        return self.context_builder.build(
            query=retrieval_response.query,
            chunks=retrieval_response.results,
        )

    
    @staticmethod
    def _serialize_retrieved_chunk(
        chunk: Any,
        rank: int,
    ) -> dict[str, Any]:
        """Extract diagnostic information from a retrieved chunk."""

        return {
            "rank": rank,
            "chunk_id": str(chunk.chunk_id),
            "document_id": str(chunk.document_id),
            "document_title": chunk.document_title,
            "source_url": chunk.source_url,
            "chunk_index": chunk.chunk_index,
            "document_version_id": str(chunk.document_version_id),
            "version_number": chunk.version_number,
            "similarity_score": chunk.similarity_score,
            "keyword_score": chunk.keyword_score,
            "retrieval_score": chunk.retrieval_score,
            "content_characters": len(chunk.content),
            "content_preview": chunk.content[:500],
        }


    async def run_with_diagnostics(
        self,
        request: RetrievalRequest,
    ) -> tuple[AssembledContext, dict[str, Any]]:

        # Retrieve candidates and intermediate ranking diagnostics.
        retrieval_response, retrieval_diagnostics = (
            await self.retrieval_service.retrieve_with_diagnostics(
                request
            )
        )

        # Build context and collect selection diagnostics.
        context, context_diagnostics = (
            self.context_builder.build_with_diagnostics(
                query=retrieval_response.query,
                chunks=retrieval_response.results,
            )
        )

        # Preserve compatibility with the evaluator's existing
        # candidate-details reporting.
        retrieval_diagnostics["returned_chunks"] = (
            retrieval_response.total_results
        )

        retrieval_diagnostics["candidate_details"] = [
            self._serialize_retrieved_chunk(
                chunk=chunk,
                rank=index,
            )
            for index, chunk in enumerate(
                retrieval_response.results,
                start=1,
            )
        ]

        # Keep context diagnostics at the top level because
        # RAGEvaluator expects original_chunks, selected_chunks, etc.
        diagnostics = {
            **context_diagnostics,
            "retrieval": retrieval_diagnostics,
        }

        return context, diagnostics