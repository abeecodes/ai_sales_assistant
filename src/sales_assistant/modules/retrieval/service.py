import asyncio

from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)

from sales_assistant.infrastructure.retrieval.vector_search import (
    VectorSearchRepository,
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
    ):
        self.session = session

        self.embedding_provider = (
            embedding_provider or HuggingFaceEmbeddingProvider()
        )

        self.repository = VectorSearchRepository(session)

    async def retrieve(
        self,
        request: RetrievalRequest,
    ) -> RetrievalResponse:

        query = request.query.strip()

        if not query:
            raise ValueError("Search query cannot be empty.")

        # Step 1: Convert the user's query into an embedding.
        query_embedding = await asyncio.to_thread(
            self.embedding_provider.embed_text,
            query,
        )

        # Step 2: Search the database using vector similarity.
        search_results = await self.repository.search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
        )

        # Step 3: Convert database results into response schemas.
        retrieved_chunks = [
            RetrievedChunk(**result)
            for result in search_results
        ]

        # Step 4: Return structured results.
        return RetrievalResponse(
            query=query,
            total_results=len(retrieved_chunks),
            results=retrieved_chunks,
        )