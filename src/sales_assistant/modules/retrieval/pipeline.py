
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
    Coordinates semantic retrieval and context assembly.

    Flow:
    User query -> Embedding -> Vector search -> Context assembly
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

        # Step 1: Retrieve relevant chunks.
        retrieval_response = await self.retrieval_service.retrieve(
            request
        )

        # Step 2: Assemble the retrieved chunks into context.
        assembled_context = self.context_builder.build(
            query=retrieval_response.query,
            chunks=retrieval_response.results,
        )

        return assembled_context
