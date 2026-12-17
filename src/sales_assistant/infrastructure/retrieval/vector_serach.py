
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
    DocumentChunkSet,
)
from sales_assistant.infrastructure.database.models.source import (
    Document,
    DocumentVersion,
    WebsitePage,
    WebsiteSource,
)


class VectorSearchRepository:
    """
    Executes semantic similarity searches against indexed document chunks.

    Only chunks belonging to active chunk sets and successfully indexed
    document versions are eligible for retrieval.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[dict]:

        if len(query_embedding) != 384:
            raise ValueError(
                f"Expected 384-dimensional query embedding, "
                f"received {len(query_embedding)}."
            )

        distance = DocumentChunk.embedding.cosine_distance(
            query_embedding
        )

        similarity = (1.0 - distance).label("similarity_score")

        statement = (
            select(
                DocumentChunk,
                Document.title.label("document_title"),
                WebsitePage.url.label("source_url"),
                DocumentVersion.version_number.label("version_number"),
                similarity,
            )
            .join(
                DocumentChunkSet,
                DocumentChunk.chunk_set_id == DocumentChunkSet.id,
            )
            .join(
                DocumentVersion,
                DocumentChunkSet.document_version_id == DocumentVersion.id,
            )
            .join(
                Document,
                DocumentVersion.document_id == Document.id,
            )
            .join(
                WebsitePage,
                Document.page_id == WebsitePage.id,
            )
            .join(
                WebsiteSource,
                WebsitePage.source_id == WebsiteSource.id,
            )
            .where(
                DocumentChunk.embedding.is_not(None),
                DocumentChunkSet.is_active.is_(True),
                DocumentChunkSet.document_version_id == Document.indexed_version_id,
                Document.indexed_version_id == DocumentVersion.id,
                Document.is_active.is_(True),
                WebsiteSource.is_active.is_(True),
                similarity >= min_similarity,
            )
            .order_by(distance.asc())
            .limit(top_k)
        )

        result = await self.session.execute(statement)

        rows = result.all()

        return [
            {
                "chunk_id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "token_count": chunk.token_count,
                "metadata": chunk.chunk_metadata,
                "document_id": chunk.chunk_set.document_version.document_id
                    if chunk.chunk_set and chunk.chunk_set.document_version
                    else None,
                "document_title": document_title,
                "source_url": source_url,
                "document_version_id": chunk.chunk_set.document_version_id,
                "version_number": version_number,
                "similarity_score": float(score),
            }
            for (
                chunk,
                document_title,
                source_url,
                version_number,
                score,
            ) in rows
        ]
