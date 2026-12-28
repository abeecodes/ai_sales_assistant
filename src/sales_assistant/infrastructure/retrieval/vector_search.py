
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
from sales_assistant.infrastructure.retrieval.metadata_filters import (
    build_metadata_conditions,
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
        metadata_filters=None,
    ) -> list[dict]:

        if len(query_embedding) != 384:
            raise ValueError(
                f"Expected 384-dimensional query embedding, "
                f"received {len(query_embedding)}."
            )

        if not all(
            isinstance(value, (int, float))
            and __import__("math").isfinite(value)
            for value in query_embedding
        ):
            raise ValueError("Query embedding contains invalid values.")

        distance = DocumentChunk.embedding.cosine_distance(
            query_embedding
        )

        similarity = (1.0 - distance).label("similarity_score")

        statement = (
            select(
                DocumentChunk.id.label("chunk_id"),
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.token_count,
                DocumentChunk.chunk_metadata.label("metadata"),
                Document.id.label("document_id"),
                Document.title.label("document_title"),
                WebsitePage.url.label("source_url"),
                DocumentVersion.id.label("document_version_id"),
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
                DocumentChunkSet.document_version_id
                == Document.indexed_version_id,
                Document.indexed_version_id == DocumentVersion.id,
                Document.is_active.is_(True),
                WebsiteSource.is_active.is_(True),
                similarity >= min_similarity,
                *build_metadata_conditions(metadata_filters),
            )
            .order_by(distance.asc())
            .limit(top_k)
        )

        result = await self.session.execute(statement)

        rows = result.mappings().all()

        return [
            {
                **dict(row),
                "similarity_score": float(row["similarity_score"]),
            }
            for row in rows
        ]
