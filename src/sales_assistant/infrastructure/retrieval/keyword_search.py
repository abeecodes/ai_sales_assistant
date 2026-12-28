
from sqlalchemy import func, literal_column, select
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


class KeywordSearchRepository:
    """
    Executes PostgreSQL full-text searches against document chunks.

    Only chunks belonging to active chunk sets and successfully
    indexed document versions are eligible for retrieval.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filters=None,
    ) -> list[dict]:

        query = query.strip()

        if not query:
            raise ValueError("Search query cannot be empty.")

        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50.")

        language = literal_column("'english'")

        search_vector = func.to_tsvector(
            language,
            DocumentChunk.content,
        )

        # Convert natural-language search syntax into a tsquery.
        search_query = func.websearch_to_tsquery(
            language,
            query,
        )

        keyword_score = func.ts_rank_cd(
            search_vector,
            search_query,
        ).label("keyword_score")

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
                keyword_score,
            )
            .join(
                DocumentChunkSet,
                DocumentChunk.chunk_set_id == DocumentChunkSet.id,
            )
            .join(
                DocumentVersion,
                DocumentChunkSet.document_version_id
                == DocumentVersion.id,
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
                DocumentChunkSet.is_active.is_(True),
                DocumentChunkSet.document_version_id
                == Document.indexed_version_id,
                Document.indexed_version_id == DocumentVersion.id,
                Document.is_active.is_(True),
                WebsiteSource.is_active.is_(True),
                search_vector.op("@@")(search_query),
                *build_metadata_conditions(metadata_filters),
            )
            .order_by(keyword_score.desc())
            .limit(top_k)
        )

        result = await self.session.execute(statement)
        rows = result.mappings().all()

        return [
            {
                **dict(row),
                "keyword_score": float(row["keyword_score"]),
            }
            for row in rows
        ]
