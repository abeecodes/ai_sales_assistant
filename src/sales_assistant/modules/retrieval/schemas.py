
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class MetadataFilters(BaseModel):
    """
    Optional business metadata filters.

    Values within a field use OR logic.
    Different fields use AND logic.
    """

    jurisdiction: list[
        Literal["mainland", "free_zone", "offshore"]
    ] = Field(default_factory=list)

    business_activity: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    license_type: list[
        Literal[
            "commercial",
            "professional",
            "industrial",
            "tourism",
            "freelance",
        ]
    ] = Field(default_factory=list)

    topic: list[
        Literal[
            "business_setup",
            "licensing",
            "jurisdiction_comparison",
            "cost_and_fees",
            "document_requirements",
            "visa_and_immigration",
            "business_activity",
            "setup_process",
            "government_approvals",
            "taxation",
            "banking",
        ]
    ] = Field(default_factory=list)

    content_type: list[
        Literal[
            "service",
            "guide",
            "faq",
            "regulation",
            "blog",
            "other",
        ]
    ] = Field(default_factory=list)

class RetrievalRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's question or search query",
    )
    
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of chunks to retrieve",
    )

    min_similarity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity score",
    )
    retrieval_mode: Literal["semantic", "keyword", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy to use",
    )
    metadata_filters: MetadataFilters | None = Field(
        default=None,
        description="Optional business metadata filters",
    )


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: UUID
    chunk_index: int
    content: str
    token_count: int | None = None
    metadata: dict = Field(default_factory=dict)

    document_id: UUID
    document_title: str | None = None
    source_url: str

    document_version_id: UUID
    version_number: int

    # Original semantic similarity. None for keyword-only results.
    similarity_score: float | None = None

    # Original PostgreSQL full-text relevance score.
    keyword_score: float | None = None

    # Combined RRF score used to rank hybrid retrieval results.
    retrieval_score: float | None = None


class RetrievalResponse(BaseModel):
    query: str
    total_results: int
    results: list[RetrievedChunk]


class ContextBlock(BaseModel):
    document_id: UUID
    document_version_id: UUID
    document_title: str | None = None
    source_url: str

    chunk_ids: list[UUID]
    chunk_indices: list[int]

    content: str

    similarity_score: float | None = None
    retrieval_score: float | None = None


class AssembledContext(BaseModel):
    query: str
    total_chunks: int
    total_blocks: int
    context_text: str
    blocks: list[ContextBlock]
