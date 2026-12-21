from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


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

    similarity_score: float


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
    similarity_score: float


class AssembledContext(BaseModel):
    query: str
    total_chunks: int
    total_blocks: int
    context_text: str
    blocks: list[ContextBlock]
