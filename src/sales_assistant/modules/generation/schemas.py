from typing import Literal

from pydantic import BaseModel, Field, field_validator

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
)


class GenerationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)

    top_k: int = Field(default=5, ge=1, le=50)

    min_similarity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
    )

    retrieval_mode: Literal[
        "semantic",
        "keyword",
        "hybrid",
    ] = "hybrid"

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    max_tokens: int = Field(default=1024, ge=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty or whitespace only.")

        return value

    def to_retrieval_request(self) -> RetrievalRequest:
        return RetrievalRequest(
            query=self.query,
            top_k=self.top_k,
            min_similarity=self.min_similarity,
            retrieval_mode=self.retrieval_mode,
        )


class SourceReference(BaseModel):
    document_title: str | None = None
    source_url: str
    document_version_id: str
    chunk_indices: list[int] = Field(default_factory=list)


class GenerationResponse(BaseModel):
    query: str
    answer: str

    provider: str | None = None
    model: str | None = None

    sources: list[SourceReference] = Field(default_factory=list)

    retrieval_chunks: int = 0
    context_blocks: int = 0

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    finish_reason: str | None = None
