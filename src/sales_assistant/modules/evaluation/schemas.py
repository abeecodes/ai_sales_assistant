from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class EvaluationCase(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_source_urls: list[str] = Field(default_factory=list)


class EvaluationDataset(BaseModel):
    dataset_name: str
    version: str
    description: str
    cases: list[EvaluationCase]


class RetrievalMetrics(BaseModel):
    total_expected_keywords: int
    matched_keywords: int
    keyword_coverage: float
    expected_sources: int
    retrieved_sources: int
    source_coverage: float
    retrieved_chunks: int
    context_blocks: int
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float


class EvaluationResult(BaseModel):
    case_id: str
    category: str
    question: str
    retrieval_mode: RetrievalMode = "hybrid"

    metrics: RetrievalMetrics
    matched_keywords: list[str]
    missing_keywords: list[str]
    matched_sources: list[str]
    missing_sources: list[str]
    passed: bool

    # Detailed retrieval and context-building diagnostics.
    diagnostics: dict[str, Any] = Field(default_factory=dict)