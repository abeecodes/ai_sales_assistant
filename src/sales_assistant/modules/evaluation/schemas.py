
from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class RequiredFact(BaseModel):
    id: str
    description: str
    importance: Literal["low", "medium", "high"] = "medium"


class SourceConstraints(BaseModel):
    allowed_domains: list[str] = Field(default_factory=list)
    exact_urls_required: bool = False


class EvaluationCase(BaseModel):
    id: str
    category: str
    question: str

    # New fact-centric evaluation.
    required_facts: list[RequiredFact] = Field(
        default_factory=list
    )
    source_constraints: SourceConstraints = Field(
        default_factory=SourceConstraints
    )

    # Legacy fields retained temporarily for migration.
    expected_keywords: list[str] = Field(default_factory=list)
    expected_source_urls: list[str] = Field(default_factory=list)


class EvaluationDataset(BaseModel):
    dataset_name: str
    version: str
    description: str
    cases: list[EvaluationCase]


class FactAssessment(BaseModel):
    fact_id: str
    supported: bool
    supporting_chunk_ids: list[str] = Field(
        default_factory=list
    )
    supporting_source_urls: list[str] = Field(
        default_factory=list
    )
    explanation: str = ""


class ChunkRelevance(BaseModel):
    chunk_id: str
    relevance: int = Field(ge=0, le=3)
    explanation: str = ""


class RetrievalMetrics(BaseModel):
    # Legacy diagnostic metrics.
    total_expected_keywords: int = 0
    matched_keywords: int = 0
    keyword_coverage: float = 0.0
    expected_sources: int = 0
    retrieved_sources: int = 0
    source_coverage: float = 0.0

    # Retrieval/context diagnostics.
    retrieved_chunks: int
    context_blocks: int

    # Legacy URL-based ranking metrics.
    # Nullable because exact URL relevance is no longer required.
    recall_at_5: float | None = None
    recall_at_10: float | None = None
    mrr: float | None = None
    ndcg_at_5: float | None = None

    # New fact-centric metrics.
    total_required_facts: int = 0
    supported_facts: int = 0
    fact_coverage: float = 0.0
    weighted_fact_coverage: float = 0.0
    critical_fact_coverage: float = 0.0

    # Relevance and provenance.
    relevant_chunks: int = 0
    irrelevant_chunks: int = 0
    source_constraints_satisfied: bool = True


class EvaluationResult(BaseModel):
    case_id: str
    category: str
    question: str
    retrieval_mode: RetrievalMode = "hybrid"

    metrics: RetrievalMetrics

    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)

    matched_sources: list[str] = Field(default_factory=list)
    missing_sources: list[str] = Field(default_factory=list)

    fact_assessments: list[FactAssessment] = Field(
        default_factory=list
    )
    missing_facts: list[str] = Field(default_factory=list)
    chunk_relevance: list[ChunkRelevance] = Field(
        default_factory=list
    )

    passed: bool
    diagnostics: dict[str, Any] = Field(default_factory=dict)
