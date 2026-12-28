
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from sales_assistant.modules.evaluation.evaluator import RAGEvaluator
from sales_assistant.modules.evaluation.metrics import (
    validate_source_domains,
)
from sales_assistant.modules.evaluation.schemas import (
    ChunkRelevance,
    EvaluationCase,
    FactAssessment,
    RequiredFact,
)
from sales_assistant.modules.retrieval.schemas import (
    AssembledContext,
    ContextBlock,
)


class MockFactAssessor:
    """
    Evidence-sensitive mock assessor.

    It checks whether the retrieved chunks contain evidence
    for each required fact instead of automatically returning True.
    """

    def __init__(self, evidence_terms):
        self.evidence_terms = evidence_terms

    async def assess_fact(
        self,
        question,
        required_fact,
        chunks,
    ):
        fact_id = next(
            fact_id
            for fact_id, description in self.evidence_terms.items()
            if description["description"] == required_fact
        )

        terms = self.evidence_terms[fact_id]["terms"]

        supporting_chunks = []

        for chunk in chunks:
            content = chunk["content"].casefold()

            if any(term.casefold() in content for term in terms):
                supporting_chunks.append(chunk["chunk_id"])

        return FactAssessment(
            fact_id=fact_id,
            supported=bool(supporting_chunks),
            supporting_chunk_ids=supporting_chunks,
            supporting_source_urls=[
                chunk["source_url"]
                for chunk in chunks
                if chunk["chunk_id"] in supporting_chunks
            ],
            explanation=(
                "Supporting evidence found."
                if supporting_chunks
                else "No supporting evidence found."
            ),
        )

    async def assess_chunk_relevance(self, question, chunks):
        results = []

        for chunk in chunks:
            content = chunk["content"].casefold()

            # Simple deterministic mock relevance check.
            relevant = any(
                term in content
                for term in [
                    "passport",
                    "shareholder",
                    "memorandum",
                    "moa",
                    "company",
                    "business",
                ]
            )

            results.append(
                ChunkRelevance(
                    chunk_id=chunk["chunk_id"],
                    relevance=3 if relevant else 0,
                    explanation=(
                        "Relevant to the question."
                        if relevant
                        else "Not relevant to the question."
                    ),
                )
            )

        return results


@pytest.fixture
def required_facts():
    return [
        RequiredFact(
            id="F001",
            description="Passport copies are required.",
            importance="high",
        ),
        RequiredFact(
            id="F002",
            description="MOA documentation is required.",
            importance="medium",
        ),
    ]


@pytest.fixture
def evidence_terms():
    return {
        "F001": {
            "description": "Passport copies are required.",
            "terms": ["passport copy", "passport copies"],
        },
        "F002": {
            "description": "MOA documentation is required.",
            "terms": ["memorandum of association", "moa"],
        },
    }


def create_context(contents):
    blocks = []

    for content in contents:
        chunk_id = uuid4()

        blocks.append(
            ContextBlock(
                document_id=uuid4(),
                document_version_id=uuid4(),
                document_title="Company Formation Guide",
                source_url=(
                    "https://www.inzone.ae/company-formation/"
                ),
                chunk_ids=[chunk_id],
                chunk_indices=[0],
                content=content,
                similarity_score=0.9,
                retrieval_score=0.8,
            )
        )

    return AssembledContext(
        query="What documents are required?",
        total_chunks=len(blocks),
        total_blocks=len(blocks),
        context_text="\n\n".join(
            block.content for block in blocks
        ),
        blocks=blocks,
    )


def create_evaluator(context, evidence_terms):
    pipeline = SimpleNamespace(
        run=AsyncMock(return_value=context)
    )

    return RAGEvaluator(
        retrieval_pipeline=pipeline,
        fact_assessor=MockFactAssessor(evidence_terms),
        fact_coverage_threshold=0.8,
    )


@pytest.mark.asyncio
async def test_evaluator_passes_when_all_facts_are_supported(
    required_facts,
    evidence_terms,
):
    context = create_context([
        "Passport copies are required for each shareholder.",
        "The Memorandum of Association (MOA) must be prepared.",
    ])

    evaluator = create_evaluator(context, evidence_terms)

    case = EvaluationCase(
        id="RAG001",
        category="mainland_setup",
        question="What documents are required?",
        required_facts=required_facts,
    )

    result = await evaluator.evaluate_case(case)

    assert result.passed is True

    assert result.metrics.fact_coverage == 1.0
    assert result.metrics.weighted_fact_coverage == 1.0
    assert result.metrics.critical_fact_coverage == 1.0

    assert result.missing_facts == []

    assert all(
        assessment.supported
        for assessment in result.fact_assessments
    )


@pytest.mark.asyncio
async def test_evaluator_fails_when_required_fact_is_missing(
    required_facts,
    evidence_terms,
):
    # Passport evidence exists, but there is no MOA evidence.
    context = create_context([
        "Passport copies are required for each shareholder.",
    ])

    evaluator = create_evaluator(context, evidence_terms)

    case = EvaluationCase(
        id="RAG002",
        category="mainland_setup",
        question="What documents are required?",
        required_facts=required_facts,
    )

    result = await evaluator.evaluate_case(case)

    assert result.passed is False

    assert result.metrics.fact_coverage == 0.5
    assert result.metrics.weighted_fact_coverage == 0.6
    assert result.metrics.critical_fact_coverage == 1.0

    assert "F002" in result.missing_facts

    assessments = {
        item.fact_id: item.supported
        for item in result.fact_assessments
    }

    assert assessments["F001"] is True
    assert assessments["F002"] is False


def test_alternative_valid_source_is_accepted():

    assert validate_source_domains(
        source_urls=[
            "https://www.inzone.ae/blog/company-registration/"
        ],
        allowed_domains=["inzone.ae"],
    )

    assert validate_source_domains(
        source_urls=[
            "https://www.inzone.ae/best-business-setup-consultants/"
        ],
        allowed_domains=["inzone.ae"],
    )


def test_invalid_source_domain_is_rejected():

    assert not validate_source_domains(
        source_urls=[
            "https://unrelated-example.com/company-formation/"
        ],
        allowed_domains=["inzone.ae"],
    )
