
from unittest.mock import AsyncMock

import pytest
from types import SimpleNamespace
from sales_assistant.modules.evaluation.evaluator import RAGEvaluator
from sales_assistant.modules.evaluation.metrics import (
    calculate_retrieval_metrics,
)
from sales_assistant.modules.evaluation.schemas import EvaluationCase
from sales_assistant.modules.retrieval.schemas import AssembledContext


def test_keyword_and_source_metrics():

    metrics, matched, missing, matched_sources, missing_sources = (
        calculate_retrieval_metrics(
            expected_keywords=["passport", "MOA", "business plan"],
            retrieved_text="Passport copies and MOA are required.",
            expected_source_urls=[
                "https://www.inzone.ae/",
                "https://www.inzone.ae/product/dubai-mainland-company-formation/"
            ],
            retrieved_source_urls=["https://www.inzone.ae/"],
            retrieved_chunks=3,
            context_blocks=1,
        )
    )

    assert metrics.keyword_coverage == pytest.approx(
        2 / 3,
        abs=0.0001,
    )
    assert metrics.source_coverage == 0.5
    assert matched == ["passport", "MOA"]
    assert missing == ["business plan"]
    assert len(matched_sources) == 1
    assert len(missing_sources) == 1


def test_empty_expected_keywords():

    metrics, *_ = calculate_retrieval_metrics(
        expected_keywords=[],
        retrieved_text="Some retrieved information",
        expected_source_urls=[],
        retrieved_source_urls=[],
        retrieved_chunks=1,
        context_blocks=1,
    )

    assert metrics.keyword_coverage == 1.0
    assert metrics.source_coverage == 1.0


@pytest.mark.asyncio
async def test_evaluator_passes_when_thresholds_are_met():

    context = AssembledContext(
        query="What documents are required?",
        total_chunks=2,
        total_blocks=1,
        context_text="Passport copies and MOA are required.",
        blocks=[],
    )

    pipeline = SimpleNamespace(
        run=AsyncMock(return_value=context)
    )

    evaluator = RAGEvaluator(
        retrieval_pipeline=pipeline,
        keyword_threshold=0.8,
        source_threshold=0.5,
    )

    case = EvaluationCase(
        id="RAG001",
        category="mainland_setup",
        question="What documents are required?",
        expected_keywords=["passport", "MOA"],
        expected_source_urls=[
            "https://www.inzone.ae/"
        ],
    )

    result = await evaluator.evaluate_case(case)

    assert result.passed is False
    assert result.metrics.keyword_coverage == 1.0
    assert result.metrics.source_coverage == 0.0
