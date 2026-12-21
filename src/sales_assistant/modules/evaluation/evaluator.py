
from sales_assistant.modules.evaluation.schemas import (
    EvaluationCase,
    EvaluationResult,
)
from sales_assistant.modules.evaluation.metrics import (
    calculate_retrieval_metrics,
)
from sales_assistant.modules.retrieval.pipeline import RetrievalPipeline
from sales_assistant.modules.retrieval.schemas import RetrievalRequest


class RAGEvaluator:
    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        keyword_threshold: float = 0.8,
        source_threshold: float = 0.5,
    ) -> None:

        self.retrieval_pipeline = retrieval_pipeline
        self.keyword_threshold = keyword_threshold
        self.source_threshold = source_threshold

    async def evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationResult:

        context = await self.retrieval_pipeline.run(
            RetrievalRequest(
                query=case.question,
                top_k=10,
                min_similarity=0,
            )
        )

        retrieved_source_urls = [
            block.source_url
            for block in context.blocks
        ]

        (
            metrics,
            matched_keywords,
            missing_keywords,
            matched_sources,
            missing_sources,
        ) = calculate_retrieval_metrics(
            expected_keywords=case.expected_keywords,
            retrieved_text=context.context_text,
            expected_source_urls=case.expected_source_urls,
            retrieved_source_urls=retrieved_source_urls,
            retrieved_chunks=context.total_chunks,
            context_blocks=context.total_blocks,
        )

        passed = (
            metrics.keyword_coverage >= self.keyword_threshold
            and metrics.source_coverage >= self.source_threshold
        )

        return EvaluationResult(
            case_id=case.id,
            category=case.category,
            question=case.question,
            metrics=metrics,
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            matched_sources=matched_sources,
            missing_sources=missing_sources,
            passed=passed,
        )
