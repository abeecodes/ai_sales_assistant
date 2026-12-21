
from typing import Literal

from sales_assistant.modules.evaluation.schemas import (
    EvaluationCase,
    EvaluationResult,
)

from sales_assistant.modules.evaluation.metrics import (
    calculate_retrieval_metrics,
)

from sales_assistant.modules.retrieval.pipeline import (
    RetrievalPipeline,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
)


RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class RAGEvaluator:

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        keyword_threshold: float = 0.8,
        source_threshold: float = 0.5,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> None:

        if retrieval_mode not in ("semantic", "keyword", "hybrid"):
            raise ValueError(
                "retrieval_mode must be semantic, keyword, or hybrid."
            )

        self.retrieval_pipeline = retrieval_pipeline
        self.keyword_threshold = keyword_threshold
        self.source_threshold = source_threshold
        self.retrieval_mode = retrieval_mode

    @staticmethod
    def _print_context_diagnostics(case, context) -> None:

        print("\n========== CONTEXT DIAGNOSTICS ==========")
        print(f"Case: {case.id}")
        print(f"Context characters: {len(context.context_text)}")

        for keyword in case.expected_keywords:

            normalized_keyword = keyword.casefold()

            position = context.context_text.casefold().find(
                normalized_keyword
            )

            print(f"\nKeyword: {keyword}")
            print(f"Found: {position >= 0}")
            print(f"Position in context: {position}")

            if position >= 0:

                start = max(0, position - 100)

                end = min(
                    len(context.context_text),
                    position + len(keyword) + 100,
                )

                print(
                    "Matching text:",
                    repr(context.context_text[start:end]),
                )

            for index, block in enumerate(context.blocks, start=1):

                block_position = block.content.casefold().find(
                    normalized_keyword
                )

                if block_position >= 0:

                    print(f"Found in block: {index}")
                    print(f"Source: {block.source_url}")
                    print(f"Block position: {block_position}")

        print("\n========================================\n")

    async def evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationResult:

        context = await self.retrieval_pipeline.run(
            RetrievalRequest(
                query=case.question,
                top_k=10,
                min_similarity=0,
                retrieval_mode=self.retrieval_mode,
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

        print(f"\nRetrieval mode: {self.retrieval_mode}")

        self._print_context_diagnostics(case, context)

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
