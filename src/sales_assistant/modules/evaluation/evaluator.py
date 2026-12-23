
from typing import Any, Literal, Protocol

from sales_assistant.modules.evaluation.schemas import (
    EvaluationCase,
    EvaluationResult,
)

from sales_assistant.modules.evaluation.metrics import (
    calculate_retrieval_metrics,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
    AssembledContext,
)

import inspect

RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class RetrievalPipelineProtocol(Protocol):

    async def run(
        self,
        request: RetrievalRequest,
    ) -> AssembledContext:
        ...


class RAGEvaluator:

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipelineProtocol,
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
    def _print_context_diagnostics(
        case: EvaluationCase,
        context: AssembledContext,
    ) -> None:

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

    @staticmethod
    def _print_build_diagnostics(
        case: EvaluationCase,
        diagnostics: dict[str, Any],
    ) -> None:

        print("\n========== CONTEXT BUILD REPORT ==========")
        print(f"Case: {case.id}")

        retrieval = diagnostics.get("retrieval", {})

        print("\nRetrieval:")
        print(
            f"  Mode: {retrieval.get('retrieval_mode', 'unknown')}"
        )
        print(
            f"  Requested top_k: {retrieval.get('requested_top_k', 'unknown')}"
        )
        print(
            f"  Returned chunks: {retrieval.get('returned_chunks', 'unknown')}"
        )

        print("\nRetrieved candidates:")

        candidates = retrieval.get("candidate_details", [])

        if not candidates:
            print("  No candidate details available.")

        for candidate in candidates:
            print(
                f"\n  Rank: {candidate['rank']}"
            )
            print(
                f"  Title: {candidate['document_title']}"
            )
            print(
                f"  URL: {candidate['source_url']}"
            )
            print(
                f"  Chunk ID: {candidate['chunk_id']}"
            )
            print(
                f"  Chunk index: {candidate['chunk_index']}"
            )
            print(
                f"  Similarity: {candidate['similarity_score']}"
            )
            print(
                f"  Keyword score: {candidate['keyword_score']}"
            )
            print(
                f"  Retrieval score: {candidate['retrieval_score']}"
            )
            print(
                f"  Content length: {candidate['content_characters']}"
            )
            print(
                f"  Preview: {candidate['content_preview']}"
            )

        print("\nChunk selection:")
        print(f"  Original chunks: {diagnostics['original_chunks']}")
        print(f"  Unique chunks: {diagnostics['unique_chunks']}")
        print(
            "  Duplicate/empty chunks: "
            f"{diagnostics['duplicate_or_empty_chunks']}"
        )
        print(f"  Selected chunks: {diagnostics['selected_chunks']}")
        print(f"  Excluded chunks: {diagnostics['excluded_chunks']}")

        print("\nDocument coverage:")
        print(f"  Original documents: {diagnostics['original_documents']}")
        print(f"  Unique documents: {diagnostics['unique_documents']}")
        print(f"  Selected documents: {diagnostics['selected_documents']}")

        print("\nContext:")
        print(f"  Context blocks: {diagnostics['context_blocks']}")
        print(
            "  Context characters: "
            f"{diagnostics['total_context_characters']}"
        )
        print(
            "  Character budget: "
            f"{diagnostics['max_context_characters']}"
        )

        print("\nDocument contributions:")

        for document in diagnostics["document_contributions"]:
            print(
                f"\n  Document: {document['document_title']}"
            )
            print(f"  URL: {document['source_url']}")
            print(
                f"  Retrieved chunks: {document['retrieved_chunks']}"
            )
            print(
                f"  Selected chunks: {document['selected_chunks']}"
            )
            print(
                f"  Excluded chunks: {document['excluded_chunks']}"
            )
            print(
                f"  Context characters: {document['context_characters']}"
            )

        print("\n==========================================\n")

    async def _run_pipeline(
        self,
        request: RetrievalRequest,
    ) -> tuple[AssembledContext, dict[str, Any] | None]:

        diagnostic_runner = getattr(
            self.retrieval_pipeline,
            "run_with_diagnostics",
            None,
        )

        if callable(diagnostic_runner):
            return await diagnostic_runner(request)

        context = await self.retrieval_pipeline.run(request)

        return context, None

    async def evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationResult:

        context, diagnostics = await self._run_pipeline(
            RetrievalRequest(
                query=case.question,
                top_k=10,
                min_similarity=0,
                retrieval_mode=self.retrieval_mode,
            )
        )

        if diagnostics is not None:
            self._print_build_diagnostics(
                case=case,
                diagnostics=diagnostics,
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
            retrieval_mode=self.retrieval_mode,
            metrics=metrics,
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            matched_sources=matched_sources,
            missing_sources=missing_sources,
            passed=passed,
        )
