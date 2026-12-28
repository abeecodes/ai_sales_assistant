
from typing import Any, Literal, Protocol

from sales_assistant.modules.evaluation.metrics import (
    calculate_retrieval_metrics,
)
from sales_assistant.modules.evaluation.schemas import (
    ChunkRelevance,
    EvaluationCase,
    EvaluationResult,
    FactAssessment,
)
from sales_assistant.modules.retrieval.schemas import (
    AssembledContext,
    RetrievalRequest,
)

RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class RetrievalPipelineProtocol(Protocol):

    async def run(
        self,
        request: RetrievalRequest,
    ) -> AssembledContext:
        ...


class FactAssessorProtocol(Protocol):

    async def assess_fact(
        self,
        question: str,
        required_fact: str,
        chunks: list[dict[str, Any]],
    ) -> FactAssessment:
        ...

    async def assess_chunk_relevance(
        self,
        question: str,
        chunks: list[dict[str, Any]],
    ) -> list[ChunkRelevance]:
        ...

class RAGEvaluator:

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipelineProtocol,
        keyword_threshold: float = 0.8,
        source_threshold: float = 0.5,
        retrieval_mode: RetrievalMode = "hybrid",
        fact_assessor: FactAssessorProtocol | None = None,
        fact_coverage_threshold: float = 0.8,
    ) -> None:

        if retrieval_mode not in ("semantic", "keyword", "hybrid"):
            raise ValueError(
                "retrieval_mode must be semantic, keyword, or hybrid."
            )

        self.retrieval_pipeline = retrieval_pipeline
        self.keyword_threshold = keyword_threshold
        self.source_threshold = source_threshold
        self.retrieval_mode = retrieval_mode

        self.fact_assessor = fact_assessor
        self.fact_coverage_threshold = fact_coverage_threshold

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

        print("\n========== RETRIEVAL BUILD REPORT ==========")
        print(f"Case: {case.id}")

        retrieval = diagnostics.get("retrieval", {})

        print("\nRetrieval:")
        print(f"  Mode: {retrieval.get('retrieval_mode', 'unknown')}")
        print(
            "  Requested top_k: "
            f"{retrieval.get('requested_top_k', 'unknown')}"
        )
        print(
            "  Returned chunks: "
            f"{retrieval.get('returned_chunks', 'unknown')}"
        )

        # --------------------------------------------------
        # Retrieved candidates
        # --------------------------------------------------

        print("\n========== RETRIEVED CANDIDATES ==========")

        candidates = retrieval.get("candidate_details", [])

        if not candidates:
            print("No candidate details available.")

        for candidate in candidates:

            print(f"\nRank: {candidate.get('rank')}")
            print(f"Title: {candidate.get('document_title')}")
            print(f"URL: {candidate.get('source_url')}")
            print(f"Chunk ID: {candidate.get('chunk_id')}")
            print(f"Chunk index: {candidate.get('chunk_index')}")
            print(
                "Similarity: "
                f"{candidate.get('similarity_score')}"
            )
            print(
                "Keyword score: "
                f"{candidate.get('keyword_score')}"
            )
            print(
                "Retrieval score: "
                f"{candidate.get('retrieval_score')}"
            )
            print(
                "Content length: "
                f"{candidate.get('content_characters')}"
            )
            print(
                "Preview: "
                f"{candidate.get('content_preview')}"
            )

        # --------------------------------------------------
        # Context selection summary
        # --------------------------------------------------

        print("\n========== CHUNK SELECTION ==========")

        for key in (
            "original_chunks",
            "unique_chunks",
            "duplicate_or_empty_chunks",
            "selected_chunks",
            "excluded_chunks",
        ):
            print(f"{key}: {diagnostics.get(key, 'unavailable')}")

        print("\nDocument coverage:")

        for key in (
            "original_documents",
            "unique_documents",
            "selected_documents",
        ):
            print(f"{key}: {diagnostics.get(key, 'unavailable')}")

        print("\nContext budget:")

        for key in (
            "context_blocks",
            "total_context_characters",
            "max_context_characters",
            "remaining_context_characters",
        ):
            print(f"{key}: {diagnostics.get(key, 'unavailable')}")

        # --------------------------------------------------
        # Individual chunk selection decisions
        # --------------------------------------------------

        print("\n========== SELECTION DECISIONS ==========")

        selection_diagnostics = diagnostics.get(
            "selection_diagnostics",
            [],
        )

        if not selection_diagnostics:
            print("No selection diagnostics available.")

        for item in selection_diagnostics:

            print(f"\nChunk ID: {item.get('chunk_id')}")
            print(f"Document: {item.get('document_title')}")
            print(f"URL: {item.get('source_url')}")
            print(f"Chunk index: {item.get('chunk_index')}")
            print(f"Selected: {item.get('selected')}")
            print(f"Reason: {item.get('reason')}")
            print(f"Selection stage: {item.get('stage')}")
            print(
                "Retrieval score: "
                f"{item.get('retrieval_score')}"
            )
            print(
                "Characters required: "
                f"{item.get('characters_required')}"
            )
            print(
                "Remaining budget: "
                f"{item.get('remaining_budget')}"
            )

            # These fields are optional. They appear only if
            # the context selector calculates query relevance.
            if "query_relevance_score" in item:
                print(
                    "Query relevance: "
                    f"{item.get('query_relevance_score')}"
                )

            if "matched_query_terms" in item:
                print(
                    "Matched query terms: "
                    f"{item.get('matched_query_terms')}"
                )

            if "unmatched_query_terms" in item:
                print(
                    "Unmatched query terms: "
                    f"{item.get('unmatched_query_terms')}"
                )

            if "matched_phrases" in item:
                print(
                    "Matched phrases: "
                    f"{item.get('matched_phrases')}"
                )

        # --------------------------------------------------
        # Per-document contribution
        # --------------------------------------------------

        print("\n========== DOCUMENT CONTRIBUTIONS ==========")

        document_contributions = diagnostics.get(
            "document_contributions",
            [],
        )

        if not document_contributions:
            print("No document contribution data available.")

        for document in document_contributions:

            print(f"\nDocument: {document.get('document_title')}")
            print(f"URL: {document.get('source_url')}")
            print(
                "Retrieved chunks: "
                f"{document.get('retrieved_chunks')}"
            )
            print(
                "Selected chunks: "
                f"{document.get('selected_chunks')}"
            )
            print(
                "Excluded chunks: "
                f"{document.get('excluded_chunks')}"
            )
            print(
                "Context characters: "
                f"{document.get('context_characters')}"
            )

        print("\n============================================\n")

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

            context, diagnostics = await diagnostic_runner(request)

            return context, diagnostics

        context = await self.retrieval_pipeline.run(request)

        return context, None

    @staticmethod
    def _normalize_url(url: str | None) -> str:
        """Normalize URLs for source-presence diagnostics."""
        return (url or "").strip().rstrip("/").casefold()

    @staticmethod
    def _contains(text: str, phrase: str) -> bool:
        """Use the same literal phrase check for transparent diagnostics."""
        return phrase.casefold() in text.casefold()

    @classmethod
    def _build_case_diagnostics(
        cls,
        case: EvaluationCase,
        context: AssembledContext,
        pipeline_diagnostics: dict[str, Any] | None,
        matched_keywords: list[str],
        missing_keywords: list[str],
        matched_sources: list[str],
        missing_sources: list[str],
    ) -> dict[str, Any]:
        """
        Explain whether each expected item was present in retrieved candidates
        and whether it survived context selection.

        Candidate previews may be truncated by the retrieval pipeline. The
        `candidate_text_is_partial` field makes that limitation explicit.
        """
        pipeline_data = pipeline_diagnostics or {}
        retrieval = pipeline_data.get("retrieval", {})
        candidates = retrieval.get("candidate_details", [])
        blocks = context.blocks

        keyword_diagnostics = []
        for keyword in case.expected_keywords:
            candidate_hits = []
            for candidate in candidates:
                candidate_text = (
                    candidate.get("content")
                    or candidate.get("content_preview")
                    or ""
                )
                if cls._contains(candidate_text, keyword):
                    candidate_hits.append({
                        "rank": candidate.get("rank"),
                        "document_title": candidate.get("document_title"),
                        "source_url": candidate.get("source_url"),
                        "chunk_id": candidate.get("chunk_id"),
                        "chunk_index": candidate.get("chunk_index"),
                        "candidate_text_is_partial": (
                            "content" not in candidate
                            and bool(candidate.get("content_preview"))
                        ),
                    })

            selected_hits = []
            for block_index, block in enumerate(blocks, start=1):
                if cls._contains(block.content, keyword):
                    selected_hits.append({
                        "block_index": block_index,
                        "document_title": block.document_title,
                        "source_url": block.source_url,
                    })

            keyword_diagnostics.append({
                "keyword": keyword,
                "matched_in_final_context": keyword in matched_keywords,
                "matched_in_retrieved_candidate_text": bool(candidate_hits),
                "retrieved_candidate_hits": candidate_hits,
                "selected_context_hits": selected_hits,
                "likely_lost_during_context_selection": (
                    bool(candidate_hits)
                    and not selected_hits
                ),
            })

        candidate_urls = {
            cls._normalize_url(candidate.get("source_url"))
            for candidate in candidates
            if candidate.get("source_url")
        }
        selected_urls = {
            cls._normalize_url(block.source_url)
            for block in blocks
            if block.source_url
        }

        source_diagnostics = []
        for source_url in case.expected_source_urls:
            normalized = cls._normalize_url(source_url)
            source_diagnostics.append({
                "expected_source_url": source_url,
                "present_in_retrieved_candidates": normalized in candidate_urls,
                "present_in_final_context": normalized in selected_urls,
                "retrieved_but_not_selected": (
                    normalized in candidate_urls
                    and normalized not in selected_urls
                ),
            })

        return {
            "diagnostic_version": "1.0",
            "retrieval_stage": {
                "candidate_count": len(candidates),
                "candidate_source_urls": sorted(candidate_urls),
                "expected_sources_found": sum(
                    item["present_in_retrieved_candidates"]
                    for item in source_diagnostics
                ),
            },
            "context_stage": {
                "selected_block_count": len(blocks),
                "selected_source_urls": sorted(selected_urls),
                "expected_sources_found": sum(
                    item["present_in_final_context"]
                    for item in source_diagnostics
                ),
            },
            "keyword_trace": keyword_diagnostics,
            "source_trace": source_diagnostics,
            "evaluation": {
                "matched_keywords": matched_keywords,
                "missing_keywords": missing_keywords,
                "matched_sources": matched_sources,
                "missing_sources": missing_sources,
            },
        }

    async def _evaluate_facts(
        self,
        case: EvaluationCase,
        context: AssembledContext,
    ) -> tuple[list[FactAssessment], list[ChunkRelevance]]:

        if self.fact_assessor is None:
            raise RuntimeError(
                "Fact assessor is required for fact-centric evaluation."
            )

        chunks = []

        for block in context.blocks:
            for index, chunk_id in enumerate(block.chunk_ids):
                chunks.append({
                    "chunk_id": str(chunk_id),
                    "source_url": block.source_url,
                    "document_title": block.document_title,
                    "content": block.content,
                })

        assessments = []

        for fact in case.required_facts:
            assessment = await self.fact_assessor.assess_fact(
                question=case.question,
                required_fact=fact.description,
                chunks=chunks,
            )

            if assessment.fact_id != fact.id:
                raise ValueError(
                    f"Fact assessor returned incorrect ID for {fact.id}"
                )

            assessments.append(assessment)

        relevance = await self.fact_assessor.assess_chunk_relevance(
            question=case.question,
            chunks=chunks,
        )

        return assessments, relevance

    async def evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationResult:

        request = RetrievalRequest(
            query=case.question,
            top_k=10,
            min_similarity=0,
            retrieval_mode=self.retrieval_mode,
        )

        context, pipeline_diagnostics = await self._run_pipeline(
            request
        )

        if pipeline_diagnostics is not None:

            self._print_build_diagnostics(
                case=case,
                diagnostics=pipeline_diagnostics,
            )

        retrieved_source_urls = [
            block.source_url
            for block in context.blocks
        ]

        
        # --------------------------------------------------
        # Legacy metrics: retain for diagnostics only
        # --------------------------------------------------

        (
            legacy_metrics,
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

        # --------------------------------------------------
        # New fact-centric evaluation
        # --------------------------------------------------

        fact_assessments, chunk_relevance = await self._evaluate_facts(
            case=case,
            context=context,
        )

        from sales_assistant.modules.evaluation.metrics import (
            calculate_chunk_relevance,
            calculate_fact_coverage,
            validate_source_domains,
        )

        (
            fact_coverage,
            weighted_fact_coverage,
            critical_fact_coverage,
        ) = calculate_fact_coverage(
            required_facts=case.required_facts,
            assessments=fact_assessments,
        )

        relevance_scores = [
            item.relevance
            for item in chunk_relevance
        ]

        relevant, irrelevant, chunk_precision = (
            calculate_chunk_relevance(relevance_scores)
        )

        source_constraints_satisfied = validate_source_domains(
            source_urls=retrieved_source_urls,
            allowed_domains=case.source_constraints.allowed_domains,
        )

        missing_facts = [
            fact.id
            for fact in case.required_facts
            if not next(
                (
                    assessment.supported
                    for assessment in fact_assessments
                    if assessment.fact_id == fact.id
                ),
                False,
            )
        ]

        # --------------------------------------------------
        # New pass/fail criteria
        # --------------------------------------------------

        passed = (
            bool(case.required_facts)
            and weighted_fact_coverage >= self.fact_coverage_threshold
            and critical_fact_coverage >= 1.0
            and source_constraints_satisfied
        )

        # --------------------------------------------------
        # Combined metrics
        # --------------------------------------------------

        from sales_assistant.modules.evaluation.schemas import RetrievalMetrics
        case_trace = self._build_case_diagnostics(
                        case=case,
                        context=context,
                        pipeline_diagnostics=pipeline_diagnostics,
                        matched_keywords=matched_keywords,
                        missing_keywords=missing_keywords,
                        matched_sources=matched_sources,
                        missing_sources=missing_sources,
        )
        metrics = RetrievalMetrics(
            total_expected_keywords=legacy_metrics.total_expected_keywords,
            matched_keywords=legacy_metrics.matched_keywords,
            keyword_coverage=legacy_metrics.keyword_coverage,

            expected_sources=legacy_metrics.expected_sources,
            retrieved_sources=legacy_metrics.retrieved_sources,
            source_coverage=legacy_metrics.source_coverage,

            retrieved_chunks=context.total_chunks,
            context_blocks=context.total_blocks,

            recall_at_5=None,
            recall_at_10=None,
            mrr=None,
            ndcg_at_5=None,

            total_required_facts=len(case.required_facts),
            supported_facts=sum(
                item.supported for item in fact_assessments
            ),

            fact_coverage=fact_coverage,
            weighted_fact_coverage=weighted_fact_coverage,
            critical_fact_coverage=critical_fact_coverage,

            relevant_chunks=relevant,
            irrelevant_chunks=irrelevant,
            source_constraints_satisfied=source_constraints_satisfied,
        )


        saved_diagnostics: dict[str, Any] = {
            "diagnostic_version": "1.0",
            "request": {
                "query": case.question,
                "top_k": request.top_k,
                "min_similarity": request.min_similarity,
                "retrieval_mode": request.retrieval_mode,
            },
            "retrieval_mode": self.retrieval_mode,
            "keyword_threshold": self.keyword_threshold,
            "source_threshold": self.source_threshold,
            "stage_trace": case_trace,
            "pipeline_diagnostics": pipeline_diagnostics or {},
            "final_context": {
                "total_chunks": context.total_chunks,
                "total_blocks": context.total_blocks,
                "context_characters": len(context.context_text),
                "context_text": context.context_text,
                "blocks": [
                    {
                        "document_id": str(block.document_id),
                        "document_version_id": str(
                            block.document_version_id
                        ),
                        "document_title": block.document_title,
                        "source_url": block.source_url,
                        "chunk_ids": [
                            str(chunk_id)
                            for chunk_id in block.chunk_ids
                        ],
                        "chunk_indices": block.chunk_indices,
                        "content": block.content,
                    }
                    for block in context.blocks
                ],
            },
            "evaluation": {
                "passed": passed,
                "matched_keywords": matched_keywords,
                "missing_keywords": missing_keywords,
                "matched_sources": matched_sources,
                "missing_sources": missing_sources,
                "keyword_coverage": metrics.keyword_coverage,
                "source_coverage": metrics.source_coverage,
                "fact_coverage": fact_coverage,
                "weighted_fact_coverage": weighted_fact_coverage,
                "critical_fact_coverage": critical_fact_coverage,
                "missing_facts": missing_facts,
                "source_constraints_satisfied": source_constraints_satisfied,
                "fact_assessments": [
                    item.model_dump()
                    for item in fact_assessments
                ],
                "chunk_relevance": [
                    item.model_dump()
                    for item in chunk_relevance
                ],
            },
        }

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

            fact_assessments=fact_assessments,
            missing_facts=missing_facts,
            chunk_relevance=chunk_relevance,

            passed=passed,
            diagnostics=saved_diagnostics,
        )
