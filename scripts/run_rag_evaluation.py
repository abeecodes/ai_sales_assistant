
import asyncio
import json
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from sales_assistant.modules.evaluation.evaluator import (
    RAGEvaluator,
)

from sales_assistant.modules.evaluation.schemas import (
    EvaluationDataset,
    RetrievalMode,
)

from sales_assistant.modules.retrieval.pipeline import (
    RetrievalPipeline,
)

from sales_assistant.modules.retrieval.query_enhanced_pipeline import (
    QueryEnhancedRetrievalPipeline,
)


# Resolve paths from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_test_questions.json"
)

REPORT_DIRECTORY = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
)

REPORT_PATH = (
    REPORT_DIRECTORY
    / "rag_comparison_report.json"
)

KEYWORD_THRESHOLD = 0.8
SOURCE_THRESHOLD = 0.5

RETRIEVAL_MODES: list[RetrievalMode] = [
    "semantic",
    "keyword",
    "hybrid",
]


def load_dataset() -> EvaluationDataset:
    """Load and validate the RAG evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    dataset = EvaluationDataset.model_validate(raw_data)

    if not dataset.cases:
        raise ValueError(
            "Evaluation dataset contains no cases."
        )

    return dataset


def calculate_overall_metrics(
    results: list[Any],
) -> dict[str, Any]:
    """
    Calculate micro-averaged retrieval metrics.

    Coverage is total matched items divided by total expected items.
    """

    total_expected_keywords = sum(
        result.metrics.total_expected_keywords
        for result in results
    )

    total_matched_keywords = sum(
        result.metrics.matched_keywords
        for result in results
    )

    total_expected_sources = sum(
        result.metrics.expected_sources
        for result in results
    )

    total_matched_sources = sum(
        result.metrics.retrieved_sources
        for result in results
    )

    total_chunks = sum(
        result.metrics.retrieved_chunks
        for result in results
    )

    total_context_blocks = sum(
        result.metrics.context_blocks
        for result in results
    )

    keyword_coverage = (
        total_matched_keywords / total_expected_keywords
        if total_expected_keywords
        else 1.0
    )

    source_coverage = (
        total_matched_sources / total_expected_sources
        if total_expected_sources
        else 1.0
    )

    passed_cases = sum(
        1 for result in results if result.passed
    )

    total_cases = len(results)

    return {
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": total_cases - passed_cases,
        "pass_rate": round(
            passed_cases / total_cases,
            4,
        ) if total_cases else 0.0,
        "keyword_coverage": round(
            keyword_coverage,
            4,
        ),
        "source_coverage": round(
            source_coverage,
            4,
        ),
        "total_expected_keywords": total_expected_keywords,
        "matched_keywords": total_matched_keywords,
        "total_expected_sources": total_expected_sources,
        "matched_sources": total_matched_sources,
        "retrieved_chunks_across_cases": total_chunks,
        "context_blocks_across_cases": total_context_blocks,
        "average_retrieved_chunks": round(
            total_chunks / total_cases,
            2,
        ) if total_cases else 0.0,
        "average_context_blocks": round(
            total_context_blocks / total_cases,
            2,
        ) if total_cases else 0.0,
    }


def print_case_result(result: Any) -> None:
    """Print an individual evaluation result."""

    status = "PASS" if result.passed else "FAIL"

    print(
        f"\n[{status}] {result.case_id} - {result.category}"
    )

    print(f"Question: {result.question}")

    print(
        "Keyword coverage: "
        f"{result.metrics.keyword_coverage:.2%}"
    )

    print(
        "Source coverage: "
        f"{result.metrics.source_coverage:.2%}"
    )

    print(
        f"Retrieved chunks: "
        f"{result.metrics.retrieved_chunks}"
    )

    print(
        f"Context blocks: "
        f"{result.metrics.context_blocks}"
    )

    if result.missing_keywords:
        print(
            f"Missing keywords: {result.missing_keywords}"
        )

    if result.missing_sources:
        print(
            f"Missing sources: {result.missing_sources}"
        )

    diagnostics = getattr(result, "diagnostics", {}) or {}
    stage_trace = diagnostics.get("stage_trace", {})
    keyword_trace = stage_trace.get("keyword_trace", [])

    if keyword_trace:
        print("\\nKeyword retrieval vs. context-selection trace:")
        for item in keyword_trace:
            keyword = item.get("keyword")
            candidate_found = item.get(
                "matched_in_retrieved_candidate_text", False
            )
            context_found = item.get("matched_in_final_context", False)

            if context_found:
                outcome = "present in final context"
            elif candidate_found:
                outcome = "retrieved, then excluded during context selection"
            else:
                outcome = "not found in retrieved candidate text"

            print(f"  - {keyword}: {outcome}")

    source_trace = stage_trace.get("source_trace", [])
    if source_trace:
        print("\\nExpected source trace:")
        for item in source_trace:
            url = item.get("expected_source_url")
            in_candidates = item.get(
                "present_in_retrieved_candidates", False
            )
            in_context = item.get("present_in_final_context", False)

            if in_context:
                outcome = "present in final context"
            elif in_candidates:
                outcome = "retrieved, but not selected"
            else:
                outcome = "not retrieved"
            print(f"  - {url}: {outcome}")


def print_mode_summary(
    mode: str,
    summary: dict[str, Any],
) -> None:
    """Print the summary for one retrieval mode."""

    print(f"\n========== {mode.upper()} SUMMARY ==========\n")

    print(f"Total cases: {summary['total_cases']}")
    print(f"Passed: {summary['passed_cases']}")
    print(f"Failed: {summary['failed_cases']}")

    print(
        "Pass rate: "
        f"{summary['pass_rate']:.2%}"
    )

    print(
        "Keyword coverage: "
        f"{summary['keyword_coverage']:.2%}"
    )

    print(
        "Source coverage: "
        f"{summary['source_coverage']:.2%}"
    )

    print(
        "Average retrieved chunks: "
        f"{summary['average_retrieved_chunks']}"
    )

    print(
        "Average context blocks: "
        f"{summary['average_context_blocks']}"
    )

    print(
        "Execution time: "
        f"{summary['execution_time_seconds']} seconds"
    )


async def evaluate_mode(
    mode: str,
    dataset: EvaluationDataset,
    retrieval_pipeline,
    retrieval_mode: RetrievalMode = "hybrid",
) -> tuple[list[Any], dict[str, Any]]:
    """Evaluate all cases using one retrieval mode."""

    print("\n" + "=" * 60)
    print(f"STARTING {mode.upper()} RETRIEVAL EVALUATION")
    print("=" * 60)

    evaluator = RAGEvaluator(
        retrieval_pipeline=retrieval_pipeline,
        keyword_threshold=KEYWORD_THRESHOLD,
        source_threshold=SOURCE_THRESHOLD,
        retrieval_mode=retrieval_mode,
    )

    results = []

    start_time = time.perf_counter()

    for index, case in enumerate(
        dataset.cases,
        start=1,
    ):
        print(
            f"\nEvaluating {mode} case "
            f"{index}/{len(dataset.cases)}: {case.id}"
        )

        result = await evaluator.evaluate_case(case)

        results.append(result)

        print_case_result(result)

    elapsed_time = time.perf_counter() - start_time

    summary = calculate_overall_metrics(results)

    summary["execution_time_seconds"] = round(
        elapsed_time,
        3,
    )

    print_mode_summary(mode, summary)

    return results, summary


def save_report(
    dataset: EvaluationDataset,
    results_by_mode: dict[str, list[Any]],
    summaries: dict[str, dict[str, Any]],
) -> Path:
    """Save all retrieval-mode results in one JSON report."""

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized_results: dict[str, list[dict[str, Any]]] = {}

    for mode, mode_results in results_by_mode.items():
        serialized_results[mode] = []
        for result in mode_results:
            serialized = result.model_dump(mode="json")

            if "diagnostics" not in serialized:
                raise RuntimeError(
                    "EvaluationResult is missing the `diagnostics` field. "
                    "Add `diagnostics: dict[str, Any] = "
                    "Field(default_factory=dict)` to "
                    "modules/evaluation/schemas.py before running evaluation."
                )

            serialized_results[mode].append(serialized)

    report = {
        "evaluation_metadata": {
            "diagnostic_version": "1.0",
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.version,
            "dataset_description": dataset.description,
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "keyword_threshold": KEYWORD_THRESHOLD,
            "source_threshold": SOURCE_THRESHOLD,
            "retrieval_modes": RETRIEVAL_MODES,
            "total_cases_per_mode": len(dataset.cases),
        },
        "comparison": summaries,
        "results": serialized_results,
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return REPORT_PATH


def print_comparison_table(
    summaries: dict[str, dict[str, Any]],
) -> None:
    """Print a side-by-side comparison of retrieval modes."""

    print("\n")
    print("=" * 85)
    print("RETRIEVAL MODE COMPARISON")
    print("=" * 85)

    headers = [
        "Metric",
        "Semantic",
        "Keyword",
        "Hybrid",
    ]

    rows = [
        (
            "Keyword coverage",
            "keyword_coverage",
            "percentage",
        ),
        (
            "Source coverage",
            "source_coverage",
            "percentage",
        ),
        (
            "Pass rate",
            "pass_rate",
            "percentage",
        ),
        (
            "Passed cases",
            "passed_cases",
            "number",
        ),
        (
            "Failed cases",
            "failed_cases",
            "number",
        ),
        (
            "Avg. retrieved chunks",
            "average_retrieved_chunks",
            "number",
        ),
        (
            "Avg. context blocks",
            "average_context_blocks",
            "number",
        ),
        (
            "Execution time (seconds)",
            "execution_time_seconds",
            "number",
        ),
    ]

    print(
        f"\n{headers[0]:<30}"
        f"{headers[1]:>18}"
        f"{headers[2]:>18}"
        f"{headers[3]:>18}"
    )

    print("-" * 85)

    for label, key, value_type in rows:

        values = []

        for mode in RETRIEVAL_MODES:
            value = summaries[mode][key]

            if value_type == "percentage":
                values.append(f"{value:.2%}")
            else:
                values.append(str(value))

        print(
            f"{label:<30}"
            f"{values[0]:>18}"
            f"{values[1]:>18}"
            f"{values[2]:>18}"
        )

    print("-" * 85)



async def main() -> int:
    """Compare baseline and LLM-enhanced retrieval."""

    print("\n========== RAG RETRIEVAL COMPARISON ==========\n")

    dataset = load_dataset()

    print(f"Dataset: {dataset.dataset_name}")
    print(f"Version: {dataset.version}")
    print(f"Total test cases: {len(dataset.cases)}")

    results_by_mode = {}
    summaries = {}

    async with AsyncSessionLocal() as session:

        # Existing baseline pipeline.
        baseline_pipeline = RetrievalPipeline(
            session=session,
        )

        # New query-enhanced pipeline.
        enhanced_pipeline = QueryEnhancedRetrievalPipeline(
            session=session,
            max_query_variants=3,
            candidate_multiplier=3,
        )

        try:

            # Existing retrieval-mode evaluations.
            for mode in RETRIEVAL_MODES:

                results, summary = await evaluate_mode(
                    mode=mode,
                    dataset=dataset,
                    retrieval_pipeline=baseline_pipeline,
                    retrieval_mode=mode,
                )

                results_by_mode[mode] = results
                summaries[mode] = summary

            # New enhanced hybrid evaluation.
            enhanced_results, enhanced_summary = (
                await evaluate_mode(
                    mode="enhanced_hybrid",
                    dataset=dataset,
                    retrieval_pipeline=enhanced_pipeline,
                    retrieval_mode="hybrid",
                )
            )

            results_by_mode["enhanced_hybrid"] = enhanced_results
            summaries["enhanced_hybrid"] = enhanced_summary

        finally:
            await enhanced_pipeline.query_understanding_service.close()

    # Existing three-mode comparison.
    print_comparison_table(summaries)

    # Additional direct comparison.
    print("\n========== BASELINE VS ENHANCED ==========\n")

    baseline = summaries["hybrid"]
    enhanced = summaries["enhanced_hybrid"]

    comparison_metrics = [
        ("Keyword coverage", "keyword_coverage"),
        ("Source coverage", "source_coverage"),
        ("Pass rate", "pass_rate"),
        ("Average chunks", "average_retrieved_chunks"),
        ("Average blocks", "average_context_blocks"),
        ("Execution time", "execution_time_seconds"),
    ]

    print(f"{'Metric':<30}{'Baseline':>18}{'Enhanced':>18}")
    print("-" * 66)

    for label, key in comparison_metrics:

        baseline_value = baseline[key]
        enhanced_value = enhanced[key]

        if key in {
            "keyword_coverage",
            "source_coverage",
            "pass_rate",
        }:
            baseline_display = f"{baseline_value:.2%}"
            enhanced_display = f"{enhanced_value:.2%}"

        else:
            baseline_display = str(baseline_value)
            enhanced_display = str(enhanced_value)

        print(
            f"{label:<30}"
            f"{baseline_display:>18}"
            f"{enhanced_display:>18}"
        )

    report_path = save_report(
        dataset=dataset,
        results_by_mode=results_by_mode,
        summaries=summaries,
    )

    print(f"\nComparison report saved to:\n{report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
