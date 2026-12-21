
import asyncio
import json
import sys

from datetime import datetime, timezone
from pathlib import Path

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)
from sales_assistant.modules.evaluation.schemas import (
    EvaluationDataset,
)
from sales_assistant.modules.retrieval.context_builder import (
    ContextBuilder,
)
from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
)
from sales_assistant.modules.retrieval.service import (
    RetrievalService,
)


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
    / "hybrid_retrieval_diagnostics.json"
)

TOP_K = 10


def load_dataset() -> EvaluationDataset:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    dataset = EvaluationDataset.model_validate(raw_data)

    if not dataset.cases:
        raise ValueError("Evaluation dataset is empty.")

    return dataset


def print_candidates(
    title: str,
    candidates: list[dict],
) -> None:
    print(f"\n--- {title} ---")

    if not candidates:
        print("No candidates returned.")
        return

    for candidate in candidates:
        print(
            f"\nRank: {candidate.get('rank')}"
            f" | Chunk: {candidate.get('chunk_id')}"
            f" | Score: {candidate.get('score')}"
        )

        print(f"Document: {candidate.get('document_title')}")
        print(f"URL: {candidate.get('source_url')}")

        preview = candidate.get("content_preview", "")
        if preview:
            print(f"Content: {preview}")


async def diagnose_case(
    case,
    retrieval_service: RetrievalService,
    context_builder: ContextBuilder,
) -> dict:
    print("\n" + "=" * 90)
    print(f"CASE: {case.id} | {case.category}")
    print("=" * 90)
    print(f"Question: {case.question}")

    request = RetrievalRequest(
        query=case.question,
        top_k=TOP_K,
        retrieval_mode="hybrid",
    )

    response, diagnostics = (
        await retrieval_service.retrieve_with_diagnostics(
            request
        )
    )

    print_candidates(
        "SEMANTIC CANDIDATES",
        diagnostics["semantic_candidates"],
    )

    print_candidates(
        "KEYWORD CANDIDATES",
        diagnostics["keyword_candidates"],
    )

    print("\n--- FUSED RRF CANDIDATES ---")

    for candidate in diagnostics["fused_candidates"]:
        print(
            f"\nRank: {candidate['rank']}"
            f" | Chunk: {candidate['chunk_id']}"
            f" | RRF: {candidate['rrf_score']:.6f}"
        )

        print(
            f"Semantic rank: {candidate['semantic_rank']}"
            f" | Keyword rank: {candidate['keyword_rank']}"
        )

        print(f"Document: {candidate['document_title']}")
        print(f"URL: {candidate['source_url']}")

        preview = candidate.get("content_preview", "")
        if preview:
            print(f"Content: {preview}")

    assembled_context = context_builder.build(
        query=case.question,
        chunks=response.results,
    )

    selected_chunk_ids = [
        chunk_id
        for block in assembled_context.blocks
        for chunk_id in block.chunk_ids
    ]

    print("\n--- CONTEXT SELECTION ---")
    print(f"Selected chunk IDs: {selected_chunk_ids}")
    print(f"Total selected chunks: {assembled_context.total_chunks}")
    print(f"Total context blocks: {assembled_context.total_blocks}")
    print(f"Context characters: {len(assembled_context.context_text)}")

    fused_ids = [
        candidate["chunk_id"]
        for candidate in diagnostics["fused_candidates"]
    ]

    excluded_ids = [
        chunk_id
        for chunk_id in fused_ids
        if chunk_id not in selected_chunk_ids
    ]

    print(f"Fused candidates excluded from context: {excluded_ids}")

    diagnostics["context_selection"] = {
        "selected_chunk_ids": selected_chunk_ids,
        "excluded_fused_chunk_ids": excluded_ids,
        "total_selected_chunks": assembled_context.total_chunks,
        "total_context_blocks": assembled_context.total_blocks,
        "context_characters": len(assembled_context.context_text),
        "context_text": assembled_context.context_text,
    }

    return {
        "case_id": case.id,
        "category": case.category,
        "question": case.question,
        "diagnostics": diagnostics,
    }


async def main() -> int:
    print("\n========== HYBRID RETRIEVAL DIAGNOSTICS ==========\n")

    dataset = load_dataset()

    print(f"Dataset: {dataset.dataset_name}")
    print(f"Cases: {len(dataset.cases)}")
    print(f"Top K: {TOP_K}")

    results = []

    context_builder = ContextBuilder()

    async with AsyncSessionLocal() as session:
        retrieval_service = RetrievalService(session=session)

        for index, case in enumerate(dataset.cases, start=1):
            print(
                f"\nProcessing case {index}/{len(dataset.cases)}"
            )

            result = await diagnose_case(
                case=case,
                retrieval_service=retrieval_service,
                context_builder=context_builder,
            )

            results.append(result)

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "metadata": {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.version,
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "retrieval_mode": "hybrid",
            "top_k": TOP_K,
        },
        "results": results,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print("\n" + "=" * 90)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 90)
    print(f"Report saved to:\n{REPORT_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
