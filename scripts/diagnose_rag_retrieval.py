
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)
from sales_assistant.modules.retrieval.pipeline import RetrievalPipeline
from sales_assistant.modules.retrieval.schemas import RetrievalRequest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_test_questions.json"
)

FAILED_CASE_IDS = {"RAG002", "RAG004", "RAG005"}

TOP_K = 10
MIN_SIMILARITY = 0.0
CONTENT_PREVIEW_LENGTH = 1200


def load_failed_cases():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    return [
        case
        for case in dataset["cases"]
        if case["id"] in FAILED_CASE_IDS
    ]


async def main():
    cases = load_failed_cases()

    if not cases:
        raise ValueError("No diagnostic cases found.")

    async with AsyncSessionLocal() as session:
        pipeline = RetrievalPipeline(session=session)

        for case in cases:
            print("\n" + "=" * 90)
            print(f"CASE: {case['id']} - {case['category']}")
            print(f"QUESTION: {case['question']}")
            print("=" * 90)

            request = RetrievalRequest(
                query=case["question"],
                top_k=TOP_K,
                min_similarity=MIN_SIMILARITY,
            )

            # Step 1: Inspect raw vector-search results.
            retrieval_response = (
                await pipeline.retrieval_service.retrieve(request)
            )

            print(
                f"\nRAW RETRIEVAL RESULTS: "
                f"{retrieval_response.total_results}"
            )

            for rank, chunk in enumerate(
                retrieval_response.results,
                start=1,
            ):
                print("\n" + "-" * 80)
                print(f"Rank: {rank}")
                print(f"Similarity: {chunk.similarity_score:.6f}")
                print(f"Document: {chunk.document_title}")
                print(f"URL: {chunk.source_url}")
                print(f"Chunk index: {chunk.chunk_index}")
                print(f"Chunk ID: {chunk.chunk_id}")
                print(f"Document version: {chunk.version_number}")

                preview = chunk.content[:CONTENT_PREVIEW_LENGTH]

                if len(chunk.content) > CONTENT_PREVIEW_LENGTH:
                    preview += "\n[CONTENT TRUNCATED]"

                print(f"\nCONTENT:\n{preview}")

            # Step 2: Inspect assembled context.
            assembled_context = pipeline.context_builder.build(
                query=retrieval_response.query,
                chunks=retrieval_response.results,
            )

            print("\n" + "=" * 90)
            print("ASSEMBLED CONTEXT")
            print("=" * 90)

            print(f"Total chunks: {assembled_context.total_chunks}")
            print(f"Total blocks: {assembled_context.total_blocks}")

            for index, block in enumerate(
                assembled_context.blocks,
                start=1,
            ):
                print("\n" + "-" * 80)
                print(f"Context block: {index}")
                print(f"Similarity: {block.similarity_score:.6f}")
                print(f"Document: {block.document_title}")
                print(f"URL: {block.source_url}")
                print(f"Chunk indices: {block.chunk_indices}")
                print(f"Chunk IDs: {block.chunk_ids}")
                print(f"Content:\n{block.content}")

            print("\n")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    asyncio.run(main())
