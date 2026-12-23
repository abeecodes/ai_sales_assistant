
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

REPORT_DIRECTORY = PROJECT_ROOT / "reports" / "evaluation"

REPORT_PATH = (
    REPORT_DIRECTORY / "hybrid_retrieval_diagnostics.json"
)

TOP_K = 10
CONTENT_PREVIEW_LENGTH = 600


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


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def normalize_url(url: str) -> str:
    return url.strip().rstrip("/").casefold()


def get_chunk_id(chunk) -> str:
    return str(chunk.chunk_id)


def get_chunk_details(chunk) -> dict:
    return {
        "chunk_id": get_chunk_id(chunk),
        "chunk_index": chunk.chunk_index,
        "document_title": chunk.document_title,
        "source_url": chunk.source_url,
        "content_length": len(chunk.content),
        "similarity_score": chunk.similarity_score,
        "keyword_score": chunk.keyword_score,
        "retrieval_score": chunk.retrieval_score,
        "content": chunk.content,
    }


def find_keyword_matches(
    content: str,
    expected_keywords: list[str],
) -> list[str]:
    normalized_content = normalize_text(content)

    return [
        keyword
        for keyword in expected_keywords
        if normalize_text(keyword) in normalized_content
    ]


def print_candidates(
    title: str,
    candidates: list[dict],
    expected_keywords: list[str],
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

        matches = find_keyword_matches(
            preview,
            expected_keywords,
        )

        print(f"Expected keyword matches in preview: {matches}")


def diagnose_context_selection(
    response,
    context_builder: ContextBuilder,
) -> tuple[dict, list]:
    """
    Reproduce ContextBuilder's selection stages and preserve
    its detailed selection diagnostics.
    """

    returned_chunks = response.results

    unique_chunks = context_builder._remove_duplicates(
        returned_chunks
    )

    selected_chunks, selection_diagnostics = (
        context_builder._select_chunks(unique_chunks)
    )

    returned_ids = {
        get_chunk_id(chunk)
        for chunk in returned_chunks
    }

    unique_ids = {
        get_chunk_id(chunk)
        for chunk in unique_chunks
    }

    selected_ids = {
        get_chunk_id(chunk)
        for chunk in selected_chunks
    }

    duplicate_ids = returned_ids - unique_ids
    budget_excluded_ids = unique_ids - selected_ids

    return (
        {
            "returned_chunk_ids": sorted(returned_ids),
            "unique_chunk_ids": sorted(unique_ids),
            "selected_chunk_ids": sorted(selected_ids),
            "duplicate_removed_chunk_ids": sorted(duplicate_ids),
            "budget_excluded_chunk_ids": sorted(
                budget_excluded_ids
            ),
            "selection_diagnostics": selection_diagnostics,
        },
        selected_chunks,
    )

async def diagnose_case(
    case,
    retrieval_service: RetrievalService,
    context_builder: ContextBuilder,
) -> dict:
    print("\n" + "=" * 100)
    print(f"CASE: {case.id} | {case.category}")
    print("=" * 100)

    print(f"Question: {case.question}")
    print(f"Expected keywords: {case.expected_keywords}")
    print(f"Expected sources: {case.expected_source_urls}")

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
        case.expected_keywords,
    )

    print_candidates(
        "KEYWORD CANDIDATES",
        diagnostics["keyword_candidates"],
        case.expected_keywords,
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

            matches = find_keyword_matches(
                preview,
                case.expected_keywords,
            )
            print(f"Keyword matches in preview: {matches}")

    # Reproduce the context-selection stages.
    selection_info, selected_chunks = (
        diagnose_context_selection(
            response,
            context_builder,
        )
    )

    assembled_context = context_builder.build(
        query=case.question,
        chunks=response.results,
    )

    selected_ids = set(
        selection_info["selected_chunk_ids"]
    )

    duplicate_ids = set(
        selection_info["duplicate_removed_chunk_ids"]
    )

    budget_excluded_ids = set(
        selection_info["budget_excluded_chunk_ids"]
    )

    fused_rank_by_id = {
        str(candidate["chunk_id"]): candidate
        for candidate in diagnostics["fused_candidates"]
    }

    chunk_diagnostics = []

    print("\n--- CHUNK-LEVEL DIAGNOSTIC ---")

    for chunk in response.results:
        chunk_id = get_chunk_id(chunk)

        if chunk_id in duplicate_ids:
            status = "REMOVED_AS_DUPLICATE"
        elif chunk_id in budget_excluded_ids:
            status = "EXCLUDED_BY_CONTEXT_BUDGET"
        elif chunk_id in selected_ids:
            status = "SELECTED"
        else:
            status = "UNKNOWN"

        keyword_matches = find_keyword_matches(
            chunk.content,
            case.expected_keywords,
        )

        source_matches = (
            normalize_url(chunk.source_url)
            in {
                normalize_url(url)
                for url in case.expected_source_urls
            }
        )

        fused_candidate = fused_rank_by_id.get(
            chunk_id,
            {},
        )

        details = {
            **get_chunk_details(chunk),
            "selection_status": status,
            "fused_rank": fused_candidate.get("rank"),
            "rrf_score": fused_candidate.get("rrf_score"),
            "semantic_rank": fused_candidate.get(
                "semantic_rank"
            ),
            "keyword_rank": fused_candidate.get(
                "keyword_rank"
            ),
            "matched_expected_keywords": keyword_matches,
            "matched_expected_source": source_matches,
        }

        chunk_diagnostics.append(details)

        print(
            f"\nChunk: {chunk_id}"
            f" | Index: {chunk.chunk_index}"
            f" | Status: {status}"
        )

        print(
            f"Fused rank: {details['fused_rank']}"
            f" | RRF score: {details['rrf_score']}"
        )

        print(f"Source: {chunk.source_url}")
        print(f"Content length: {len(chunk.content)}")
        print(f"Keyword matches: {keyword_matches}")
        print(f"Expected source match: {source_matches}")

        print(
            "Content preview: "
            f"{chunk.content[:CONTENT_PREVIEW_LENGTH]}"
        )

    # Evaluate keyword coverage separately at candidate and context level.
    all_candidate_content = "\n".join(
        chunk.content for chunk in response.results
    )

    candidate_keyword_matches = find_keyword_matches(
        all_candidate_content,
        case.expected_keywords,
    )

    context_keyword_matches = find_keyword_matches(
        assembled_context.context_text,
        case.expected_keywords,
    )

    expected_source_set = {
        normalize_url(url)
        for url in case.expected_source_urls
    }

    retrieved_source_set = {
        normalize_url(chunk.source_url)
        for chunk in response.results
    }

    selected_source_set = {
        normalize_url(block.source_url)
        for block in assembled_context.blocks
    }

    retrieved_expected_sources = (
        expected_source_set & retrieved_source_set
    )

    selected_expected_sources = (
        expected_source_set & selected_source_set
    )

    missing_candidate_keywords = [
        keyword
        for keyword in case.expected_keywords
        if keyword not in candidate_keyword_matches
    ]

    missing_context_keywords = [
        keyword
        for keyword in case.expected_keywords
        if keyword not in context_keyword_matches
    ]

    print("\n--- CONTEXT SELECTION SUMMARY ---")

    print(
        f"Returned chunks: {len(response.results)}"
    )
    print(
        f"Unique chunks: {len(selection_info['unique_chunk_ids'])}"
    )
    print(
        f"Selected chunks: {assembled_context.total_chunks}"
    )
    print(
        f"Context blocks: {assembled_context.total_blocks}"
    )
    print(
        f"Context characters: {len(assembled_context.context_text)}"
    )

    print(
        "Duplicate removals: "
        f"{len(duplicate_ids)}"
    )
    print(
        "Budget exclusions: "
        f"{len(budget_excluded_ids)}"
    )

    print("\n--- EXPECTED KEYWORD ANALYSIS ---")

    print(
        f"Candidate matches "
        f"({len(candidate_keyword_matches)}/"
        f"{len(case.expected_keywords)}): "
        f"{candidate_keyword_matches}"
    )

    print(
        f"Missing from candidates: "
        f"{missing_candidate_keywords}"
    )

    print(
        f"Context matches "
        f"({len(context_keyword_matches)}/"
        f"{len(case.expected_keywords)}): "
        f"{context_keyword_matches}"
    )

    print(
        f"Missing from context: "
        f"{missing_context_keywords}"
    )

    print("\n--- EXPECTED SOURCE ANALYSIS ---")

    print(
        f"Expected sources retrieved: "
        f"{len(retrieved_expected_sources)}/"
        f"{len(expected_source_set)}"
    )

    print(
        f"Expected sources selected: "
        f"{len(selected_expected_sources)}/"
        f"{len(expected_source_set)}"
    )

    print(
        "Retrieved expected sources: "
        f"{sorted(retrieved_expected_sources)}"
    )

    print(
        "Selected expected sources: "
        f"{sorted(selected_expected_sources)}"
    )
    print(
        "Budget exclusions: "
        f"{len(budget_excluded_ids)}"
    )
    print("\n--- DETAILED CONTEXT SELECTION DECISIONS ---")

    for item in selection_info["selection_diagnostics"]:
        print(
            f"\nChunk ID: {item['chunk_id']}"
            f"\nDocument: {item['document_title']}"
            f"\nStage: {item['stage']}"
            f"\nSelected: {item['selected']}"
            f"\nReason: {item['reason']}"
            f"\nCharacters required: {item['characters_required']}"
            f"\nRemaining budget: {item['remaining_budget']}"
        )
    # Keep the full context in the JSON report for inspection.
    result = {
        "case_id": case.id,
        "category": case.category,
        "question": case.question,
        "expected_keywords": case.expected_keywords,
        "expected_source_urls": case.expected_source_urls,
        "summary": {
            "returned_chunks": len(response.results),
            "unique_chunks": len(
                selection_info["unique_chunk_ids"]
            ),
            "selected_chunks": assembled_context.total_chunks,
            "context_blocks": assembled_context.total_blocks,
            "context_characters": len(
                assembled_context.context_text
            ),
            "duplicate_removals": len(duplicate_ids),
            "budget_exclusions": len(budget_excluded_ids),
            "candidate_keyword_matches": (
                candidate_keyword_matches
            ),
            "missing_candidate_keywords": (
                missing_candidate_keywords
            ),
            "context_keyword_matches": (
                context_keyword_matches
            ),
            "missing_context_keywords": (
                missing_context_keywords
            ),
            "expected_sources_retrieved": len(
                retrieved_expected_sources
            ),
            "expected_sources_selected": len(
                selected_expected_sources
            ),
        },
        "selection": selection_info,
        "chunks": chunk_diagnostics,
        "context_text": assembled_context.context_text,
        "retrieval_diagnostics": diagnostics,
    }

    return result


async def main() -> int:
    print("\n========== HYBRID RETRIEVAL DIAGNOSTICS ==========\n")

    dataset = load_dataset()

    print(f"Dataset: {dataset.dataset_name}")
    print(f"Version: {dataset.version}")
    print(f"Cases: {len(dataset.cases)}")
    print(f"Top K: {TOP_K}")

    context_builder = ContextBuilder()
    results = []

    async with AsyncSessionLocal() as session:
        retrieval_service = RetrievalService(
            session=session
        )

        for index, case in enumerate(
            dataset.cases,
            start=1,
        ):
            print(
                f"\nProcessing case "
                f"{index}/{len(dataset.cases)}"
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
            "context_budget": context_builder.max_context_chars,
        },
        "results": results,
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
            default=str,
        )

    print("\n" + "=" * 100)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 100)
    print(f"Report saved to:\n{REPORT_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
