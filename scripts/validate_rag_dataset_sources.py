
import asyncio
import json
import re
import sys

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import select

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from sales_assistant.infrastructure.database.models.source import (
    WebsitePage,
    WebsiteSource,
    Document,
    DocumentVersion,
)

from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunkSet,
    DocumentChunk,
)

from sales_assistant.modules.evaluation.schemas import (
    EvaluationDataset,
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
    / "rag_dataset_source_validation.json"
)


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def normalize_url(value: str) -> str:
    value = value.strip().casefold()

    parsed = urlparse(value)

    if parsed.scheme or parsed.netloc:
        path = parsed.path
        return path.rstrip("/") or "/"

    return value.split("?")[0].split("#")[0].rstrip("/") or "/"


def load_dataset() -> EvaluationDataset:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return EvaluationDataset.model_validate(data)


def find_keyword_matches(
    content: str,
    keywords: list[str],
) -> list[str]:

    normalized_content = normalize_text(content)

    return [
        keyword
        for keyword in keywords
        if normalize_text(keyword) in normalized_content
    ]


async def load_indexed_database_content(session):
    statement = (
        select(
            WebsitePage.id.label("page_id"),
            WebsitePage.url.label("source_url"),
            WebsitePage.normalized_url.label("normalized_url"),
            WebsiteSource.name.label("source_name"),
            WebsiteSource.is_active.label("source_active"),

            Document.id.label("document_id"),
            Document.title.label("document_title"),
            Document.is_active.label("document_active"),
            Document.current_version_id,
            Document.indexed_version_id,

            DocumentVersion.id.label("version_id"),
            DocumentVersion.version_number,
            DocumentVersion.cleaned_content,

            DocumentChunkSet.id.label("chunk_set_id"),
            DocumentChunkSet.is_active.label("chunk_set_active"),

            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.chunk_index,
            DocumentChunk.content.label("chunk_content"),
        )
        .join(
            WebsiteSource,
            WebsitePage.source_id == WebsiteSource.id,
        )
        .join(
            Document,
            Document.page_id == WebsitePage.id,
        )
        .join(
            DocumentVersion,
            DocumentVersion.document_id == Document.id,
        )
        .outerjoin(
            DocumentChunkSet,
            DocumentChunkSet.document_version_id
            == DocumentVersion.id,
        )
        .outerjoin(
            DocumentChunk,
            DocumentChunk.chunk_set_id == DocumentChunkSet.id,
        )
        .where(
            Document.is_active.is_(True),
            DocumentVersion.id == Document.indexed_version_id,
            DocumentVersion.id == Document.current_version_id,
            DocumentChunkSet.is_active.is_(True),
            WebsiteSource.is_active.is_(True),
        )
        .order_by(
            WebsitePage.url,
            DocumentChunk.chunk_index,
        )
    )

    result = await session.execute(statement)

    return [
        dict(row)
        for row in result.mappings().all()
    ]


def group_database_content(rows):
    documents = {}

    for row in rows:
        document_id = str(row["document_id"])

        if document_id not in documents:
            documents[document_id] = {
                "page_id": str(row["page_id"]),
                "source_url": row["source_url"],
                "normalized_url": row["normalized_url"],
                "source_name": row["source_name"],
                "document_id": document_id,
                "document_title": row["document_title"],
                "version_id": str(row["version_id"]),
                "version_number": row["version_number"],
                "cleaned_content": row["cleaned_content"] or "",
                "chunks": [],
            }

        if row["chunk_id"] is not None:
            documents[document_id]["chunks"].append({
                "chunk_id": str(row["chunk_id"]),
                "chunk_index": row["chunk_index"],
                "content": row["chunk_content"] or "",
            })

    return list(documents.values())


def validate_case(case, documents):
    print("\n" + "=" * 90)
    print(f"{case.id}: {case.category}")
    print("=" * 90)

    print(f"Question: {case.question}")

    case_results = []

    for expected_url in case.expected_source_urls:
        expected_path = normalize_url(expected_url)

        matching_documents = [
            document
            for document in documents
            if normalize_url(document["source_url"]) == expected_path
        ]

        print(f"\nExpected URL: {expected_url}")

        if not matching_documents:
            print("DATABASE SOURCE: NOT FOUND")

            case_results.append({
                "expected_url": expected_url,
                "source_found": False,
                "documents": [],
            })

            continue

        matching_document_results = []

        for document in matching_documents:
            full_content = document["cleaned_content"]

            document_matches = find_keyword_matches(
                full_content,
                case.expected_keywords,
            )

            chunk_matches = find_keyword_matches(
                "\n".join(
                    chunk["content"]
                    for chunk in document["chunks"]
                ),
                case.expected_keywords,
            )

            matching_chunks = []

            for chunk in document["chunks"]:
                matches = find_keyword_matches(
                    chunk["content"],
                    case.expected_keywords,
                )

                if matches:
                    matching_chunks.append({
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["chunk_index"],
                        "matched_keywords": matches,
                        "content_preview": chunk["content"][:500],
                    })

            print("DATABASE SOURCE: FOUND")
            print(f"Title: {document['document_title']}")
            print(f"Version: {document['version_number']}")
            print(f"Chunks: {len(document['chunks'])}")

            print(
                "Document keyword matches: "
                f"{len(document_matches)}/"
                f"{len(case.expected_keywords)}"
            )

            print(f"Matches: {document_matches}")

            print(
                "Chunk keyword matches: "
                f"{len(chunk_matches)}/"
                f"{len(case.expected_keywords)}"
            )

            print(f"Matches: {chunk_matches}")

            print(f"Matching chunks: {len(matching_chunks)}")

            matching_document_results.append({
                "document_id": document["document_id"],
                "document_title": document["document_title"],
                "version_id": document["version_id"],
                "version_number": document["version_number"],
                "total_chunks": len(document["chunks"]),
                "document_keyword_matches": document_matches,
                "missing_document_keywords": [
                    keyword
                    for keyword in case.expected_keywords
                    if keyword not in document_matches
                ],
                "chunk_keyword_matches": chunk_matches,
                "missing_chunk_keywords": [
                    keyword
                    for keyword in case.expected_keywords
                    if keyword not in chunk_matches
                ],
                "matching_chunks": matching_chunks,
            })

        case_results.append({
            "expected_url": expected_url,
            "source_found": True,
            "documents": matching_document_results,
        })

    return {
        "case_id": case.id,
        "category": case.category,
        "question": case.question,
        "expected_keywords": case.expected_keywords,
        "expected_source_urls": case.expected_source_urls,
        "source_results": case_results,
    }


async def main():
    print("\nRAG DATASET SOURCE VALIDATION")
    print("=" * 90)

    dataset = load_dataset()

    print(f"Dataset: {dataset.dataset_name}")
    print(f"Version: {dataset.version}")
    print(f"Cases: {len(dataset.cases)}")

    async with AsyncSessionLocal() as session:
        rows = await load_indexed_database_content(session)

    documents = group_database_content(rows)

    print(f"\nActive indexed documents found: {len(documents)}")

    results = []

    for case in dataset.cases:
        results.append(
            validate_case(case, documents)
        )

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "metadata": {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.version,
            "cases": len(dataset.cases),
            "indexed_documents_checked": len(documents),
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

    print("\n" + "=" * 90)
    print("VALIDATION COMPLETED")
    print("=" * 90)
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
