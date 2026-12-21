import asyncio
import json

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from sales_assistant.modules.retrieval.schemas import (
    RetrievalRequest,
)

from sales_assistant.modules.retrieval.service import (
    RetrievalService,
)


async def main():

    query = (
        "What documents are required to establish "
        "a mainland company in Dubai?"
    )

    request = RetrievalRequest(
        query=query,
        top_k=5,
        min_similarity=0.0,
    )

    async with AsyncSessionLocal() as session:

        retrieval_service = RetrievalService(session)

        response = await retrieval_service.retrieve(request)

        print("\n========== RETRIEVAL RESULTS ==========\n")

        print(
            json.dumps(
                response.model_dump(mode="json"),
                indent=4,
                ensure_ascii=False,
            )
        )

        print("\n========== SUMMARY ==========\n")

        print(f"Query: {response.query}")
        print(f"Results found: {response.total_results}")

        for index, result in enumerate(response.results, start=1):

            print(f"\nResult {index}")
            print(f"Title: {result.document_title}")
            print(f"URL: {result.source_url}")
            print(f"Similarity: {result.similarity_score:.4f}")
            print(f"Content:\n{result.content[:500]}")


if __name__ == "__main__":
    asyncio.run(main())