
import asyncio
import json

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
)

from sales_assistant.modules.generation.service import (
    GenerationService,
)


async def main():

    query = (
        "What documents are required to establish "
        "a mainland company in Dubai?"
    )

    async with AsyncSessionLocal() as session:

        service = GenerationService(session=session)

        try:
            request = GenerationRequest(
                query=query,
                top_k=10,
                min_similarity=0.0,
                temperature=0.2,
                max_tokens=1024,
            )

            response = await service.generate(request)

            print("\n========== AI GENERATED ANSWER ==========\n")
            print(response.answer)

            print("\n========== SOURCE REFERENCES ==========\n")

            for index, source in enumerate(
                response.sources,
                start=1,
            ):
                print(f"\nSource {index}")
                print(f"Title: {source.document_title}")
                print(f"URL: {source.source_url}")
                print(f"Chunks: {source.chunk_indices}")

            print("\n========== GENERATION METADATA ==========\n")

            print(
                json.dumps(
                    {
                        "provider": response.provider,
                        "model": response.model,
                        "retrieval_chunks": response.retrieval_chunks,
                        "context_blocks": response.context_blocks,
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens,
                        "total_tokens": response.total_tokens,
                        "finish_reason": response.finish_reason,
                    },
                    indent=4,
                )
            )

        finally:
            await service.close()


if __name__ == "__main__":
    asyncio.run(main())
