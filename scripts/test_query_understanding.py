
import asyncio
import json

from sales_assistant.modules.query_understanding import (
    QueryUnderstandingRequest,
    QueryUnderstandingService,
)


async def main():

    service = QueryUnderstandingService()

    queries = [
        "I want to start a company in Dubai mainland. What documents do I need?",

        "What is the difference between mainland and free zone?",

        "I want to open a consultancy. What licence would I need?",

        "How much does it cost to establish a business in Dubai?",
    ]

    try:
        for query in queries:

            print("\n" + "=" * 70)
            print("CUSTOMER QUERY:", query)

            result = await service.understand(
                QueryUnderstandingRequest(query=query)
            )

            print("\nSTRUCTURED OUTPUT:")

            print(
                json.dumps(
                    result.model_dump(),
                    indent=4,
                    ensure_ascii=False,
                )
            )

    finally:
        await service.close()


if __name__ == "__main__":
    asyncio.run(main())
