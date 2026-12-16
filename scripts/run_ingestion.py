
import asyncio
import json
import logging

from sales_assistant.infrastructure.database.session import AsyncSessionLocal
from sales_assistant.modules.ingestion.pipeline import IngestionPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


async def main() -> None:
    logger.info("Starting website ingestion pipeline...")

    pipeline = IngestionPipeline(
        session_factory=AsyncSessionLocal
    )

    result = await pipeline.run()

    print("\n========== INGESTION SUMMARY ==========")
    print(json.dumps(result, indent=4, default=str))
    print("=======================================\n")

    logger.info("Website ingestion pipeline finished.")


if __name__ == "__main__":
    asyncio.run(main())
