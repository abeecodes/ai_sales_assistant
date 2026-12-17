
import asyncio
import json
import logging

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from sales_assistant.modules.ingestion.pipeline import (
    IngestionPipeline,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


async def main() -> None:

    logger.info("Starting website ingestion and indexing pipeline...")

    pipeline = IngestionPipeline(
        session_factory=AsyncSessionLocal,
    )

    try:
        result = await pipeline.run()

        print("\n========== PIPELINE SUMMARY ==========")

        print(json.dumps(
            result,
            indent=4,
            default=str,
        ))

        print("======================================\n")

        logger.info(
            "Pipeline completed. Discovered: %s | Ingested: %s | "
            "Indexed: %s | Indexing failures: %s",
            result["pages_discovered"],
            result["pages_ingested"],
            result["pages_indexed"],
            result["indexing_failures"],
        )

    except Exception:
        logger.exception("Website ingestion pipeline failed.")
        raise


if __name__ == "__main__":
    asyncio.run(main())
