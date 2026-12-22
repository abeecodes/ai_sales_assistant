
import asyncio
import json
import logging
from pathlib import Path
from datetime import datetime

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

        # Save complete pipeline summary.
        output_path = Path("ingestion_summary.json")

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                default=str,
                ensure_ascii=False,
            )

        print("\n========== PIPELINE SUMMARY ==========")

        print(json.dumps(
            result,
            indent=4,
            default=str,
            ensure_ascii=False,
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

        logger.info(
            "Pipeline summary saved to: %s",
            output_path.resolve(),
        )

    except Exception:
        logger.exception("Website ingestion pipeline failed.")
        raise


if __name__ == "__main__":
    asyncio.run(main())
