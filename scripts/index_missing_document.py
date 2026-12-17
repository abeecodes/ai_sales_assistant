
import asyncio
import logging
from uuid import UUID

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

DOCUMENT_VERSION_ID = UUID(
    "fec86dea-8105-4046-9dfd-532a57c3a76d"
)


async def main() -> None:
    logger.info("Starting targeted document indexing...")

    pipeline = IngestionPipeline(
        session_factory=AsyncSessionLocal,
    )

    try:
        result = await pipeline.chunking_service.process_document_version(
            DOCUMENT_VERSION_ID
        )

        print("\n========== INDEXING RESULT ==========")
        print(f"Document version: {result.document_version_id}")
        print(f"Chunks created: {result.chunks_created}")
        print(f"Already processed: {result.already_processed}")
        print(f"Profile hash: {result.profile_hash}")
        print("=====================================\n")

        logger.info("Targeted indexing completed successfully.")

    except Exception:
        logger.exception("Targeted document indexing failed.")
        raise


if __name__ == "__main__":
    asyncio.run(main())
