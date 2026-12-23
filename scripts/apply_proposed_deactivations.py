import asyncio
import csv
from pathlib import Path

from sqlalchemy import select

from sales_assistant.infrastructure.database.session import AsyncSessionLocal
from sales_assistant.infrastructure.database.models.source import Document


PROJECT_DIR = Path(__file__).resolve().parents[1]

CSV_FILE = PROJECT_DIR / "reports/reconciliation/proposed_deactivations.csv"


async def main():
    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"Deactivation CSV not found: {CSV_FILE}"
        )

    with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    document_ids = {
        row["document_id"].strip()
        for row in rows
        if row.get("document_id")
        and row.get("action") == "WOULD_DEACTIVATE"
    }

    if not document_ids:
        print("No documents found for deactivation.")
        return

    print(f"Proposed document IDs: {len(document_ids)}")

    async with AsyncSessionLocal() as session:
        async with session.begin():
            result = await session.execute(
                select(Document).where(
                    Document.id.in_(document_ids)
                )
            )

            documents = result.scalars().all()

            for document in documents:
                document.is_active = False

            print(f"Documents found: {len(documents)}")
            print(f"Documents deactivated: {len(documents)}")

    print("Deactivation transaction committed.")


if __name__ == "__main__":
    asyncio.run(main())