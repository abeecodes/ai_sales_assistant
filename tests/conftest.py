
from collections.abc import AsyncGenerator

import pytest_asyncio
from sqlalchemy import select, func
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
import hashlib

from sales_assistant.infrastructure.database.models.source import (
    WebsiteSource,
    WebsitePage,
    Document,
    DocumentVersion,
)
# Import the models package so every model is registered with Base.metadata.
import sales_assistant.infrastructure.database.models  # noqa: F401
from sales_assistant.core.config import settings
from sales_assistant.infrastructure.database.base import Base

TEST_DATABASE_NAME = "dubai_sales_assistant_test"


def get_test_database_url() -> URL:
    """Build a test-only URL using the central database credentials."""

    if settings.postgres_db == TEST_DATABASE_NAME:
        raise RuntimeError(
            "The application database is configured as the test database. "
            "Check your .env configuration."
        )

    return URL.create(
        drivername="postgresql+asyncpg",
        username=settings.postgres_user,
        password=settings.postgres_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=TEST_DATABASE_NAME,
    )



@pytest_asyncio.fixture
async def db_session_factory():
    """Create an isolated test database session factory."""

    database_url = get_test_database_url()

    if database_url.database != TEST_DATABASE_NAME:
        raise RuntimeError(
            "Refusing to run tests against a non-test database."
        )

    engine = create_async_engine(
        database_url,
        echo=False,
        pool_pre_ping=True,
    )

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

        yield factory

    finally:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)

        await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_session_factory):
    """Provide a test database session."""

    async with db_session_factory() as session:
        yield session

@pytest_asyncio.fixture
async def integration_db(db_session_factory):
    """Expose the isolated test database session factory."""
    return db_session_factory

@pytest_asyncio.fixture
async def seed_document_version(integration_db):
    """Create a complete source -> page -> document -> version chain."""

    async def _seed_document_version(
        cleaned_content: str,
        title: str = "Test Mainland Company Formation",
    ):
        content_hash = hashlib.sha256(
            cleaned_content.encode("utf-8")
        ).hexdigest()

        async with integration_db() as session:
            source = WebsiteSource(
                name="Integration Test Source",
                base_url="https://integration-test.example/",
                is_active=True,
                crawl_config={},
            )
            session.add(source)
            await session.flush()

            page = WebsitePage(
                source_id=source.id,
                url="https://integration-test.example/mainland",
                normalized_url="https://integration-test.example/mainland",
                page_type="html",
                crawl_status="completed",
                http_status=200,
            )
            session.add(page)
            await session.flush()

            document = Document(
                page_id=page.id,
                document_type="html",
                title=title,
                is_active=True,
                current_version_id=None,
                indexed_version_id=None,
            )
            session.add(document)
            await session.flush()

            version = DocumentVersion(
                document_id=document.id,
                version_number=1,
                content_hash=content_hash,
                raw_content=cleaned_content,
                cleaned_content=cleaned_content,
                extraction_metadata={},
            )
            session.add(version)
            await session.flush()

            document.current_version_id = version.id

            await session.commit()

            return document.id, version.id

    return _seed_document_version


@pytest_asyncio.fixture
async def seed_new_document_version(integration_db):
    """Create a newer version and update the document's current pointer."""

    async def _seed_new_document_version(
        document_id,
        cleaned_content: str,
    ):
        content_hash = hashlib.sha256(
            cleaned_content.encode("utf-8")
        ).hexdigest()

        async with integration_db() as session:
            document = await session.get(
                Document,
                document_id,
                with_for_update=True,
            )

            if document is None:
                raise ValueError(
                    f"Document not found: {document_id}"
                )

            result = await session.execute(
                select(func.max(DocumentVersion.version_number))
                .where(
                    DocumentVersion.document_id == document_id
                )
            )

            latest_version_number = result.scalar_one() or 0

            version = DocumentVersion(
                document_id=document_id,
                version_number=latest_version_number + 1,
                content_hash=content_hash,
                raw_content=cleaned_content,
                cleaned_content=cleaned_content,
                extraction_metadata={},
            )

            session.add(version)
            await session.flush()

            document.current_version_id = version.id

            await session.commit()

            return version.id

    return _seed_new_document_version
