
from collections.abc import AsyncGenerator

import pytest_asyncio
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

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