
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from sales_assistant.infrastructure.cache.redis_client import (
    redis_client,
)
from sales_assistant.infrastructure.database.session import engine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Manage application-wide infrastructure resources.

    Startup:
        - Connect to Redis.

    Shutdown:
        - Close Redis.
        - Dispose PostgreSQL engine.
    """

    logger.info("Starting application infrastructure...")

    try:
        await redis_client.connect()

        app.state.redis = redis_client.get_client()

        logger.info("Redis connection established.")
        logger.info("Application infrastructure started.")

        yield

    finally:
        logger.info("Shutting down application infrastructure...")

        await redis_client.close()
        await engine.dispose()

        logger.info("Application infrastructure stopped.")
