
from __future__ import annotations

import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError

from sales_assistant.core.config import settings

logger = logging.getLogger(__name__)


class RedisClient:
    """Manage the application-wide asynchronous Redis connection."""

    def __init__(self) -> None:
        self._client: Redis | None = None

    async def connect(self) -> None:
        if self._client is not None:
            return

        client = Redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
            health_check_interval=30,
        )

        try:
            await client.ping()
        except RedisError:
            await client.aclose()
            logger.exception("Failed to connect to Redis.")
            raise

        self._client = client
        logger.info("Redis connection established.")

    def get_client(self) -> Redis:
        if self._client is None:
            raise RuntimeError(
                "Redis is not initialized. Call connect() first."
            )

        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            logger.info("Redis connection closed.")


redis_client = RedisClient()
