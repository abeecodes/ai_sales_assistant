from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    # Application
    app_name: str = "Dubai Business Setup AI Sales Assistant"
    app_env: str = "development"
    debug: bool = True

    # Website crawler configuration
    source_website_url: str = Field(
        ...,
        min_length=1,
    )
    scraper_user_agent: str = "DubaiBusinessSetupAssistant/0.1"
    scraper_request_timeout_seconds: int = 20
    scraper_max_pages: int = 350
    scraper_delay_seconds: float = 1.0

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "dubai_sales_assistant"
    postgres_user: str = "app_user"
    postgres_password: str

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_conversation_ttl_seconds: int = Field(
        default=86400,
        ge=60,
    )
    redis_history_limit: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # Groq
    groq_api_key: str | None = None
    llm_provider: str = "groq"
    llm_model: str | None = None

    # Hugging Face
    embedding_provider: str = "huggingface"
    embedding_device: str = "cpu"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384
    embedding_batch_size: int = 32

    # Text chunking
    chunk_size: int = 500
    chunk_overlap: int = 80

    # Application security
    app_secret_key: str

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def database_url(self) -> str:
        """Async URL for FastAPI and application database operations."""
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)

    @property
    def database_sync_url(self) -> str:
        """Sync URL for Alembic migrations."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
