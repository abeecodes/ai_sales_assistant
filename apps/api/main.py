
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from sales_assistant.infrastructure.database.session import (
    engine,
    get_db_session,
)
from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
    GenerationResponse,
)
from sales_assistant.modules.generation.service import GenerationService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application resources."""
    yield
    await engine.dispose()


app = FastAPI(
    title="Dubai Business Setup AI Sales Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/chat",
    response_model=GenerationResponse,
)
async def chat(
    request: GenerationRequest,
    session: AsyncSession = Depends(get_db_session),
) -> GenerationResponse:
    """
    Answer a customer question using the indexed InZone knowledge base.
    """
    service = GenerationService(session=session)

    try:
        response = await service.generate(request)
        return response
    finally:
        await service.close()
