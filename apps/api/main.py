
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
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
from apps.api.routers.conversation import router as conversation_router

import logging
from sqlalchemy.exc import SQLAlchemyError

from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderError,
)

logger = logging.getLogger(__name__)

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
app.include_router(conversation_router)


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

    service = None

    try:
        service = GenerationService(session=session)

        response = await service.generate(request)

        return response

    except LLMConfigurationError as exc:
        logger.exception("LLM configuration failure")

        raise HTTPException(
            status_code=503,
            detail="AI service is currently unavailable.",
        ) from exc

    except LLMGenerationError as exc:
        logger.exception("LLM generation failure")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate a response right now.",
        ) from exc

    except LLMProviderError as exc:
        logger.exception("LLM provider failure")

        raise HTTPException(
            status_code=502,
            detail="AI provider encountered an error.",
        ) from exc

    except SQLAlchemyError as exc:
        logger.exception("Database operation failed")

        raise HTTPException(
            status_code=503,
            detail="Knowledge service is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected generation API failure")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred.",
        ) from exc

    finally:
        if service is not None:
            await service.close()