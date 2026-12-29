
from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.lifespan import lifespan
from apps.api.routers.conversation import (
    router as conversation_router,
)
from apps.api.routers.crm import router as crm_router
from apps.api.routers.meeting import router as meeting_router
from sales_assistant.infrastructure.database.session import (
    get_db_session,
)
from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderError,
)
from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
    GenerationResponse,
)
from sales_assistant.modules.generation.service import GenerationService

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Dubai Business Setup AI Sales Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(conversation_router)
app.include_router(crm_router)
app.include_router(meeting_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/chat",
    response_model=GenerationResponse,
)
async def chat(
    request: GenerationRequest,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> GenerationResponse:

    service = None

    try:
        service = GenerationService(session=session)

        return await service.generate(request)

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
