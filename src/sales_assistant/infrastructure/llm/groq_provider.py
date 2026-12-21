
from groq import AsyncGroq

from sales_assistant.core.config import settings

from sales_assistant.infrastructure.llm.base import (
    BaseLLMProvider,
)

from sales_assistant.infrastructure.llm.schemas import (
    LLMRequest,
    LLMResponse,
)

from sales_assistant.infrastructure.llm.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
)


class GroqProvider(BaseLLMProvider):

    provider_name = "groq"

    def __init__(self) -> None:

        if not settings.groq_api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is missing from configuration."
            )

        self.client = AsyncGroq(
            api_key=settings.groq_api_key,
        )

        self.default_model = settings.llm_model

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:

        model = request.model or self.default_model

        if not model:
            raise LLMConfigurationError(
                "No LLM model configured. Set LLM_MODEL."
            )

        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                    message.model_dump()
                    for message in request.messages
                ],
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
            )

            if not response.choices:
                raise LLMGenerationError(
                    "Groq returned no response choices."
                )

            choice = response.choices[0]
            usage = response.usage

            return LLMResponse(
                content=choice.message.content or "",
                provider=self.provider_name,
                model=response.model,
                finish_reason=choice.finish_reason,
                prompt_tokens=(
                    usage.prompt_tokens if usage else None
                ),
                completion_tokens=(
                    usage.completion_tokens if usage else None
                ),
                total_tokens=(
                    usage.total_tokens if usage else None
                ),
                request_id=response.id,
            )

        except LLMGenerationError:
            raise

        except Exception as exc:
            raise LLMGenerationError(
                f"Groq generation failed: {exc}"
            ) from exc

    async def close(self) -> None:
        await self.client.close()
