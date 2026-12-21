
from groq import AsyncGroq

from sales_assistant.core.config import settings


class GroqLLMClient:
    """
    Handles communication with the Groq API.

    Responsibilities:
    - Load credentials and model configuration.
    - Send chat messages to Groq.
    - Return generated text.
    - Keep provider-specific logic outside business modules.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: AsyncGroq | None = None,
    ) -> None:

        resolved_api_key = api_key or settings.groq_api_key
        resolved_model = model or settings.llm_model

        if not resolved_api_key and client is None:
            raise ValueError(
                "GROQ_API_KEY is missing. Configure it in your .env file."
            )

        if not resolved_model:
            raise ValueError(
                "LLM_MODEL is missing. Configure a supported Groq model."
            )

        self.model = resolved_model

        self.client = client or AsyncGroq(
            api_key=resolved_api_key,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise RuntimeError("Groq returned an empty response.")

        return content.strip()

    async def close(self) -> None:
        await self.client.close()
