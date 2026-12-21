
from typing import Type

from sales_assistant.core.config import settings

from sales_assistant.infrastructure.llm.base import (
    BaseLLMProvider,
)

from sales_assistant.infrastructure.llm.exceptions import (
    UnsupportedLLMProviderError,
)

from sales_assistant.infrastructure.llm.groq_provider import (
    GroqProvider,
)


class LLMProviderFactory:

    _providers: dict[str, Type[BaseLLMProvider]] = {
        "groq": GroqProvider,
    }

    @classmethod
    def register_provider(
        cls,
        name: str,
        provider_class: Type[BaseLLMProvider],
    ) -> None:

        normalized_name = name.strip().lower()

        if not normalized_name:
            raise ValueError("Provider name cannot be empty.")

        if not issubclass(provider_class, BaseLLMProvider):
            raise TypeError(
                "Provider must inherit from BaseLLMProvider."
            )

        cls._providers[normalized_name] = provider_class

    @classmethod
    def create(
        cls,
        provider_name: str | None = None,
    ) -> BaseLLMProvider:

        name = (
            provider_name or settings.llm_provider
        ).strip().lower()

        provider_class = cls._providers.get(name)

        if provider_class is None:
            available = ", ".join(sorted(cls._providers))

            raise UnsupportedLLMProviderError(
                f"Unsupported LLM provider: {name}. "
                f"Available providers: {available}"
            )

        return provider_class()
