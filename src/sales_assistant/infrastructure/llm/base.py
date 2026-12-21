
from abc import ABC, abstractmethod

from sales_assistant.infrastructure.llm.schemas import (
    LLMRequest,
    LLMResponse,
)


class BaseLLMProvider(ABC):
    """
    Common interface implemented by every LLM provider.
    """

    provider_name: str

    @abstractmethod
    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Generate a response from the supplied conversation.
        """
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """
        Release provider resources and connections.
        """
        raise NotImplementedError
