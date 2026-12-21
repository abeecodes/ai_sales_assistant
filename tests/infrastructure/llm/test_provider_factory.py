
import pytest

from sales_assistant.infrastructure.llm.base import BaseLLMProvider
from sales_assistant.infrastructure.llm.factory import (
    LLMProviderFactory,
)
from sales_assistant.infrastructure.llm.exceptions import (
    UnsupportedLLMProviderError,
)


class DummyProvider(BaseLLMProvider):

    provider_name = "dummy"

    async def generate(self, request):
        raise NotImplementedError

    async def close(self):
        pass


def test_register_and_create_provider():

    LLMProviderFactory.register_provider(
        "dummy",
        DummyProvider,
    )

    provider = LLMProviderFactory.create("dummy")

    assert isinstance(provider, DummyProvider)


def test_provider_names_are_case_insensitive():

    provider = LLMProviderFactory.create("DUMMY")

    assert isinstance(provider, DummyProvider)


def test_unknown_provider_raises_error():

    with pytest.raises(UnsupportedLLMProviderError):
        LLMProviderFactory.create("unknown-provider")


def test_invalid_provider_class_is_rejected():

    with pytest.raises(TypeError):
        LLMProviderFactory.register_provider(
            "invalid",
            object,
        )
