
class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""


class LLMConfigurationError(LLMProviderError):
    """Missing or invalid provider configuration."""


class LLMGenerationError(LLMProviderError):
    """Provider failed to generate a response."""


class UnsupportedLLMProviderError(LLMProviderError):
    """Requested provider is not registered."""
