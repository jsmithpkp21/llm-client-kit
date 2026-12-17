"""Shared LLM client with Ollama + Anthropic provider dispatch."""

from llm_client_kit.client import (
    PROVIDER_ANTHROPIC,
    PROVIDER_OLLAMA,
    AnthropicProviderError,
    LLMClient,
    LLMEndpointUnreachableError,
    LLMResponse,
    NamespaceRoute,
)

__all__ = [
    "AnthropicProviderError",
    "LLMClient",
    "LLMEndpointUnreachableError",
    "LLMResponse",
    "NamespaceRoute",
    "PROVIDER_ANTHROPIC",
    "PROVIDER_OLLAMA",
]

__version__ = "0.2.0"
