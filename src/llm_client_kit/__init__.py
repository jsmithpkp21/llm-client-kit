"""Shared LLM client with Ollama + Anthropic provider dispatch."""

from llm_client_kit.client import (
    PROVIDER_ANTHROPIC,
    PROVIDER_OLLAMA,
    AnthropicProviderError,
    LLMClient,
    LLMEndpointUnreachableError,
    LLMResponse,
)

__all__ = [
    "AnthropicProviderError",
    "LLMClient",
    "LLMEndpointUnreachableError",
    "LLMResponse",
    "PROVIDER_ANTHROPIC",
    "PROVIDER_OLLAMA",
]

__version__ = "0.1.0"
