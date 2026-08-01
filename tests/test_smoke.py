"""Smoke tests for the v0.1.0 carve-out.

Full behavioral coverage lives in resume-builder's
``tests/scripts/test_llm_client.py`` (1000+ lines) and is preserved
there; this file only exercises that the kit's public API is
importable + constructs without side effects. The richer test suite
will migrate over once we genericize env vars in a follow-up release.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_client_kit import (
    PROVIDER_ANTHROPIC,
    PROVIDER_OLLAMA,
    AnthropicProviderError,
    LLMClient,
    LLMEndpointUnreachableError,
    LLMResponse,
)


def test_public_api_importable() -> None:
    """Every name in __all__ resolves to something usable."""
    assert LLMClient is not None
    assert LLMResponse is not None
    assert LLMEndpointUnreachableError is not None
    assert AnthropicProviderError is not None
    assert PROVIDER_OLLAMA == "ollama"
    assert PROVIDER_ANTHROPIC == "anthropic"


def test_exception_hierarchy() -> None:
    """Endpoint-unreachable IS a RuntimeError (for legacy fallback
    handlers); Anthropic-provider error is NOT (intentional, see
    AnthropicProviderError docstring)."""
    assert issubclass(LLMEndpointUnreachableError, RuntimeError)
    assert not issubclass(AnthropicProviderError, RuntimeError)


def test_client_constructs_with_explicit_kwargs(tmp_path: Path) -> None:
    """Direct construction is the non-env path consumers can use to
    avoid the resume-builder-flavored env var convention."""
    client = LLMClient(
        endpoint="http://localhost:11434/v1/chat/completions",
        model="llama3.2:3b",
        cache_dir=tmp_path / "cache",
        fixture_mode=True,
        timeout_seconds=5.0,
        provider=PROVIDER_OLLAMA,
    )
    assert client.endpoint == "http://localhost:11434/v1/chat/completions"
    assert client.model == "llama3.2:3b"
    assert client.provider == PROVIDER_OLLAMA


def test_client_rejects_unknown_provider(tmp_path: Path) -> None:
    """Typo in the provider arg fails fast at construction so the user
    sees the misconfiguration immediately, not silently routed to the
    Ollama path."""
    with pytest.raises(ValueError, match="unsupported LLM provider"):
        LLMClient(
            endpoint="http://x",
            model="m",
            cache_dir=tmp_path,
            fixture_mode=False,
            provider="gemini",  # type: ignore[arg-type] — intentional bad value
        )


def test_fixture_mode_misses_raise_runtime_error(tmp_path: Path) -> None:
    """In fixture mode, calling complete_json without a cached entry
    must raise — never silently issue a network request."""
    client = LLMClient(
        endpoint="http://localhost:99999",  # nothing listening, would explode if called
        model="llama3.2:3b",
        cache_dir=tmp_path / "empty-cache",
        fixture_mode=True,
        timeout_seconds=1.0,
    )
    with pytest.raises(RuntimeError, match="LLM fixture missing"):
        client.complete_json(
            namespace="test",
            system_prompt="x",
            user_payload={"q": "y"},
        )


# ---------------------------------------------------------------------------
# #2: complete_json must accept both raw JSON and JSON wrapped in a markdown
# code fence. The fence-strip helper is exercised directly here.
# ---------------------------------------------------------------------------

from llm_client_kit.client import _strip_markdown_code_fence  # noqa: E402


def test_strip_markdown_code_fence_passes_raw_json_through_unchanged() -> None:
    """Non-fenced content must not be modified."""
    raw = '{"summary": "hello"}'
    assert _strip_markdown_code_fence(raw) == raw


def test_strip_markdown_code_fence_unwraps_json_fenced_content() -> None:
    """A ```json ...``` wrapper must be stripped so json.loads succeeds
    on the returned string."""
    fenced = '```json\n{"overall_fit_score": 72}\n```'
    assert _strip_markdown_code_fence(fenced) == '{"overall_fit_score": 72}'


def test_strip_markdown_code_fence_unwraps_bare_fenced_content() -> None:
    """A ``` ...``` wrapper without a language tag must also be stripped."""
    fenced = '```\n{"a": 1}\n```'
    assert _strip_markdown_code_fence(fenced) == '{"a": 1}'


def test_strip_markdown_code_fence_tolerates_surrounding_whitespace() -> None:
    """Leading/trailing whitespace around the fence markers must be tolerated."""
    fenced = '   \n```json\n{"a": 1}\n```   \n'
    assert _strip_markdown_code_fence(fenced) == '{"a": 1}'


def test_strip_markdown_code_fence_is_case_insensitive_on_language_tag() -> None:
    """Uppercase language tag (```JSON) still strips."""
    fenced = '```JSON\n{"a": 1}\n```'
    assert _strip_markdown_code_fence(fenced) == '{"a": 1}'


def test_strip_markdown_code_fence_does_not_strip_internal_backticks() -> None:
    """Content that CONTAINS a code fence internally (but is not wrapped by
    one) is NOT modified — the regex is anchored to start-and-end of string.
    This prevents accidental stripping when the LLM includes a code sample
    in its answer without wrapping the whole response.
    """
    raw = 'Preface text. ```json\n{"a": 1}\n``` Trailing text.'
    assert _strip_markdown_code_fence(raw) == raw
