"""Tests for per-namespace model/provider routing (issue #5).

Covers:
- ``NamespaceRoute`` dataclass invariants (frozen, validation).
- ``LLMClient._resolve_route`` fallback semantics (client defaults
  when no route matches; route fields layered over defaults when
  one does).
- Cache-key disambiguation: same payload + namespace with and
  without a route to a different model produces different cache
  keys, so routed and default dispatches never share entries.
- Backward compat: constructing an ``LLMClient`` without
  ``namespace_routes`` is identical to pre-#5 behavior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_client_kit import (
    PROVIDER_ANTHROPIC,
    PROVIDER_OLLAMA,
    LLMClient,
    NamespaceRoute,
)


def _make_client(
    *,
    namespace_routes: dict[str, NamespaceRoute] | None = None,
    tmp_path: Path,
) -> LLMClient:
    """Minimal client with everything wired to ollama defaults so
    tests can focus on the routing layer without needing a live
    endpoint or API key."""
    return LLMClient(
        endpoint="http://localhost:11434/v1/chat/completions",
        model="llama3.1:8b",
        cache_dir=tmp_path / ".llm_cache",
        fixture_mode=False,
        provider=PROVIDER_OLLAMA,
        api_key=None,
        namespace_routes=namespace_routes,
    )


class TestNamespaceRouteDataclass:
    """``NamespaceRoute`` is a frozen dataclass with provider +
    model required and the rest optional. Construction validates
    the provider against ``_VALID_PROVIDERS`` and rejects empty
    models so misconfigurations surface fast."""

    def test_minimal_construction(self) -> None:
        route = NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.2:3b")
        assert route.provider == "ollama"
        assert route.model == "llama3.2:3b"
        assert route.endpoint is None
        assert route.api_key is None
        assert route.max_tokens is None

    def test_full_construction_anthropic_without_endpoint(self) -> None:
        """PR #6 r1: Anthropic routes don't accept endpoint overrides
        (the SDK manages its URL). Full field coverage without
        ``endpoint`` set."""
        route = NamespaceRoute(
            provider=PROVIDER_ANTHROPIC,
            model="claude-haiku-4-5-20251001",
            api_key="sk-ant-test",
            max_tokens=1024,
        )
        assert route.endpoint is None
        assert route.api_key == "sk-ant-test"
        assert route.max_tokens == 1024

    def test_full_construction_ollama_with_endpoint(self) -> None:
        """Ollama routes DO accept endpoint overrides for custom
        gateway / mock server scenarios."""
        route = NamespaceRoute(
            provider=PROVIDER_OLLAMA,
            model="llama3.2:3b",
            endpoint="http://custom-ollama:11434/v1/chat/completions",
            max_tokens=512,
        )
        assert route.endpoint == "http://custom-ollama:11434/v1/chat/completions"
        assert route.max_tokens == 512

    def test_rejects_anthropic_endpoint_override(self) -> None:
        """PR #6 r1 Copilot catch: an Anthropic route with endpoint
        override would cache-disambiguate against the override but
        still dispatch to the SDK's default URL — silent divergence
        between cache identity and real destination. Reject at
        construction so the misconfiguration surfaces fast."""
        with pytest.raises(ValueError, match="endpoint is not supported"):
            NamespaceRoute(
                provider=PROVIDER_ANTHROPIC,
                model="claude-sonnet-4-6",
                endpoint="https://api.anthropic.com/v1/messages",
            )

    def test_rejects_unknown_provider(self) -> None:
        with pytest.raises(ValueError, match="unsupported LLM provider"):
            NamespaceRoute(provider="openai", model="gpt-4")  # type: ignore[arg-type]

    def test_rejects_empty_model(self) -> None:
        with pytest.raises(ValueError, match="model must be a non-empty string"):
            NamespaceRoute(provider=PROVIDER_OLLAMA, model="   ")

    def test_is_frozen(self) -> None:
        route = NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.2:3b")
        with pytest.raises((AttributeError, Exception)):
            route.model = "llama3.1:8b"  # type: ignore[misc]


class TestResolveRouteFallback:
    """``_resolve_route(namespace)`` returns client defaults when no
    matching route exists; route fields win where non-``None``,
    client defaults fill the rest when a route does match."""

    def test_no_routes_returns_client_defaults(self, tmp_path: Path) -> None:
        client = _make_client(tmp_path=tmp_path)
        resolved = client._resolve_route("any_namespace")
        assert resolved.provider == "ollama"
        assert resolved.model == "llama3.1:8b"
        assert resolved.endpoint == "http://localhost:11434/v1/chat/completions"
        assert resolved.api_key is None

    def test_unmatched_namespace_returns_defaults(self, tmp_path: Path) -> None:
        client = _make_client(
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA, model="llama3.2:3b"
                ),
            },
            tmp_path=tmp_path,
        )
        resolved = client._resolve_route("some_other_namespace")
        # Client defaults for the unrouted namespace.
        assert resolved.model == "llama3.1:8b"

    def test_matched_namespace_uses_route_fields(self, tmp_path: Path) -> None:
        client = _make_client(
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA, model="llama3.2:3b"
                ),
            },
            tmp_path=tmp_path,
        )
        resolved = client._resolve_route("judge_stage")
        assert resolved.provider == "ollama"
        assert resolved.model == "llama3.2:3b"
        # endpoint / api_key / max_tokens fall back to client defaults
        # because the route didn't override them.
        assert resolved.endpoint == "http://localhost:11434/v1/chat/completions"

    def test_route_endpoint_overrides_client_default(self, tmp_path: Path) -> None:
        client = _make_client(
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    endpoint="http://custom-ollama:11434/v1/chat/completions",
                ),
            },
            tmp_path=tmp_path,
        )
        resolved = client._resolve_route("judge_stage")
        assert resolved.endpoint == "http://custom-ollama:11434/v1/chat/completions"

    def test_cross_provider_route(self, tmp_path: Path) -> None:
        """Client defaults are Anthropic; one namespace routes to
        local Ollama. The resolved route carries the Ollama provider
        + model, leaving the Anthropic defaults intact for every
        other namespace."""
        client = LLMClient(
            endpoint="https://api.anthropic.com/v1/messages",
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-test",
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    endpoint="http://localhost:11434/v1/chat/completions",
                ),
            },
        )
        # Routed namespace: Ollama local.
        routed = client._resolve_route("judge_stage")
        assert routed.provider == "ollama"
        assert routed.model == "llama3.2:3b"
        assert routed.endpoint == "http://localhost:11434/v1/chat/completions"
        # Unrouted namespace: Anthropic Sonnet defaults.
        default = client._resolve_route("creative_stage")
        assert default.provider == "anthropic"
        assert default.model == "claude-sonnet-4-6"
        assert default.api_key == "sk-ant-test"


class TestCacheKeyDisambiguation:
    """Cache keys include the resolved provider / model / endpoint,
    so routed namespaces produce different cache entries than the
    default would for the same (namespace, prompt, payload) triple."""

    def test_route_produces_different_cache_key(self, tmp_path: Path) -> None:
        messages = [
            {"role": "system", "content": "judge"},
            {"role": "user", "content": '{"summary": "foo"}'},
        ]

        default_client = _make_client(tmp_path=tmp_path)
        routed_client = _make_client(
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA, model="llama3.2:3b"
                ),
            },
            tmp_path=tmp_path,
        )

        default_key = default_client._cache_key(
            messages=messages,
            namespace="judge_stage",
            route=default_client._resolve_route("judge_stage"),
        )
        routed_key = routed_client._cache_key(
            messages=messages,
            namespace="judge_stage",
            route=routed_client._resolve_route("judge_stage"),
        )

        assert default_key != routed_key, (
            "cache keys must disambiguate routed vs default dispatch "
            "for the same (namespace, prompt, payload) triple"
        )

    def test_unrouted_namespace_cache_key_unchanged(self, tmp_path: Path) -> None:
        """Backward-compat: an unrouted namespace on a client that
        happens to have routes configured produces the same cache
        key as the same namespace on a client with no routes at all.
        This means existing cached entries from pre-#5 consumers
        remain valid after the kit upgrade — no cache invalidation
        from the mere presence of ``namespace_routes``."""
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": '{"a": 1}'},
        ]
        no_routes_client = _make_client(tmp_path=tmp_path)
        with_routes_client = _make_client(
            namespace_routes={
                "judge_stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA, model="llama3.2:3b"
                ),
            },
            tmp_path=tmp_path,
        )
        no_routes_key = no_routes_client._cache_key(
            messages=messages,
            namespace="unrouted_namespace",
            route=no_routes_client._resolve_route("unrouted_namespace"),
        )
        with_routes_key = with_routes_client._cache_key(
            messages=messages,
            namespace="unrouted_namespace",
            route=with_routes_client._resolve_route("unrouted_namespace"),
        )
        assert no_routes_key == with_routes_key, (
            "unrouted namespaces must use client defaults for the "
            "cache key, unaffected by whether other namespaces are "
            "routed"
        )


class TestMaxTokensCacheKey:
    """PR #6 r1 Copilot catch: a route-level ``max_tokens`` override
    changes the response length and must disambiguate cache entries.
    Legacy un-overridden shape is preserved so pre-#5 cached entries
    remain valid on upgrade."""

    def test_route_max_tokens_in_cache_key(self, tmp_path: Path) -> None:
        """Two routes identical except for ``max_tokens`` produce
        different cache keys for the same (namespace, prompt,
        payload) triple."""
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": '{"a": 1}'},
        ]
        client_low = _make_client(
            namespace_routes={
                "stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    max_tokens=32,
                ),
            },
            tmp_path=tmp_path,
        )
        client_high = _make_client(
            namespace_routes={
                "stage": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    max_tokens=1024,
                ),
            },
            tmp_path=tmp_path / "high",
        )
        key_low = client_low._cache_key(
            messages=messages,
            namespace="stage",
            route=client_low._resolve_route("stage"),
        )
        key_high = client_high._cache_key(
            messages=messages,
            namespace="stage",
            route=client_high._resolve_route("stage"),
        )
        assert key_low != key_high, (
            "#6 r1 regression: max_tokens override must disambiguate "
            "cache keys — otherwise a truncated response at cap=32 "
            "would replay when cap bumps to 1024"
        )

    def test_route_without_max_tokens_preserves_legacy_cache_shape(
        self, tmp_path: Path
    ) -> None:
        """When a route doesn't override max_tokens, the cache key
        omits the ``max_tokens_override`` field entirely — so pre-#5
        cached entries (which never had this field) stay valid for
        routed namespaces that only override provider/model."""
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": '{"a": 1}'},
        ]
        client_no_routes = _make_client(tmp_path=tmp_path)
        # Different cache dirs to keep the filesystem lookups isolated;
        # we compare cache keys directly rather than cache contents.
        client_routed_no_tokens = _make_client(
            namespace_routes={
                "stage": NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.1:8b"),
            },
            tmp_path=tmp_path / "routed",
        )
        # Routing a namespace to the SAME provider+model as the
        # client default (no actual dispatch change) + no max_tokens
        # override must produce the SAME cache key as the un-routed
        # client. This proves the key shape didn't gain a spurious
        # max_tokens_override=null that would invalidate cached
        # entries on upgrade.
        key_default = client_no_routes._cache_key(
            messages=messages,
            namespace="stage",
            route=client_no_routes._resolve_route("stage"),
        )
        key_routed = client_routed_no_tokens._cache_key(
            messages=messages,
            namespace="stage",
            route=client_routed_no_tokens._resolve_route("stage"),
        )
        assert key_default == key_routed, (
            "legacy cache-key shape preserved for routes that don't "
            "override max_tokens; got different keys"
        )


class TestFromEnvForwardsRoutes:
    """PR #6 r1 Copilot catch: ``from_env`` must accept + forward
    ``namespace_routes`` so env-configured consumers can use routing
    without reimplementing env parsing."""

    def test_from_env_accepts_namespace_routes_kwarg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """from_env(namespace_routes=...) constructs the client with
        the routes forwarded through to __init__."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "ollama")
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        routes = {
            "judge_stage": NamespaceRoute(
                provider=PROVIDER_OLLAMA, model="llama3.2:3b"
            ),
        }
        client = LLMClient.from_env(namespace_routes=routes)
        resolved = client._resolve_route("judge_stage")
        assert resolved.model == "llama3.2:3b"
        # Unrouted namespace falls back to env-configured defaults.
        resolved_default = client._resolve_route("other_stage")
        assert resolved_default.model == "llama3.1:8b"  # _DEFAULT_MODEL

    def test_from_env_without_routes_kwarg_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Backward compat: callers that don't pass namespace_routes
        to from_env continue to construct without routes."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "ollama")
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        # Every namespace resolves to env-configured defaults.
        for ns in ("alpha", "beta"):
            assert client._resolve_route(ns).model == "llama3.1:8b"


class TestBackwardCompat:
    """Constructing an ``LLMClient`` without ``namespace_routes`` is
    identical to pre-#5 behavior. Public API surface retains the
    pre-existing names unchanged and gains only the new
    ``NamespaceRoute`` export + the optional kwarg."""

    def test_construct_without_routes_kwarg(self, tmp_path: Path) -> None:
        """Pre-#5 call sites that don't pass ``namespace_routes`` must
        continue to construct and resolve to client defaults."""
        client = LLMClient(
            endpoint="http://localhost:11434/v1/chat/completions",
            model="llama3.1:8b",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_OLLAMA,
        )
        # Every resolve returns client defaults — no routes exist.
        for ns in ("alpha", "beta", "gamma"):
            resolved = client._resolve_route(ns)
            assert resolved.provider == "ollama"
            assert resolved.model == "llama3.1:8b"

    def test_namespace_routes_defaults_to_empty(self, tmp_path: Path) -> None:
        """Passing ``namespace_routes=None`` explicitly is the
        documented opt-out. Empty dict and None behave the same."""
        client_none = _make_client(namespace_routes=None, tmp_path=tmp_path)
        client_empty = _make_client(namespace_routes={}, tmp_path=tmp_path / "e")
        # Neither client has routes; both resolve identically for any
        # namespace.
        assert (
            client_none._resolve_route("x").model
            == client_empty._resolve_route("x").model
        )
