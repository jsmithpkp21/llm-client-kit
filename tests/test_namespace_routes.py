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


class TestProviderConstantsAreLiteralTyped:
    """PR #6 r8 Copilot catch: ``PROVIDER_OLLAMA`` / ``PROVIDER_ANTHROPIC``
    must be typed as ``Literal[...]``, not bare ``str``. Consumers
    use the documented pattern
    ``NamespaceRoute(provider=PROVIDER_OLLAMA, ...)`` which only
    type-checks when the constants narrow to the exact literal the
    parameter expects. Pre-r8 the constants were inferred as ``str``,
    which is wider than ``NamespaceRoute.provider``'s
    ``Literal["ollama", "anthropic"]`` parameter type — mypy flagged
    every documented call site as incompatible."""

    def test_provider_constants_have_literal_type(self) -> None:
        """Runtime values unchanged; the type annotations narrow
        the inferred type to the exact literal string."""
        from llm_client_kit import client as kit_mod

        # Runtime values preserved.
        assert kit_mod.PROVIDER_OLLAMA == "ollama"
        assert kit_mod.PROVIDER_ANTHROPIC == "anthropic"
        # The module-level annotations are what we actually care
        # about: ``__annotations__`` on the module carries the
        # declared types.
        anns = kit_mod.__annotations__
        # Both constants are annotated (no annotation → inferred as
        # str, which is the bug we fixed).
        assert "PROVIDER_OLLAMA" in anns
        assert "PROVIDER_ANTHROPIC" in anns

    def test_namespace_route_accepts_provider_constants(self) -> None:
        """End-to-end: the canonical construction pattern works at
        runtime (and by extension mypy — the Literal annotation
        makes the constants assignable to the parameter type)."""
        # These must not raise. If the constants reverted to bare
        # str, mypy would flag these (not exercised here) but
        # runtime would still work; the type-check test above
        # covers the annotation side.
        NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.2:3b")
        NamespaceRoute(provider=PROVIDER_ANTHROPIC, model="claude-haiku-4-5-20251001")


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

    def test_cross_provider_route_uses_target_provider_default_endpoint(
        self, tmp_path: Path
    ) -> None:
        """PR #6 r7 Copilot catch: a cross-provider route without
        an explicit endpoint must use the TARGET provider's default
        endpoint, not the source provider's endpoint. Pre-r7, an
        Ollama route on an Anthropic-default client fell through to
        the Anthropic URL and the Ollama HTTP path POSTed to
        api.anthropic.com — dispatch failed."""
        import llm_client_kit.client as kit

        client = LLMClient(
            endpoint=kit._DEFAULT_ANTHROPIC_ENDPOINT,
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-test",
            namespace_routes={
                "judge": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    # No explicit endpoint — must resolve to the
                    # Ollama default, not inherit the Anthropic URL.
                ),
            },
        )
        resolved = client._resolve_route("judge")
        assert resolved.endpoint == kit._DEFAULT_CHAT_ENDPOINT, (
            f"#6 r7 regression: cross-provider route without explicit "
            f"endpoint must use the target provider's default; got "
            f"{resolved.endpoint!r}"
        )

    def test_reverse_cross_provider_route_uses_anthropic_default(
        self, tmp_path: Path
    ) -> None:
        """Mirror of the above: Ollama-default client + Anthropic
        route without explicit endpoint resolves to the Anthropic
        default endpoint."""
        import llm_client_kit.client as kit

        client = _make_client(
            namespace_routes={
                "judge": NamespaceRoute(
                    provider=PROVIDER_ANTHROPIC,
                    model="claude-haiku-4-5-20251001",
                    api_key="sk-ant-test",
                ),
            },
            tmp_path=tmp_path,
        )
        resolved = client._resolve_route("judge")
        assert resolved.endpoint == kit._DEFAULT_ANTHROPIC_ENDPOINT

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
        # Explicitly clear the operator session-override env var so
        # the precedence test below doesn't contaminate this one.
        monkeypatch.delenv("RESUME_BUILDER_LLM_PROVIDER", raising=False)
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
        monkeypatch.delenv("RESUME_BUILDER_LLM_PROVIDER", raising=False)
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        # Every namespace resolves to env-configured defaults.
        for ns in ("alpha", "beta"):
            assert client._resolve_route(ns).model == "llama3.1:8b"

    def test_env_provider_override_takes_precedence_over_routes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PR #6 r2 Copilot catch + issue #5 scope: when the operator
        explicitly sets ``RESUME_BUILDER_LLM_PROVIDER`` in the
        environment, every call goes through the chosen provider —
        namespace_routes are dropped for the session. This keeps
        reproduction + debugging simple: operators can force a
        single-provider run regardless of consumer code's routing
        config."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("RESUME_BUILDER_LLM_API_KEY", "sk-ant-test")
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        routes = {
            "judge_stage": NamespaceRoute(
                provider=PROVIDER_OLLAMA, model="llama3.2:3b"
            ),
        }
        client = LLMClient.from_env(namespace_routes=routes)
        # Even though ``judge_stage`` had an Ollama route configured,
        # the explicit env override drops the routes so the resolved
        # dispatch uses Anthropic for every namespace.
        resolved = client._resolve_route("judge_stage")
        assert resolved.provider == "anthropic", (
            f"#5 scope + #6 r2: explicit RESUME_BUILDER_LLM_PROVIDER "
            f"must drop routes for the session; got {resolved.provider!r}"
        )
        assert resolved.model == "claude-sonnet-4-6"

    def test_unset_env_provider_still_applies_routes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression safety: when the operator did NOT set
        ``RESUME_BUILDER_LLM_PROVIDER`` explicitly, routes are
        preserved. Only an explicit session override drops them."""
        monkeypatch.delenv("RESUME_BUILDER_LLM_PROVIDER", raising=False)
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        routes = {
            "judge_stage": NamespaceRoute(
                provider=PROVIDER_OLLAMA, model="llama3.2:3b"
            ),
        }
        client = LLMClient.from_env(namespace_routes=routes)
        resolved = client._resolve_route("judge_stage")
        assert resolved.model == "llama3.2:3b"  # route applied


class TestFromEnvApiKeyProviderGating:
    """PR #6 r5 Copilot catch: ``from_env`` must not pull
    ``ANTHROPIC_API_KEY`` when the selected provider is Ollama —
    otherwise the key leaks to local Ollama / custom Ollama-gateway
    endpoints via r4's Authorization-header forwarding. This gates
    the fallback by provider so the project-neutral
    ``RESUME_BUILDER_LLM_API_KEY`` still works for all providers,
    but the provider-specific ``ANTHROPIC_API_KEY`` only applies
    when provider=anthropic."""

    def test_ollama_provider_ignores_anthropic_api_key_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RESUME_BUILDER_LLM_PROVIDER=ollama with ANTHROPIC_API_KEY
        set in env must NOT pull the Anthropic key into the client.
        Pre-r5 this leaked; r4's Bearer forwarding would then send
        the Anthropic key to the Ollama endpoint."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "ollama")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
        monkeypatch.delenv("RESUME_BUILDER_LLM_API_KEY", raising=False)
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        resolved = client._resolve_route("any_namespace")
        assert resolved.api_key is None, (
            f"#6 r5 regression: ANTHROPIC_API_KEY must not leak into "
            f"the Ollama client's api_key; got {resolved.api_key!r}"
        )

    def test_anthropic_provider_uses_anthropic_api_key_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression safety: when provider=anthropic, the
        ANTHROPIC_API_KEY fallback still applies (that's the whole
        point of the provider-specific env var)."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-legitimate")
        monkeypatch.delenv("RESUME_BUILDER_LLM_API_KEY", raising=False)
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        resolved = client._resolve_route("any_namespace")
        assert resolved.api_key == "sk-ant-legitimate"

    def test_explicit_key_env_applies_across_providers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``RESUME_BUILDER_LLM_API_KEY`` is the project-neutral
        operator-explicit knob — applies regardless of provider so
        authenticated Ollama gateways work."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "ollama")
        monkeypatch.setenv("RESUME_BUILDER_LLM_API_KEY", "sk-or-gateway-key")
        # Even with Anthropic key also set, the explicit project-
        # neutral env var wins.
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-used")
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        resolved = client._resolve_route("any_namespace")
        assert resolved.api_key == "sk-or-gateway-key"

    def test_explicit_key_precedence_over_anthropic_key_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even for the anthropic provider, the explicit
        ``RESUME_BUILDER_LLM_API_KEY`` wins over
        ``ANTHROPIC_API_KEY`` — matches pre-r5 precedence."""
        monkeypatch.setenv("RESUME_BUILDER_LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("RESUME_BUILDER_LLM_API_KEY", "sk-ant-explicit")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fallback")
        monkeypatch.setenv("RESUME_BUILDER_LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
        client = LLMClient.from_env()
        resolved = client._resolve_route("any_namespace")
        assert resolved.api_key == "sk-ant-explicit"


class TestOllamaMaxTokensPayload:
    """PR #6 r2 Copilot catch: an Ollama route with ``max_tokens``
    override must forward the cap in the outgoing request payload,
    not just disambiguate the cache key. Field stays absent when the
    route didn't set max_tokens — preserves pre-#5 outgoing-request
    shape for every existing caller."""

    def _capture_ollama_payload(
        self,
        *,
        tmp_path: Path,
        routes: dict[str, NamespaceRoute] | None,
        namespace: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> dict[str, object]:
        """Dispatch an Ollama request against a mock ``urlopen`` that
        captures the POST body and returns a canned chat-completions
        response. Returns the captured payload as a parsed dict so
        the caller can assert field presence / value."""
        import json as _json
        from io import BytesIO

        import llm_client_kit.client as kit

        captured: dict[str, object] = {}

        class _FakeResponse:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        def _fake_urlopen(req: object, timeout: float) -> _FakeResponse:
            # Capture outgoing payload for assertion.
            data = getattr(req, "data", b"")
            if data:
                captured.update(_json.loads(data))
            body = _json.dumps(
                {"choices": [{"message": {"content": '{"ok": true}'}}]}
            ).encode("utf-8")
            return _FakeResponse(body)

        monkeypatch.setattr(kit, "urlopen", _fake_urlopen)
        client = _make_client(namespace_routes=routes, tmp_path=tmp_path)
        client.complete_json(
            namespace=namespace,
            system_prompt="system",
            user_payload={"a": 1},
        )
        return captured

    def test_route_max_tokens_forwarded_in_ollama_payload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A route with ``max_tokens=32`` must cause the outgoing
        Ollama request body to include ``max_tokens: 32``."""
        routes = {
            "capped": NamespaceRoute(
                provider=PROVIDER_OLLAMA, model="llama3.2:3b", max_tokens=32
            ),
        }
        payload = self._capture_ollama_payload(
            tmp_path=tmp_path,
            routes=routes,
            namespace="capped",
            monkeypatch=monkeypatch,
        )
        assert payload.get("max_tokens") == 32, (
            f"#6 r2 regression: Ollama payload must carry the route's "
            f"max_tokens override; got {payload!r}"
        )

    def test_unrouted_ollama_payload_omits_max_tokens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Backward compat: an un-routed Ollama call must NOT include
        ``max_tokens`` in the outgoing payload (preserves pre-#5
        request shape)."""
        payload = self._capture_ollama_payload(
            tmp_path=tmp_path,
            routes=None,
            namespace="unrouted",
            monkeypatch=monkeypatch,
        )
        assert "max_tokens" not in payload, (
            f"backward-compat: unrouted Ollama calls must not gain a "
            f"max_tokens field in the outgoing payload; got {payload!r}"
        )

    def test_route_without_max_tokens_override_omits_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Backward compat: a route that only overrides provider /
        model (not max_tokens) must NOT send a max_tokens field in
        the outgoing payload — the route 'inherits' the client
        default cap but doesn't force it into the request."""
        routes = {
            "no_cap": NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.2:3b"),
        }
        payload = self._capture_ollama_payload(
            tmp_path=tmp_path,
            routes=routes,
            namespace="no_cap",
            monkeypatch=monkeypatch,
        )
        assert "max_tokens" not in payload, (
            "routes without max_tokens override must preserve pre-#5 "
            "payload shape (no max_tokens field)"
        )


class TestApiKeyProviderIsolation:
    """PR #6 r4 Copilot catch: api_key must NOT be inherited across
    providers in ``_resolve_route``. A cross-provider route would
    otherwise carry the client-default provider's credential into
    the route's ``_ResolvedRoute`` — semantically wrong and a
    latent credential-leak risk once the Ollama path forwards
    Authorization headers (which it now does, see
    ``TestOllamaAuthorizationHeader``)."""

    def test_cross_provider_route_does_not_inherit_api_key(
        self, tmp_path: Path
    ) -> None:
        """Anthropic-default client with sk-ant-... + Ollama route
        (no api_key set) must resolve to Ollama provider with
        api_key=None, NOT the Anthropic key."""
        client = LLMClient(
            endpoint="https://api.anthropic.com/v1/messages",
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-should-not-leak",
            namespace_routes={
                "judge": NamespaceRoute(provider=PROVIDER_OLLAMA, model="llama3.2:3b"),
            },
        )
        resolved = client._resolve_route("judge")
        assert resolved.provider == "ollama"
        assert resolved.api_key is None, (
            f"#6 r4 regression: Anthropic key must not leak into "
            f"cross-provider Ollama route; got {resolved.api_key!r}"
        )

    def test_same_provider_route_inherits_api_key(self, tmp_path: Path) -> None:
        """Anthropic-default client + Anthropic route (no api_key
        set) correctly inherits the client's api_key."""
        client = LLMClient(
            endpoint="https://api.anthropic.com/v1/messages",
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-shared",
            namespace_routes={
                "haiku": NamespaceRoute(
                    provider=PROVIDER_ANTHROPIC,
                    model="claude-haiku-4-5-20251001",
                ),
            },
        )
        resolved = client._resolve_route("haiku")
        assert resolved.provider == "anthropic"
        # Same-provider route inherits client's api_key when its
        # own is None — same-provider is the one case where
        # inheriting a credential makes sense.
        assert resolved.api_key == "sk-ant-shared"

    def test_route_api_key_override_wins(self, tmp_path: Path) -> None:
        """A route that sets its own api_key uses that key
        regardless of provider match. This path is how a route
        authenticates against a different Anthropic account
        (multiple keys) or a different Ollama gateway."""
        client = LLMClient(
            endpoint="https://api.anthropic.com/v1/messages",
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-default",
            namespace_routes={
                "special": NamespaceRoute(
                    provider=PROVIDER_ANTHROPIC,
                    model="claude-haiku-4-5-20251001",
                    api_key="sk-ant-override",
                ),
            },
        )
        resolved = client._resolve_route("special")
        assert resolved.api_key == "sk-ant-override"

    def test_same_provider_different_endpoint_does_not_inherit_api_key(
        self, tmp_path: Path
    ) -> None:
        """PR #6 r7 Copilot catch: credential inheritance must gate
        on BOTH provider AND effective-endpoint. A client
        authenticated against gateway A with a route to gateway B
        (same Ollama provider, different endpoints, no route key)
        must NOT inherit the gateway-A key — otherwise r4's
        Bearer-forwarding would ship it to gateway B."""
        client = LLMClient(
            endpoint="https://gateway-a.example.com/v1/chat/completions",
            model="llama3.1:8b",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_OLLAMA,
            api_key="sk-gateway-a-key",
            namespace_routes={
                "to_b": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    endpoint="https://gateway-b.example.com/v1/chat/completions",
                ),
            },
        )
        resolved = client._resolve_route("to_b")
        assert resolved.endpoint == "https://gateway-b.example.com/v1/chat/completions"
        assert resolved.api_key is None, (
            f"#6 r7 regression: same-provider cross-endpoint route "
            f"must not inherit the source-endpoint api_key; got "
            f"{resolved.api_key!r}"
        )

    def test_same_provider_same_endpoint_still_inherits_api_key(
        self, tmp_path: Path
    ) -> None:
        """Regression safety: same-provider + same-endpoint (route
        changes only model / max_tokens) still inherits the client's
        api_key — that's the normal 'route to a different model on
        the same authenticated gateway' case."""
        client = LLMClient(
            endpoint="https://gateway.example.com/v1/chat/completions",
            model="llama3.1:8b",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_OLLAMA,
            api_key="sk-gateway-key",
            namespace_routes={
                "small_model": NamespaceRoute(
                    provider=PROVIDER_OLLAMA, model="llama3.2:3b"
                ),
            },
        )
        resolved = client._resolve_route("small_model")
        assert resolved.endpoint == "https://gateway.example.com/v1/chat/completions"
        assert resolved.api_key == "sk-gateway-key"

    def test_cross_provider_route_with_own_api_key_uses_its_own(
        self, tmp_path: Path
    ) -> None:
        """Ollama route that targets an authenticated gateway sets
        its own api_key — must be used, not the client's Anthropic
        key."""
        client = LLMClient(
            endpoint="https://api.anthropic.com/v1/messages",
            model="claude-sonnet-4-6",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_ANTHROPIC,
            api_key="sk-ant-default",
            namespace_routes={
                "gateway": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    endpoint="https://openrouter.ai/api/v1/chat/completions",
                    api_key="sk-or-gateway-key",
                ),
            },
        )
        resolved = client._resolve_route("gateway")
        assert resolved.api_key == "sk-or-gateway-key"


class TestOllamaAuthorizationHeader:
    """PR #6 r4 Copilot catch: authenticated Ollama-compat gateways
    (LiteLLM, OpenRouter, Helicone, etc.) need the route's api_key
    forwarded as a Bearer token. Local Ollama ignores Authorization
    headers so the forwarding is harmless for unauthenticated local
    setups; the header is omitted entirely when no key is present
    to keep the pre-r4 request shape."""

    def _capture_ollama_headers(
        self,
        *,
        tmp_path: Path,
        routes: dict[str, NamespaceRoute] | None,
        namespace: str,
        monkeypatch: pytest.MonkeyPatch,
        client_api_key: str | None = None,
    ) -> dict[str, str]:
        """Dispatch an Ollama request against a mock ``urlopen`` that
        captures the request headers. Returns the captured headers
        (as a plain dict) for assertion."""
        import json as _json

        import llm_client_kit.client as kit

        captured_headers: dict[str, str] = {}

        class _FakeResponse:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        def _fake_urlopen(req: object, timeout: float) -> _FakeResponse:
            # urllib.request.Request exposes headers via .header_items()
            for name, value in req.header_items():
                captured_headers[name] = value
            body = _json.dumps(
                {"choices": [{"message": {"content": '{"ok": true}'}}]}
            ).encode("utf-8")
            return _FakeResponse(body)

        monkeypatch.setattr(kit, "urlopen", _fake_urlopen)
        client = LLMClient(
            endpoint="http://localhost:11434/v1/chat/completions",
            model="llama3.1:8b",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_OLLAMA,
            api_key=client_api_key,
            namespace_routes=routes,
        )
        client.complete_json(
            namespace=namespace,
            system_prompt="system",
            user_payload={"a": 1},
        )
        return captured_headers

    def test_route_api_key_forwarded_as_bearer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A route with api_key set forwards Authorization: Bearer
        in the outgoing Ollama request."""
        routes = {
            "gateway": NamespaceRoute(
                provider=PROVIDER_OLLAMA,
                model="llama3.2:3b",
                api_key="sk-or-test-key",
            ),
        }
        headers = self._capture_ollama_headers(
            tmp_path=tmp_path,
            routes=routes,
            namespace="gateway",
            monkeypatch=monkeypatch,
        )
        # urllib normalizes header names to Title-Case.
        assert headers.get("Authorization") == "Bearer sk-or-test-key", (
            f"#6 r4 regression: Ollama request must forward route "
            f"api_key as Bearer; got headers: {headers!r}"
        )

    def test_no_api_key_omits_authorization_header(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Backward compat: unrouted / unauthenticated Ollama
        requests omit the Authorization header entirely. Preserves
        pre-r4 request shape for every existing local-Ollama
        caller."""
        headers = self._capture_ollama_headers(
            tmp_path=tmp_path,
            routes=None,
            namespace="local",
            monkeypatch=monkeypatch,
            client_api_key=None,
        )
        assert "Authorization" not in headers, (
            f"backward compat: unauthenticated Ollama requests must "
            f"not add an Authorization header; got {headers!r}"
        )

    def test_authorization_header_is_unredirected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#6 r6 Copilot catch: urllib's default redirect handler
        forwards normal headers (including Authorization) to
        redirected origins — a cross-origin 3xx from an
        authenticated Ollama gateway would leak the Bearer key to
        the new host.

        Fix: Authorization is added via ``add_unredirected_header``,
        so it lives in ``req.unredirected_hdrs`` (sent on the
        initial request) but NOT in ``req.headers`` (which the
        redirect handler copies when constructing the redirected
        request).

        Verify: capture the outgoing ``Request`` object and assert:
        - ``header_items()`` contains Authorization (initial request
          carries it)
        - ``headers`` dict does NOT contain Authorization (redirect
          handler would not copy it)
        - ``unredirected_hdrs`` contains Authorization (the correct
          storage)
        """
        import json as _json

        import llm_client_kit.client as kit

        captured_req: dict[str, object] = {}

        class _FakeResponse:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        def _fake_urlopen(req: object, timeout: float) -> _FakeResponse:
            captured_req["request"] = req
            body = _json.dumps(
                {"choices": [{"message": {"content": '{"ok": true}'}}]}
            ).encode("utf-8")
            return _FakeResponse(body)

        monkeypatch.setattr(kit, "urlopen", _fake_urlopen)
        client = LLMClient(
            endpoint="https://gateway.example.com/v1/chat/completions",
            model="llama3.1:8b",
            cache_dir=tmp_path / ".llm_cache",
            fixture_mode=False,
            provider=PROVIDER_OLLAMA,
            api_key=None,
            namespace_routes={
                "gateway": NamespaceRoute(
                    provider=PROVIDER_OLLAMA,
                    model="llama3.2:3b",
                    api_key="sk-or-sensitive",
                ),
            },
        )
        client.complete_json(
            namespace="gateway",
            system_prompt="system",
            user_payload={"a": 1},
        )

        req = captured_req["request"]
        # header_items() includes BOTH headers and unredirected_hdrs,
        # so the Authorization is present on the initial outgoing
        # request (the gateway receives it).
        assert any(name == "Authorization" for name, _ in req.header_items()), (
            "Authorization must be on the initial outgoing request"
        )
        # But headers (the redirect-propagated dict) does NOT
        # contain it — the redirect handler won't leak it to a
        # different origin.
        assert "Authorization" not in dict(req.headers), (
            f"#6 r6 regression: Authorization must not be in req.headers "
            f"(which the redirect handler copies to redirected origins); "
            f"got {dict(req.headers)!r}"
        )
        # Confirm it's in the correct storage.
        assert "Authorization" in dict(req.unredirected_hdrs)


class TestCacheFileProvenance:
    """PR #6 r3 Copilot catch: cache file metadata must reflect the
    actual route that produced the response, not the client
    defaults. Cache correctness was unaffected (key uses route
    values, read ignores metadata), but cache-file provenance was
    wrong for routed entries — a reviewer looking at a cache file
    for a routed response would see the client's default model
    instead of the route's model."""

    def _run_capture_cache_file(
        self,
        *,
        tmp_path: Path,
        routes: dict[str, NamespaceRoute] | None,
        namespace: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> dict[str, object]:
        """Dispatch through a mocked urlopen so a real cache file
        gets written, then parse + return its payload for assertion."""
        import json as _json

        import llm_client_kit.client as kit

        class _FakeResponse:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        def _fake_urlopen(req: object, timeout: float) -> _FakeResponse:
            body = _json.dumps(
                {"choices": [{"message": {"content": '{"ok": true}'}}]}
            ).encode("utf-8")
            return _FakeResponse(body)

        monkeypatch.setattr(kit, "urlopen", _fake_urlopen)
        client = _make_client(namespace_routes=routes, tmp_path=tmp_path)
        client.complete_json(
            namespace=namespace,
            system_prompt="system",
            user_payload={"a": 1},
        )
        # Find the cache file — tmp_path/.llm_cache/llm_response_*.json
        cache_dir = tmp_path / ".llm_cache"
        cache_files = list(cache_dir.glob("llm_response_*.json"))
        assert len(cache_files) == 1, (
            f"expected exactly one cache file; got {cache_files}"
        )
        return _json.loads(cache_files[0].read_text("utf-8"))

    def test_routed_cache_file_records_route_model_and_endpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#6 r3 regression: cache file metadata must carry the
        route's model + endpoint, not the client's defaults."""
        routes = {
            "judge": NamespaceRoute(
                provider=PROVIDER_OLLAMA,
                model="llama3.2:3b",
                endpoint="http://custom:11434/v1/chat/completions",
            ),
        }
        payload = self._run_capture_cache_file(
            tmp_path=tmp_path,
            routes=routes,
            namespace="judge",
            monkeypatch=monkeypatch,
        )
        assert payload["model"] == "llama3.2:3b", (
            f"#6 r3: cache file must record the ROUTE's model, "
            f"not the client default; got {payload!r}"
        )
        assert payload["endpoint"] == "http://custom:11434/v1/chat/completions"
        # Provider also recorded for full provenance.
        assert payload.get("provider") == "ollama"

    def test_routed_cache_file_records_max_tokens_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When a route sets max_tokens, the cache file records the
        override as provenance context."""
        routes = {
            "capped": NamespaceRoute(
                provider=PROVIDER_OLLAMA, model="llama3.2:3b", max_tokens=32
            ),
        }
        payload = self._run_capture_cache_file(
            tmp_path=tmp_path,
            routes=routes,
            namespace="capped",
            monkeypatch=monkeypatch,
        )
        assert payload.get("max_tokens_override") == 32

    def test_unrouted_cache_file_records_client_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unrouted call records the client's defaults. ``provider``
        is now included unconditionally as useful provenance;
        ``max_tokens_override`` stays absent when no route override.

        Cache reads ignore all metadata beyond ``content``, so the
        added ``provider`` field doesn't break pre-r3 cached-file
        compatibility — readers skip unknown fields."""
        payload = self._run_capture_cache_file(
            tmp_path=tmp_path,
            routes=None,
            namespace="unrouted",
            monkeypatch=monkeypatch,
        )
        assert payload["model"] == "llama3.1:8b"
        assert payload["endpoint"] == "http://localhost:11434/v1/chat/completions"
        # Provider is present (useful metadata, cheap to always
        # write) but max_tokens_override stays absent when there's
        # no route-level override.
        assert payload.get("provider") == "ollama"
        assert "max_tokens_override" not in payload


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
