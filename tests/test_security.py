"""Exposure controls: API-key auth, read-only demo mode, CORS and rate limiting.

These are the checks standing between a public deployment and an open delete
button, so they are tested at the HTTP boundary rather than by calling helpers
directly.
"""

from __future__ import annotations

import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.api.deps import API_KEY_HEADER, RateLimiter, limit_ask, rate_limiter
from app.config import Settings, get_settings
from app.main import create_app

KEY = "s3cret-demo-token"

WRITE_ENDPOINTS = [
    ("post", "/api/v1/ingest/text", {"source_uri": "a.md", "text": "hello"}),
    ("post", "/api/v1/ingest/documents", {"path": "data/docs"}),
    ("post", "/api/v1/ingest/tables", {}),
    ("get", "/api/v1/ingest/tables", None),
    ("post", "/api/v1/ingest/tables/preview", {"table": "orders"}),
    ("delete", "/api/v1/ingest/documents", None),
    ("get", "/api/v1/admin/stats", None),
    ("get", "/api/v1/admin/catalog/orders", None),
    ("post", "/api/v1/admin/sql/validate", {"sql": "SELECT 1"}),
    ("post", "/api/v1/admin/maintenance/reset", {}),
]

READ_ENDPOINTS = [
    ("get", "/api/v1/health/live"),
    ("get", "/api/v1/sources"),
    ("get", "/api/v1/traces"),
    ("get", "/api/v1/traces/metrics"),
]


def make_settings(**overrides) -> Settings:
    base = {
        "environment": "test",
        "openai_api_key": "sk-test-not-a-real-key",
        "api_key": KEY,
        "rate_limit_enabled": False,
    }
    base.update(overrides)
    return Settings(**base)


def client_for(settings: Settings) -> TestClient:
    app = create_app(settings)
    # Settings must be injected twice over: construction-time for CORS and router
    # mounting, and as a dependency override for auth/rate-limit resolution.
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def call(client: TestClient, method: str, path: str, body=None, headers=None):
    """Issue any verb uniformly - TestClient.get() does not accept a json kwarg."""
    return client.request(method, path, json=body, headers=headers)


def _fake_request(ip: str = "203.0.113.9", headers: dict | None = None) -> Request:
    """Minimal ASGI request for exercising dependencies without a live socket."""
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/ask",
            "raw_path": b"/api/v1/ask",
            "query_string": b"",
            "root_path": "",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": (ip, 51234),
            "headers": raw,
        }
    )


# --------------------------------------------------------------------------- #
# auth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("method", "path", "body"), WRITE_ENDPOINTS)
def test_write_endpoints_reject_missing_key(method: str, path: str, body) -> None:
    client = client_for(make_settings())
    response = call(client, method, path, body)
    assert response.status_code == 401, f"{method} {path} was not protected"
    assert response.json()["error"] == "unauthorized"


@pytest.mark.parametrize(("method", "path", "body"), WRITE_ENDPOINTS)
def test_write_endpoints_reject_wrong_key(method: str, path: str, body) -> None:
    client = client_for(make_settings())
    response = call(client, method, path, body, headers={API_KEY_HEADER: "wrong"})
    assert response.status_code == 401


def test_write_endpoints_accept_the_configured_key() -> None:
    """A correct key must get past auth and fail later (or succeed), never 401/403."""
    client = client_for(make_settings())
    response = call(
        client,
        "post",
        "/api/v1/admin/sql/validate",
        {"sql": "SELECT * FROM business.orders LIMIT 5"},
        headers={API_KEY_HEADER: KEY},
    )
    assert response.status_code not in (401, 403)
    assert response.status_code == 200
    assert response.json()["ok"] is True


@pytest.mark.parametrize(("method", "path"), READ_ENDPOINTS)
def test_read_endpoints_stay_open_without_key(method: str, path: str) -> None:
    """Readers are the demo's whole point; they must not require a token."""
    client = client_for(make_settings())
    response = getattr(client, method)(path)
    assert response.status_code != 401


def test_write_endpoints_open_when_no_key_configured() -> None:
    """Local development keeps working with no token, for better or worse.

    Uses the offline SQL guard endpoint: an open route that still does no I/O,
    so the test cannot accidentally reach a database or a model provider.
    """
    client = client_for(make_settings(api_key=""))
    response = call(
        client,
        "post",
        "/api/v1/admin/sql/validate",
        {"sql": "SELECT * FROM business.orders LIMIT 5"},
    )
    assert response.status_code == 200


def test_security_scheme_is_documented_in_openapi() -> None:
    """Without this, Swagger has no Authorize button and the token is undiscoverable."""
    spec = create_app(make_settings()).openapi()
    schemes = spec["components"]["securitySchemes"]
    assert "APIKeyHeader" in schemes
    assert schemes["APIKeyHeader"]["in"] == "header"
    reset_op = spec["paths"]["/api/v1/admin/maintenance/reset"]["post"]
    assert reset_op["security"]
    # Readers must not be marked as requiring the key.
    assert not spec["paths"]["/api/v1/health/live"]["get"].get("security")


# --------------------------------------------------------------------------- #
# read-only demo mode
# --------------------------------------------------------------------------- #
def test_read_only_mode_does_not_mount_write_routers() -> None:
    client = client_for(make_settings(demo_read_only=True))
    paths = TestClient(client.app).app.openapi()["paths"]
    assert not any("/ingest/" in p for p in paths)
    assert not any("/admin/" in p for p in paths)
    # And they are genuinely unreachable, not merely undocumented.
    assert (
        call(client, "post", "/api/v1/ingest/text", {"source_uri": "a", "text": "b"}).status_code
        == 404
    )
    assert call(client, "post", "/api/v1/admin/maintenance/reset", {}).status_code == 404


def test_read_only_mode_keeps_the_query_surface() -> None:
    client = client_for(make_settings(demo_read_only=True))
    assert client.get("/api/v1/health/live").status_code == 200
    assert client.get("/api/v1/sources").status_code == 200


# --------------------------------------------------------------------------- #
# production exposure guard
# --------------------------------------------------------------------------- #
def test_prod_without_api_key_is_refused() -> None:
    with pytest.raises(RuntimeError, match="API_KEY"):
        make_settings(environment="prod", api_key="").require_safe_exposure()


def test_prod_with_wildcard_cors_is_refused() -> None:
    with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
        make_settings(environment="prod", cors_origins=["*"]).require_safe_exposure()


def test_prod_read_only_needs_no_key() -> None:
    """Read-only mode has no write surface, so it is safe to expose without a token."""
    make_settings(environment="prod", api_key="", demo_read_only=True).require_safe_exposure()


def test_prod_with_key_and_explicit_origins_passes() -> None:
    make_settings(
        environment="prod",
        cors_origins=["https://example.github.io"],
    ).require_safe_exposure()


def test_local_is_never_blocked() -> None:
    make_settings(environment="local", api_key="", cors_origins=["*"]).require_safe_exposure()


# --------------------------------------------------------------------------- #
# CORS
# --------------------------------------------------------------------------- #
def test_cors_is_not_wildcard_by_default() -> None:
    assert make_settings().cors_origins == []


def test_cors_preflight_allows_a_configured_origin() -> None:
    client = client_for(make_settings(cors_origins=["https://example.github.io"]))
    response = client.options(
        "/api/v1/ask",
        headers={
            "Origin": "https://example.github.io",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "https://example.github.io"


def test_cors_does_not_allow_an_unlisted_origin() -> None:
    client = client_for(make_settings(cors_origins=["https://example.github.io"]))
    response = client.options(
        "/api/v1/ask",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in response.headers


# --------------------------------------------------------------------------- #
# rate limiting
# --------------------------------------------------------------------------- #
def test_limiter_blocks_past_the_limit() -> None:
    limiter = RateLimiter(limit=2, window_seconds=60)
    limiter.configure(2, 60)
    limiter.check("client")
    limiter.check("client")
    with pytest.raises(Exception) as excinfo:
        limiter.check("client")
    assert getattr(excinfo.value, "status_code", None) == 429


def test_limiter_isolates_clients() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("a")
    limiter.check("b")  # a different client must not inherit a's usage
    with pytest.raises(HTTPException) as excinfo:
        limiter.check("a")
    assert excinfo.value.status_code == 429


def test_limiter_window_slides() -> None:
    limiter = RateLimiter(limit=1, window_seconds=0.05)
    limiter.check("a")
    with pytest.raises(HTTPException) as excinfo:
        limiter.check("a")
    assert excinfo.value.status_code == 429
    time.sleep(0.06)
    limiter.check("a")  # the old hit has aged out


def test_repeated_configure_does_not_reset_counters() -> None:
    """Re-applying the same settings must not hand a client a fresh allowance."""
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("a")
    limiter.configure(1, 60)
    with pytest.raises(HTTPException) as excinfo:
        limiter.check("a")
    assert excinfo.value.status_code == 429


def test_ask_route_wires_in_the_rate_limiter() -> None:
    """The limiter must be a declared dependency, not an afterthought in the body."""
    from app.api import routes_query

    route = next(r for r in routes_query.router.routes if getattr(r, "path", "") == "/ask")
    assert limit_ask in {d.call for d in route.dependant.dependencies}


def test_ask_is_throttled_after_the_limit() -> None:
    settings = make_settings(rate_limit_enabled=True, ask_rate_limit_per_minute=2)
    rate_limiter.reset()
    request = _fake_request()

    limit_ask(request, settings)
    limit_ask(request, settings)
    with pytest.raises(HTTPException) as excinfo:
        limit_ask(request, settings)
    assert excinfo.value.status_code == 429
    assert "Retry-After" in excinfo.value.headers
    rate_limiter.reset()


def test_throttling_is_per_client_ip() -> None:
    settings = make_settings(rate_limit_enabled=True, ask_rate_limit_per_minute=1)
    rate_limiter.reset()
    limit_ask(_fake_request(ip="198.51.100.7"), settings)
    # A different visitor must not inherit the first one's usage.
    limit_ask(_fake_request(ip="198.51.100.8"), settings)
    with pytest.raises(HTTPException):
        limit_ask(_fake_request(ip="198.51.100.7"), settings)
    rate_limiter.reset()


def test_rate_limiting_can_be_disabled() -> None:
    settings = make_settings(rate_limit_enabled=False, ask_rate_limit_per_minute=1)
    rate_limiter.reset()
    for _ in range(5):
        limit_ask(_fake_request(), settings)
    rate_limiter.reset()


def test_zero_limit_disables_throttling() -> None:
    settings = make_settings(rate_limit_enabled=True, ask_rate_limit_per_minute=0)
    rate_limiter.reset()
    for _ in range(5):
        limit_ask(_fake_request(), settings)
    rate_limiter.reset()


# --------------------------------------------------------------------------- #
# OpenRouter / gateway client wiring
# --------------------------------------------------------------------------- #
def test_attribution_headers_are_built_from_config() -> None:
    settings = make_settings(app_url="https://demo.example", app_title="BI RAG Demo")
    assert settings.client_headers == {
        "HTTP-Referer": "https://demo.example",
        "X-Title": "BI RAG Demo",
    }


def test_no_attribution_headers_when_unset() -> None:
    assert make_settings().client_headers == {}


def test_embeddings_fall_back_to_the_chat_endpoint() -> None:
    settings = make_settings(openai_base_url="https://openrouter.ai/api/v1")
    assert settings.embedding_client_base_url == "https://openrouter.ai/api/v1"
    assert settings.embedding_client_api_key.get_secret_value() == "sk-test-not-a-real-key"


def test_embeddings_can_use_a_different_provider() -> None:
    """Chat via a gateway, embeddings straight from OpenAI - or any mix."""
    settings = make_settings(
        openai_base_url="https://openrouter.ai/api/v1",
        embedding_base_url="https://api.openai.com/v1",
        embedding_api_key="sk-embeddings-only",
    )
    assert settings.embedding_client_base_url == "https://api.openai.com/v1"
    assert settings.embedding_client_api_key.get_secret_value() == "sk-embeddings-only"
    assert settings.openai_api_key.get_secret_value() == "sk-test-not-a-real-key"
