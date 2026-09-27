"""Contract tests for the static demo client in ``web/``.

The frontend has no unit tests, so these assert the contract it depends on:
the field names and status codes ``web/app.js`` reads. If an API field is
renamed, these fail before the demo silently renders "undefined" in public.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.config import Settings
from app.main import create_app

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def web_file(name: str) -> str:
    return (WEB_DIR / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client_js() -> str:
    return web_file("app.js")


@pytest.fixture(scope="module")
def client_code(client_js: str) -> str:
    return strip_js_comments(client_js)


def test_frontend_files_exist() -> None:
    for name in ("index.html", "styles.css", "app.js", "config.js", ".nojekyll"):
        assert (WEB_DIR / name).exists(), f"web/{name} is missing"


def test_assets_are_referenced_relatively() -> None:
    """Project pages are served from /<repo>/, so absolute paths would 404."""
    html = web_file("index.html")
    assert 'href="./styles.css"' in html
    assert 'src="./config.js"' in html
    assert 'src="./app.js"' in html
    assert 'src="/app.js"' not in html


def strip_js_comments(source: str) -> str:
    """Remove /* */ and // comments so prose cannot satisfy a code assertion."""
    without_blocks = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"^\s*//.*$", "", without_blocks, flags=re.MULTILINE)


def test_frontend_never_uses_innerhtml(client_js: str) -> None:
    """Answers quote ingested documents; innerHTML would be an XSS hole."""
    code = strip_js_comments(client_js)
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in code, f"web/app.js uses {unsafe}; use textContent instead"


def test_frontend_sends_the_api_key_header(client_code: str) -> None:
    assert '"X-API-Key"' in client_code


def test_frontend_normalises_the_api_version_prefix(client_code: str) -> None:
    """Users paste either the origin or the full /api/v1 path."""
    assert "/api/v1" in client_code
    assert re.search(r"api\\/v\\d\+", client_code)


# --------------------------------------------------------------------------- #
# The response contract the client renders
# --------------------------------------------------------------------------- #
def test_ask_response_exposes_every_field_the_client_reads(client_code: str) -> None:
    spec = create_app(Settings(environment="test", openai_api_key="sk-test")).openapi()
    schema_ref = spec["paths"]["/api/v1/ask"]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    assert schema_ref.endswith("AskResponse"), schema_ref

    from app.models.api import AskResponse

    fields = set(AskResponse.model_fields)
    for field in ("answer", "grounded", "citations", "trace_id", "refusal", "sql_statements"):
        assert field in fields, f"AskResponse no longer exposes {field!r}; update web/app.js"
    # And the client really does read each one.
    for field in ("answer", "grounded", "citations", "trace_id", "refusal", "sql_statements"):
        assert f"data.{field}" in client_code, f"web/app.js never reads data.{field}"


def test_citation_fields_the_client_reads_exist(client_code: str) -> None:
    from app.models.domain import Citation

    for field in ("source_uri", "title", "section", "snippet", "citation_id"):
        assert field in Citation.model_fields, f"Citation lost {field!r}; update web/app.js"
        assert f"c.{field}" in client_code, f"web/app.js never reads c.{field}"


def test_client_handles_the_status_codes_the_api_returns(client_code: str) -> None:
    """429 rate limit, 503 unhealthy database, 401 unauthorised."""
    for code in ("429", "503", "401", "403"):
        assert code in client_code, f"web/app.js does not handle HTTP {code}"


def test_health_endpoint_reports_a_status_the_client_can_render() -> None:
    from app.models.api import HealthResponse

    assert "status" in HealthResponse.model_fields
    assert "version" in HealthResponse.model_fields


def test_read_only_demo_keeps_the_endpoints_the_client_needs() -> None:
    """A read-only deployment must still serve everything web/app.js calls."""
    app = create_app(Settings(environment="test", openai_api_key="sk-test", demo_read_only=True))
    paths = app.openapi()["paths"]
    for required in ("/api/v1/ask", "/api/v1/health", "/api/v1/health/live", "/api/v1/sources"):
        assert required in paths, f"read-only mode is missing {required}"


def test_rate_limiter_is_configurable_for_a_public_demo() -> None:
    settings = Settings(environment="test", openai_api_key="sk-test")
    assert settings.rate_limit_enabled is True
    assert settings.ask_rate_limit_per_minute > 0
    # A wildcard CORS default would let any site drive a paid API.
    assert settings.cors_origins == []


# --------------------------------------------------------------------------- #
# Regression: the Pages demo is configured through host env vars, and a list
# field that cannot be read from the environment makes the app fail at import.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://user.github.io", ["https://user.github.io"]),
        (
            "https://user.github.io, https://other.github.io",
            ["https://user.github.io", "https://other.github.io"],
        ),
        (
            '["https://a.github.io","https://b.github.io"]',
            ["https://a.github.io", "https://b.github.io"],
        ),
        ("['https://a.github.io']", ["https://a.github.io"]),
        (
            "[https://a.github.io, https://b.github.io]",
            ["https://a.github.io", "https://b.github.io"],
        ),
        ("", []),
    ],
)
def test_cors_origins_parses_from_an_environment_variable(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[str]
) -> None:
    monkeypatch.setenv("CORS_ORIGINS", raw)
    settings = Settings(environment="test", openai_api_key="sk-test")
    assert settings.cors_origins == expected


def test_prod_env_only_configuration_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exactly the variables a Render/Neon dashboard sets, nothing else."""
    for key, value in {
        "ENVIRONMENT": "prod",
        "DATABASE_URL": "postgresql+psycopg://u:p@host/neon",
        "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
        "OPENAI_API_KEY": "sk-or-test",
        "LLM_MODEL": "openai/gpt-4o-mini",
        "SQL_LLM_MODEL": "openai/gpt-4o-mini",
        "EMBEDDING_BASE_URL": "https://openrouter.ai/api/v1",
        "EMBEDDING_API_KEY": "sk-or-test",
        "EMBEDDING_MODEL": "openai/text-embedding-3-small",
        "DEMO_READ_ONLY": "true",
        "API_KEY": "shared-secret",
        "CORS_ORIGINS": "https://user.github.io",
        "APP_URL": "https://user.github.io",
        "APP_TITLE": "BI RAG Agent",
        "RERANK_MODEL": "",
        "RATE_LIMIT_ENABLED": "true",
        "ASK_RATE_LIMIT_PER_MINUTE": "20",
    }.items():
        monkeypatch.setenv(key, value)

    settings = Settings()
    settings.require_safe_exposure()  # must not raise
    assert settings.cors_origins == ["https://user.github.io"]
    assert settings.demo_read_only is True
    assert settings.embedding_client_base_url == "https://openrouter.ai/api/v1"
    assert settings.embedding_client_api_key.get_secret_value() == "sk-or-test"
    # Attribution headers are what OpenRouter asks API apps to send.
    assert settings.client_headers["HTTP-Referer"] == "https://user.github.io"
    assert settings.client_headers["X-Title"] == "BI RAG Agent"


def test_env_example_only_uses_real_setting_names() -> None:
    """Every name in .env.example must resolve to a real Settings field.

    Guards against a silently-ignored variable, which is how a deployment ends
    up talking to the wrong model or running with CORS it did not intend.
    """
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    documented = {
        line.split("=", 1)[0].strip()
        for line in text.splitlines()
        if "=" in line and not line.strip().startswith("#")
    }
    real = {name.upper() for name in Settings.model_fields}
    unknown = sorted(documented - real)
    assert not unknown, f".env.example documents non-existent settings: {unknown}"


def test_env_example_does_not_ship_a_secret() -> None:
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip().startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() in {"OPENAI_API_KEY", "EMBEDDING_API_KEY", "POSTGRES_PASSWORD", "API_KEY"}:
            assert "your-key" in value or "local_dev" in value or not value, (
                f".env.example looks like it contains a real {key.strip()}"
            )
