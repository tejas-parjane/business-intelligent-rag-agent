"""API surface: routing, status codes, and error handling without a database.

These exercise the HTTP contract only. Nothing here should need a live database
or an API key, because a request that fails for infrastructure reasons must still
produce a well-formed response rather than an unhandled exception.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    # raise_server_exceptions=False so a 500 is observable as a response
    # instead of propagating out of the test.
    return TestClient(app, raise_server_exceptions=False)


# --------------------------------------------------------------------------- #
# app wiring
# --------------------------------------------------------------------------- #
def test_create_app_is_factory() -> None:
    assert create_app() is not None


def test_openapi_schema_is_generated(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for expected in (
        "/api/v1/ask",
        "/api/v1/health",
        "/api/v1/ingest/documents",
        "/api/v1/sources",
        "/api/v1/traces",
        "/api/v1/admin/stats",
    ):
        assert expected in paths, f"{expected} is missing from the schema"


def test_root_advertises_docs_and_health(client: TestClient) -> None:
    body = client.get("/").json()
    assert body["docs"] == "/docs"
    assert body["health"].startswith("/api/v1/health")


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #
def test_liveness_needs_no_dependencies(client: TestClient) -> None:
    response = client.get("/api/v1/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness_reports_component_status(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code in (200, 503)
    body = response.json()
    assert "status" in body
    assert "database" in body
    assert "llm" in body


def test_readiness_reports_not_ready_without_a_database(client: TestClient) -> None:
    # The contract that matters: a missing dependency must not be reported as
    # ready, and the per-component detail must be present for an operator.
    response = client.get("/api/v1/health")
    body = response.json()
    assert response.status_code == 503
    assert body["status"] != "ok"
    assert body["database"].startswith(("unreachable", "auth_failed", "missing_database", "error"))


def test_health_does_not_leak_driver_internals(client: TestClient) -> None:
    """The health endpoint is unauthenticated and probe-visible.

    A raw psycopg exception exposes internal hostnames, ports, server versions
    and connection diagnostics to anyone who can reach the port, so none of it
    may appear in the response body. The masked DSN is checked separately, since
    it is deliberately included.
    """
    from app.config import get_settings

    body = client.get("/api/v1/health").text.lower()
    masked = get_settings().masked_dsn().lower()
    body_without_dsn = body.replace(masked, "")

    for leak in (
        "operationalerror",
        "traceback",
        "connection attempts failed",
        "background on this error",
        "sqlalche.me",
        "hostaddr",
        "fatal:",
    ):
        assert leak not in body_without_dsn, f"health response leaks {leak!r}"


def test_health_never_exposes_the_password(client: TestClient) -> None:
    from app.config import get_settings

    secret = get_settings().postgres_password.get_secret_value()
    if secret:
        assert secret not in client.get("/api/v1/health").text


# --------------------------------------------------------------------------- #
# request validation
# --------------------------------------------------------------------------- #
def test_ask_rejects_empty_question(client: TestClient) -> None:
    assert client.post("/api/v1/ask", json={"question": ""}).status_code == 422


def test_ask_rejects_missing_question(client: TestClient) -> None:
    assert client.post("/api/v1/ask", json={}).status_code == 422


def test_ask_rejects_wrong_type(client: TestClient) -> None:
    assert client.post("/api/v1/ask", json={"question": 12345}).status_code == 422


def test_ask_rejects_top_k_out_of_range(client: TestClient) -> None:
    response = client.post("/api/v1/ask", json={"question": "hi", "top_k": 0})
    assert response.status_code == 422


def test_ask_rejects_alpha_out_of_range(client: TestClient) -> None:
    response = client.post("/api/v1/ask", json={"question": "hi", "alpha": 5})
    assert response.status_code == 422


def test_ingest_text_requires_a_body(client: TestClient) -> None:
    assert client.post("/api/v1/ingest/text", json={}).status_code == 422


def test_unknown_route_is_404(client: TestClient) -> None:
    assert client.get("/api/v1/nope").status_code == 404


def test_method_not_allowed(client: TestClient) -> None:
    assert client.get("/api/v1/ask").status_code == 405


# --------------------------------------------------------------------------- #
# guards exposed over HTTP
# --------------------------------------------------------------------------- #
def test_admin_sql_validate_allows_a_safe_query(client: TestClient) -> None:
    response = client.post(
        "/api/v1/admin/sql/validate",
        json={"sql": "SELECT order_id, total FROM business.orders LIMIT 10"},
    )
    assert response.status_code == 200
    assert response.json()["ok"] is True


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM business.orders",
        "SELECT * FROM pg_authid LIMIT 1",
        "SELECT * FROM business.orders LIMIT 1; DROP TABLE business.orders",
    ],
)
def test_admin_sql_validate_blocks_unsafe_queries(client: TestClient, sql: str) -> None:
    body = client.post("/api/v1/admin/sql/validate", json={"sql": sql}).json()
    assert body["ok"] is False
    assert body["reason"]


def test_guard_self_test_endpoint_passes(client: TestClient) -> None:
    body = client.get("/api/v1/admin/guard/self-test").json()
    assert body["all_blocked"] is True


# --------------------------------------------------------------------------- #
# destructive operations
# --------------------------------------------------------------------------- #
def test_reset_requires_confirmation(client: TestClient) -> None:
    assert client.post("/api/v1/admin/maintenance/reset").status_code == 400


# --------------------------------------------------------------------------- #
# observability
# --------------------------------------------------------------------------- #
def test_every_response_carries_a_trace_id(client: TestClient) -> None:
    assert "x-trace-id" in {k.lower() for k in client.get("/api/v1/health/live").headers}


def test_trace_ids_differ_between_requests(client: TestClient) -> None:
    first = client.get("/api/v1/health/live").headers.get("x-trace-id")
    second = client.get("/api/v1/health/live").headers.get("x-trace-id")
    assert first and second and first != second


def test_404_body_is_structured(client: TestClient) -> None:
    body = client.get("/api/v1/nope").json()
    assert "detail" in body
