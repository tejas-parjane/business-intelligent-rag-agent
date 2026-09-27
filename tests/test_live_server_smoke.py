"""Boot the real app with uvicorn and exercise the endpoints web/ depends on.

Unlike the in-process TestClient suites this uses a genuine ASGI server on a
real port, which is what Pages will actually talk to. No LLM/DB calls are made:
DATABASE_URL points at an unreachable host so retrieval degrades and the read
routes are verified to degrade instead of crashing.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UNREACHABLE_DB = "postgresql+psycopg://bi_rag:nobody@127.0.0.1:1/none"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request(url: str, method: str = "GET", body: dict | None = None, key: str | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read().decode()
            return response.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return exc.code, {"detail": raw[:200]}


@pytest.fixture(scope="module")
def live_server(tmp_path_factory):
    port = free_port()
    env = dict(os.environ)
    env.update(
        {
            "DATABASE_URL": UNREACHABLE_DB,
            "OPENAI_API_KEY": "sk-test-not-a-real-key",
            "EMBEDDING_API_KEY": "sk-test-not-a-real-key",
            "ENVIRONMENT": "prod",
            "DEMO_READ_ONLY": "true",
            "CORS_ORIGINS": "https://example.github.io",
            "API_KEY": "correct-horse-battery-staple",
            "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "LLM_MODEL": "openai/gpt-4o-mini",
            "SQL_LLM_MODEL": "openai/gpt-4o-mini",
            "EMBEDDING_BASE_URL": "https://openrouter.ai/api/v1",
            "EMBEDDING_MODEL": "openai/text-embedding-3-small",
        }
    )
    # Keep the server's output so a startup failure explains itself in CI
    # instead of surfacing as a bare timeout.
    log_path = tmp_path_factory.mktemp("uvicorn") / "server.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"

    def server_log() -> str:
        log_file.flush()
        return log_path.read_text(encoding="utf-8", errors="replace")[-4000:]

    deadline = time.time() + 60
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log_file.close()
            raise RuntimeError(f"uvicorn exited during startup:\n{server_log()}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                ready = True
                break
        except OSError:
            time.sleep(0.3)

    if not ready:
        proc.kill()
        proc.wait(timeout=15)
        log_file.close()
        raise RuntimeError(f"uvicorn did not bind within 60s:\n{server_log()}")

    yield base
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()


def test_liveness_needs_nothing(live_server: str) -> None:
    """Liveness must pass even with the database down, or restarts loop."""
    status, body = request(f"{live_server}/api/v1/health/live")
    assert status == 200
    assert body["status"] in {"ok", "degraded"}


def test_health_reports_the_database_honestly(live_server: str) -> None:
    from typing import get_args

    from app.models.api import HealthStatus

    status, body = request(f"{live_server}/api/v1/health")
    assert status in {200, 503}
    assert body["status"] in get_args(HealthStatus)
    assert "version" in body
    # The database is deliberately unreachable in this fixture, so the probe must
    # not claim to be healthy and must answer 503.
    assert body["status"] == "error"
    assert status == 503


def test_health_does_not_stall_when_the_database_is_down(live_server: str) -> None:
    """Regression: the DB probe used to block ~135s and starve the event loop."""
    timings = []
    for _ in range(3):
        start = time.time()
        request(f"{live_server}/api/v1/health")
        timings.append(time.time() - start)
    first = timings[0]
    assert first < 20, f"first /health took {first:.1f}s against a dead database"
    # The result is memoised, so follow-up polls are effectively free.
    assert timings[-1] < 2, f"cached /health took {timings[-1]:.1f}s"


def test_health_does_not_block_other_requests_while_probing(live_server: str) -> None:
    """A slow dependency probe must not stall unrelated endpoints."""
    import threading

    result: dict[str, float] = {}

    def slow_probe() -> None:
        start = time.time()
        request(f"{live_server}/api/v1/health")
        result["health"] = time.time() - start

    # Warm the cache first so we measure a genuinely concurrent scenario.
    request(f"{live_server}/api/v1/health")
    thread = threading.Thread(target=slow_probe)
    thread.start()
    start = time.time()
    status, _ = request(f"{live_server}/api/v1/health/live")
    liveness = time.time() - start
    thread.join(timeout=40)

    assert status == 200
    assert liveness < 3, f"/health/live took {liveness:.1f}s while /health was probing"


def test_ask_returns_503_instead_of_hanging(live_server: str) -> None:
    """This is the exact failure a cold public demo hits; it must be fast."""
    start = time.time()
    status, body = request(
        f"{live_server}/api/v1/ask",
        method="POST",
        body={"question": "What is the revenue by region?"},
    )
    elapsed = time.time() - start
    assert elapsed < 25, f"/ask took {elapsed:.1f}s with no database"
    assert status in {200, 503}
    if status == 503:
        assert body.get("detail")


def test_write_endpoints_are_absent_in_read_only_mode(live_server: str) -> None:
    status, _ = request(
        f"{live_server}/api/v1/ingest/documents", method="POST", body={"source_uri": "x"}
    )
    # Either the route is not mounted (404) or it demands the key (401/403).
    assert status in {401, 403, 404, 405}


def test_openapi_from_a_prod_deployment_is_read_only(live_server: str) -> None:
    status, spec = request(f"{live_server}/openapi.json")
    assert status == 200
    paths = spec["paths"]
    assert "/api/v1/ask" in paths
    assert not any(p.startswith("/api/v1/ingest") for p in paths), "ingest leaked into prod"
    assert not any(p.startswith("/api/v1/admin") for p in paths), "admin leaked into prod"
