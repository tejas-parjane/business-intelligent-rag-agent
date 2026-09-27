"""Shared test fixtures.

Unit tests must run with no database, no network and no real API key. Tests that
genuinely need a database are marked ``@pytest.mark.integration`` and skip
automatically unless ``BI_RAG_TEST_DATABASE=1``, so ``make test`` stays fast and
hermetic.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

# Forced, not defaulted: a real OPENAI_API_KEY in the shell must never reach a
# test run. `setdefault` would let it through and turn a unit test into a billed
# API call the moment some code path reached a client.
os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
os.environ["ENVIRONMENT"] = "test"
os.environ.setdefault("LOG_LEVEL", "WARNING")

REPO_ROOT = Path(__file__).resolve().parents[1]

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}


def _is_local(address: object) -> bool:
    if isinstance(address, tuple) and address:
        return str(address[0]) in _LOOPBACK
    return True


@pytest.fixture(autouse=True, scope="session")
def block_egress() -> Iterator[None]:
    """Fail fast on any non-loopback connection attempt.

    Belt and braces for the fake key: if a code path does reach a provider, the
    test errors immediately with a clear cause instead of hanging on retries or
    quietly spending money. Integration tests talk to a local database, which
    stays allowed.
    """
    real_connect = socket.socket.connect
    real_create = socket.create_connection

    def guarded_connect(self, address, *args, **kwargs):
        if not _is_local(address):
            raise RuntimeError(
                f"Test suite attempted a non-local network connection to {address!r}. "
                "Unit tests must not make outbound requests."
            )
        return real_connect(self, address, *args, **kwargs)

    def guarded_create_connection(address, *args, **kwargs):
        if not _is_local(address):
            raise RuntimeError(
                f"Test suite attempted a non-local network connection to {address!r}. "
                "Unit tests must not make outbound requests."
            )
        return real_create(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        socket.create_connection = real_create  # type: ignore[assignment]


def pytest_configure(config: pytest.Config) -> None:
    # `integration` and `llm` are declared in pyproject.toml; `slow` is local.
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


def _integration_enabled() -> bool:
    return os.environ.get("BI_RAG_TEST_DATABASE") == "1"


#: Skip marker for anything that needs Postgres or a real model call.
requires_db = pytest.mark.skipif(
    not _integration_enabled(),
    reason="set BI_RAG_TEST_DATABASE=1 and point .env at a seeded database",
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def docs_dir() -> Path:
    return REPO_ROOT / "data" / "docs"


@pytest.fixture(scope="session")
def golden_set() -> Path:
    return REPO_ROOT / "evals" / "golden_set.yaml"


@pytest.fixture
def sample_markdown() -> str:
    return (
        "# Retention Analysis FY2025\n"
        "\n"
        "## Summary\n"
        "\n"
        "Q3 2025 net revenue retention was 108 percent in the EMEA region. "
        "Churn remained flat at 1.4 percent.\n"
        "\n"
        "## Methodology\n"
        "\n"
        "We computed retention over a trailing twelve month window. "
        "Cohorts exclude contracts under 30 days.\n"
    )


@pytest.fixture
def sample_chunks(sample_markdown: str) -> Iterator[list]:
    """A handful of :class:`RetrievedChunk` objects with no I/O involved."""
    from app.models.domain import RetrievedChunk, SourceKind

    specs = [
        (
            "c1",
            "Q3 2025 EMEA net revenue retention was 108 percent.",
            0.031,
            "retention.md",
            "Summary",
        ),
        (
            "c2",
            "Churn remained flat at 1.4 percent across the cohort.",
            0.028,
            "retention.md",
            "Summary",
        ),
        (
            "c3",
            "Retention is computed over a trailing twelve month window.",
            0.021,
            "retention.md",
            "Methodology",
        ),
        (
            "c4",
            "The onboarding runbook requires a data-processing certification.",
            0.019,
            "onboarding.md",
            "Step 2",
        ),
        (
            "c5",
            "Refunds are approved within five business days of a request.",
            0.017,
            "refunds.md",
            "Timeline",
        ),
    ]
    chunks = [
        RetrievedChunk(
            chunk_id=cid,
            text=text,
            score=score,
            vector_score=score,
            keyword_score=None,
            source_kind=SourceKind.DOCUMENT,
            source_uri=uri,
            title=uri,
            section=section,
        )
        for cid, text, score, uri, section in specs
    ]
    yield chunks
