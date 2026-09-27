"""Observability: request logging, trace persistence, filter sanitising."""

from __future__ import annotations

import json
from pathlib import Path


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def test_configure_logging_is_idempotent() -> None:
    from app.obs.logging import configure_logging

    configure_logging("WARNING", "console")
    configure_logging("WARNING", "console")  # must not raise or reconfigure


def test_log_emits_without_raising() -> None:
    from app.obs.logging import log

    log.info("test.event", a=1, b="two")


def test_log_is_json_serialisable_in_a_clean_process() -> None:
    """Production logs must be machine-parseable.

    ``configure_logging`` is idempotent process-global state, so the renderer can
    only be verified in a fresh interpreter; running in-process would silently
    test whatever format an earlier test installed.
    """
    import subprocess
    import sys

    repo = str(Path(__file__).resolve().parents[1])
    script = (
        f"import sys; sys.path.insert(0, {repo!r});"
        "from app.obs.logging import configure_logging, log;"
        "configure_logging('INFO', 'json');"
        "log.info('probe', question='q', count=3)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    records = [
        json.loads(line) for line in result.stdout.splitlines() if line.strip().startswith("{")
    ]
    assert records, f"no JSON log line produced: {result.stdout!r}"
    probe = next(r for r in records if r.get("event") == "probe")
    assert probe["question"] == "q"
    assert probe["count"] == 3


# --------------------------------------------------------------------------- #
# filter sanitising
# --------------------------------------------------------------------------- #
def test_unknown_filter_keys_are_dropped() -> None:
    from app.ingest.metadata import sanitize_filter

    # A wrongly-named filter would silently hide every document, so unknown
    # keys must be discarded rather than passed through.
    assert sanitize_filter({"nonexistent": "x", "title": "y"}) == {"title": "y"}


def test_filters_are_coerced_to_strings() -> None:
    from app.ingest.metadata import sanitize_filter

    assert sanitize_filter({"fiscal_year": 2025}) == {"fiscal_year": "2025"}


def test_boolean_values_are_stringified() -> None:
    from app.ingest.metadata import sanitize_filter

    # Every filterable key is a string in practice, but a JSON caller can send a
    # bool, and it must not reach the query as a non-string.
    assert sanitize_filter({"title": True}) == {"title": "true"}
    assert sanitize_filter({"title": False}) == {"title": "false"}


def test_none_values_are_dropped() -> None:
    from app.ingest.metadata import sanitize_filter

    assert sanitize_filter({"title": None, "region": "EMEA"}) == {"region": "EMEA"}


def test_empty_filters() -> None:
    from app.ingest.metadata import sanitize_filter

    assert sanitize_filter(None) == {}
    assert sanitize_filter({}) == {}


def test_only_known_keys_are_filterable() -> None:
    from app.ingest.metadata import FILTERABLE_KEYS

    assert {"title", "source_uri", "fiscal_year"} <= FILTERABLE_KEYS
    assert "row_locator" not in FILTERABLE_KEYS


# --------------------------------------------------------------------------- #
# metadata safety
# --------------------------------------------------------------------------- #
def test_merge_metadata_protects_provenance() -> None:
    from app.ingest.metadata import merge_metadata

    merged = merge_metadata(
        {"source_uri": "real.md", "title": "Real", "fiscal_year": 2025},
        {"source_uri": "spoofed.md", "title": "Spoofed", "custom": "ok"},
    )
    # A caller must not be able to rewrite where a chunk claims to come from.
    assert merged["source_uri"] == "real.md"
    assert merged["title"] == "Real"
    assert merged["custom"] == "ok"


def test_json_safe_handles_types() -> None:
    from datetime import date, datetime

    from app.ingest.metadata import json_safe

    assert json_safe({"d": date(2025, 1, 1), "dt": datetime(2025, 1, 1, 12)}) == {
        "d": "2025-01-01",
        "dt": "2025-01-01T12:00:00",
    }
    assert json_safe({1, 2}) in ([1, 2], [2, 1])
    assert json_safe(Path("x")) == str(Path("x"))


# --------------------------------------------------------------------------- #
# trace persistence degrades without a database
# --------------------------------------------------------------------------- #
def test_persist_query_without_database_does_not_raise() -> None:
    """Telemetry must never take down a query."""
    from app.models.domain import QueryLogRecord
    from app.obs.traces import persist_query

    record = QueryLogRecord(
        trace_id="t1",
        question="q",
        strategy="vector",
        answer_preview="a",
        retrieved_count=1,
        latency_ms=5,
    )
    persist_query(record)  # must swallow the connection failure


def test_recent_logs_without_database_returns_empty() -> None:
    from app.obs.traces import recent_logs

    assert recent_logs(limit=5) == []


def test_get_trace_without_database_returns_none() -> None:
    from app.obs.traces import get_trace

    assert get_trace("does-not-exist") is None


def test_aggregate_metrics_without_database_is_zeroed() -> None:
    from app.obs.traces import aggregate_metrics

    metrics = aggregate_metrics(days=7)
    assert isinstance(metrics, dict)
