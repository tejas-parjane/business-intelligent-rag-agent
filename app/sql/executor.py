"""Read-only SQL execution.

Three independent layers protect the data, because any one of them can fail:

1. :func:`app.sql.guard.validate_sql` rejects the statement *before* parsing.
2. The connection sets ``default_transaction_read_only`` and a statement timeout.
3. The query runs inside an explicit read-only transaction with a row cap.

If a statement still fails, the error text is returned to the caller rather than
raised: a failed analytics query should degrade the answer, not the request.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event
from sqlalchemy import text as sa_text

from app.config import get_settings
from app.models.domain import SqlResult
from app.sql.guard import SqlRejected, enforce_limit, validate_sql

_readonly_engine: Engine | None = None
_readonly_lock = threading.Lock()


class SqlExecutionError(RuntimeError):
    """Raised when a validated statement still cannot be executed."""


def _readonly_connect_args(settings) -> dict[str, Any]:
    """Connection options for the dedicated executor engine.

    The read-only flag, timeout and search path are deliberately *not* sent as
    ``-c`` startup options. Neon and other PgBouncer-based pooled endpoints
    reject them::

        ERROR: unsupported startup parameter in options: search_path

    They are applied as ordinary statements on transaction begin instead, which
    works on plain Postgres and through a pooler. That also makes them
    transaction-scoped, which matters under transaction pooling where a
    session-level setting can be discarded between statements.
    """
    return {
        "connect_timeout": settings.db_connect_timeout_seconds,
        "application_name": "bi-rag-sql",
    }


def _install_readonly_transaction(engine: Engine, settings) -> Engine:
    """Make every transaction read-only, time-boxed and schema-steered.

    ``SET TRANSACTION READ ONLY`` must be the first statement of the
    transaction, so it is issued ahead of the ``SET LOCAL`` pair. Note that
    ``SET LOCAL default_transaction_read_only = on`` would *not* work here: the
    read-only property of a transaction is decided when the transaction starts,
    so changing it mid-transaction leaves the current one writable.
    """
    schema = settings.business_schema.replace('"', '""')
    statement = (
        "SET TRANSACTION READ ONLY",
        f'SET LOCAL search_path TO "{schema}", public',
        f"SET LOCAL statement_timeout = {int(settings.sql_timeout_seconds) * 1000}",
    )

    @event.listens_for(engine, "begin")
    def _harden(conn: Connection) -> None:  # pragma: no cover - driver hook
        for cmd in statement:
            conn.exec_driver_sql(cmd)

    return engine


def get_readonly_engine() -> Engine:
    """Return the cached, dedicated read-only executor engine.

    A dedicated engine keeps the read-only transaction hooks away from every
    other pool, and caching it avoids rebuilding a connection pool on every
    generated query.
    """
    global _readonly_engine
    if _readonly_engine is None:
        with _readonly_lock:
            if _readonly_engine is None:
                settings = get_settings()
                _readonly_engine = _install_readonly_transaction(
                    create_engine(
                        settings.psycopg_dsn,
                        pool_pre_ping=True,
                        pool_size=settings.postgres_pool_min,
                        max_overflow=max(1, settings.postgres_pool_max - settings.postgres_pool_min),
                        pool_timeout=settings.db_connect_timeout_seconds,
                        connect_args=_readonly_connect_args(settings),
                    ),
                    settings,
                )
    return _readonly_engine


def dispose_readonly_engine() -> None:
    """Release the read-only pool (shutdown, tests, or settings changes)."""
    global _readonly_engine
    with _readonly_lock:
        if _readonly_engine is not None:
            _readonly_engine.dispose()
        _readonly_engine = None


def _execute_sync(
    sql: str,
    max_rows: int,
    timeout_seconds: int,
) -> tuple[list[str], list[dict[str, Any]], bool, int]:
    statement = enforce_limit(sql, max_rows)
    started = time.perf_counter()
    try:
        # Deliberately NOT autocommit: the hardening statements above are
        # transaction-scoped, so the statement has to run inside a transaction.
        with get_readonly_engine().connect() as conn:
            result = conn.execute(sa_text(statement))
            columns = list(result.keys())
            rows = [dict(r) for r in result.mappings().all()]
    except Exception as exc:
        raise SqlExecutionError(f"{type(exc).__name__}: {exc}") from exc

    elapsed = int((time.perf_counter() - started) * 1000)
    truncated = len(rows) > max_rows
    return columns, rows[:max_rows], truncated, elapsed


def execute_sql(
    question: str,
    sql: str,
    *,
    max_rows: int | None = None,
    require_limit: bool = True,
    explain: str | None = None,
) -> SqlResult:
    """Validate then execute a generated statement.

    Returns a populated :class:`SqlResult`. ``error`` is set (rather than raising)
    for guard rejections and execution failures, so the agent can report the
    problem in prose and try another approach.
    """
    settings = get_settings()
    limit = max_rows if max_rows is not None else settings.sql_max_rows
    timeout = settings.sql_timeout_seconds

    report = validate_sql(sql, require_limit=require_limit, max_rows=limit)
    if not report.ok:
        return SqlResult(
            question=question,
            sql=sql.strip(),
            error=f"blocked by safety guard: {report.reason}",
            explanation=explain,
        )

    validated_sql = report.statements[0]
    try:
        columns, rows, truncated, duration_ms = _execute_sync(validated_sql, limit, timeout)
    except SqlExecutionError as exc:
        return SqlResult(
            question=question,
            sql=validated_sql,
            error=str(exc),
            duration_ms=0,
            explanation=explain,
        )

    return SqlResult(
        question=question,
        sql=validated_sql,
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        duration_ms=duration_ms,
        explanation=explain,
    )


async def execute_sql_async(
    question: str,
    sql: str,
    *,
    max_rows: int | None = None,
    require_limit: bool = True,
    explain: str | None = None,
) -> SqlResult:
    """Async wrapper: runs :func:`execute_sql` in a worker thread."""
    return await asyncio.to_thread(
        execute_sql,
        question,
        sql,
        max_rows=max_rows,
        require_limit=require_limit,
        explain=explain,
    )


def preview_table_as_sql_result(table: str, limit: int = 5) -> SqlResult:
    """Sample a catalog table, reusing the guarded execution path."""
    from app.ingest.structured import validate_identifier

    validate_identifier(table)
    settings = get_settings()
    return execute_sql(
        question=f"preview {table}",
        sql=f"SELECT * FROM {settings.business_schema}.{table} LIMIT {int(limit)}",
    )


__all__ = [
    "SqlExecutionError",
    "SqlRejected",
    "dispose_readonly_engine",
    "execute_sql",
    "execute_sql_async",
    "get_readonly_engine",
    "preview_table_as_sql_result",
]
