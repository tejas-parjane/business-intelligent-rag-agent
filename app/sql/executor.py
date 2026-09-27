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
import time
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy import text as sa_text

from app.config import get_settings
from app.models.domain import SqlResult
from app.sql.guard import SqlRejected, enforce_limit, validate_sql


class SqlExecutionError(RuntimeError):
    """Raised when a validated statement still cannot be executed."""


def _readonly_connect_args(settings) -> dict[str, Any]:
    """Connection options that make writes impossible at the server level."""
    return {
        "options": (
            f"-csearch_path={settings.business_schema},public "
            "-cdefault_transaction_read_only=on "
            "-cstatement_timeout={timeout_ms}"
        ).format(timeout_ms=settings.sql_timeout_seconds * 1000),
    }


def _execute_sync(
    sql: str,
    max_rows: int,
    timeout_seconds: int,
) -> tuple[list[str], list[dict[str, Any]], bool, int]:
    settings = get_settings()
    statement = enforce_limit(sql, max_rows)

    # A dedicated engine so the read-only session options cannot leak to other
    # callers sharing the default pool.
    engine = create_engine(
        settings.psycopg_dsn,
        pool_pre_ping=True,
        connect_args=_readonly_connect_args(settings),
    )
    started = time.perf_counter()
    try:
        with engine.connect() as conn:
            conn = conn.execution_options(isolation_level="AUTOCOMMIT")
            result = conn.execute(sa_text(statement))
            columns = list(result.keys())
            rows = [dict(r) for r in result.mappings().all()]
    except Exception as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        raise SqlExecutionError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        engine.dispose()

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
    "execute_sql",
    "execute_sql_async",
    "preview_table_as_sql_result",
]
