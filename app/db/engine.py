"""Database engine, session management and schema bootstrap.

Two access paths exist on purpose:

* an **async** SQLAlchemy engine for our own provenance/telemetry tables, and
* a **sync** psycopg connection handed to ``langchain_postgres`` which has no
  async vector-search implementation.

Both point at the same database and the same ``rag`` schema.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Connection, create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings

# SQLAlchemy ``MetaData`` is created against this schema; every ORM model
# inherits it so CREATE TABLE targets ``rag`` rather than ``public``.
RAG_SCHEMA = "rag"


# --------------------------------------------------------------------------- #
# async engine (our own tables)
# --------------------------------------------------------------------------- #
_async_engine = None
_async_sessionmaker: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Async SQLAlchemy engine, created lazily and reused across the process."""
    global _async_engine, _async_sessionmaker
    if _async_engine is None:
        settings = get_settings()
        # No search_path hook here: the ORM metadata is bound to the RAG schema
        # (`MetaData(schema=...)`), so every statement it emits is already
        # qualified. Only langchain's sync engine needs the steer, because it
        # creates its collection tables with unqualified names.
        _async_engine = create_engine(
            settings.sqlalchemy_dsn,
            echo=settings.db_echo,
            pool_pre_ping=True,
            pool_size=settings.postgres_pool_min,
            max_overflow=settings.postgres_pool_max - settings.postgres_pool_min,
            pool_timeout=settings.db_connect_timeout_seconds,
            connect_args={
                "connect_timeout": settings.db_connect_timeout_seconds,
                "application_name": "bi-rag",
            },
        )
        _async_sessionmaker = sessionmaker(bind=_async_engine, expire_on_commit=False)
    return _async_engine


def get_sessionmaker() -> sessionmaker[Session]:
    get_engine()  # ensure the sessionmaker is initialised
    assert _async_sessionmaker is not None, "sessionmaker failed to initialise"
    return _async_sessionmaker


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope around a series of operations."""
    session = get_sessionmaker()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def dispose_engine() -> None:
    """Release pooled connections. Used by tests and by app shutdown."""
    global _async_engine, _async_sessionmaker
    if _async_engine is not None:
        _async_engine.dispose()
    _async_engine = None
    _async_sessionmaker = None


# --------------------------------------------------------------------------- #
# sync engine (langchain_postgres)
# --------------------------------------------------------------------------- #
_sync_engine: Engine | None = None
_sync_lock = threading.Lock()


def _install_search_path(engine: Engine, schema: str) -> Engine:
    """Put ``schema`` first on ``search_path`` for every transaction.

    ``langchain_postgres`` creates its collection tables with unqualified names,
    so the search path is what keeps pgvector tables inside ``rag``.

    This is done with ``SET LOCAL`` at transaction begin rather than a
    ``-csearch_path`` startup option. Neon and other PgBouncer-based pooled
    endpoints reject startup parameters outright::

        ERROR: unsupported startup parameter in options: search_path
        Please use unpooled connection or remove this parameter from the
        startup package.

    Transaction pooling hands each transaction to whichever backend connection
    is free, so a session-level setting would be lost. ``SET LOCAL`` travels
    with the transaction and is therefore correct on plain Postgres and through
    a pooler alike, which is why there is no configuration switch.
    """
    statement = f"SET LOCAL search_path TO {schema}, public"

    @event.listens_for(engine, "begin")
    def _set_search_path(conn: Connection) -> None:  # pragma: no cover - driver hook
        conn.exec_driver_sql(statement)

    return engine


def get_sync_engine() -> Engine:
    """Sync engine whose transactions default to the ``rag`` search_path."""
    global _sync_engine
    if _sync_engine is None:
        with _sync_lock:
            if _sync_engine is None:
                settings = get_settings()
                engine = create_engine(
                    settings.psycopg_dsn,
                    echo=settings.db_echo,
                    pool_pre_ping=True,
                    pool_size=settings.postgres_pool_min,
                    max_overflow=max(1, settings.postgres_pool_max - settings.postgres_pool_min),
                    pool_timeout=settings.db_connect_timeout_seconds,
                    connect_args={
                        "connect_timeout": settings.db_connect_timeout_seconds,
                        "application_name": "bi-rag",
                    },
                )
                _sync_engine = _install_search_path(engine, settings.rag_schema)
    return _sync_engine


def dispose_sync_engine() -> None:
    global _sync_engine
    if _sync_engine is not None:
        _sync_engine.dispose()
    _sync_engine = None


# --------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------- #
def init_sql_path() -> Path:
    return Path(__file__).resolve().parents[2] / "sql" / "init_db.sql"


def ensure_pgvector(conn: Connection) -> None:
    """Install the pgvector extension if it is missing (no-op when present)."""
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


def run_init_sql(settings: Settings | None = None) -> None:
    """Apply ``sql/init_db.sql``: extension, schemas, provenance tables, seed data.

    The script is idempotent, so this is safe to run on every container start.
    """
    settings = settings or get_settings()
    path = init_sql_path()
    if not path.exists():
        raise FileNotFoundError(f"init SQL not found at {path}")

    raw = path.read_text(encoding="utf-8")
    # Substitute placeholders so one script serves both docker-compose and local dev.
    sql = raw.replace("{{BUSINESS_SCHEMA}}", settings.business_schema).replace(
        "{{RAG_SCHEMA}}", settings.rag_schema
    )
    # psycopg3 cannot execute multiple statements in one execute() call; split on
    # top-level semicolons while respecting $$ quoted function bodies and comments.
    # One transaction for the whole bootstrap: a failure mid-script must not
    # leave half of the schema applied.
    with get_sync_engine().begin() as conn:
        for statement in split_sql_statements(sql):
            conn.exec_driver_sql(statement)


def split_sql_statements(script: str) -> list[str]:
    """Split a SQL script into executable statements.

    Handles ``--`` line comments, ``/* */`` block comments, single quotes and
    ``$$``-quoted bodies, so semicolons inside them are not treated as separators.
    """
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(script)
    in_single = False
    in_line_comment = False
    in_block_comment = False
    dollar_tag: str | None = None

    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""

        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                i += 2
                in_block_comment = False
                continue
            i += 1
            continue

        if dollar_tag is not None:
            if script.startswith(dollar_tag, i):
                buf.append(dollar_tag)
                i += len(dollar_tag)
                dollar_tag = None
                continue
            buf.append(ch)
            i += 1
            continue

        if in_single:
            buf.append(ch)
            if ch == "'":
                if nxt == "'":  # escaped quote
                    buf.append(nxt)
                    i += 2
                    continue
                in_single = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            buf.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            buf.append(ch)
            i += 1
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == "$":
            tag_end = script.find("$", i + 1)
            if tag_end != -1 and all(c.isalnum() or c == "_" for c in script[i + 1 : tag_end]):
                dollar_tag = script[i : tag_end + 1]
                buf.append(dollar_tag)
                i = tag_end + 1
                continue
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


_health_cache: tuple[float, bool, str] | None = None
_health_lock = threading.Lock()


def _probe(settings: Settings) -> tuple[bool, str]:
    try:
        with get_sync_engine().connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def check_connection(settings: Settings | None = None) -> tuple[bool, str]:
    """Ping the database. Returns ``(ok, detail)`` for the health endpoint.

    Results are memoised for ``HEALTH_CHECK_CACHE_SECONDS`` because the health
    route is polled by the demo client and by uptime monitors: without a cache a
    down database would pay a full connect timeout on every single request and
    starve the connections that are still able to serve.
    """
    global _health_cache
    settings = settings or get_settings()
    ttl = settings.health_check_cache_seconds
    now = time.monotonic()

    cached = _health_cache
    if cached is not None and ttl > 0 and (now - cached[0]) < ttl:
        return cached[1], cached[2]

    with _health_lock:
        # Re-check under the lock so a burst of concurrent health requests
        # triggers a single probe rather than one per caller.
        cached = _health_cache
        if cached is not None and ttl > 0 and (time.monotonic() - cached[0]) < ttl:
            return cached[1], cached[2]
        ok, detail = _probe(settings)
        _health_cache = (time.monotonic(), ok, detail)
        return ok, detail


def reset_health_cache() -> None:
    """Drop the memoised probe result (tests, and after DSN changes)."""
    global _health_cache
    with _health_lock:
        _health_cache = None


def truncate_all(settings: Settings | None = None) -> None:
    """Wipe RAG state. Used by tests and the ``reset`` CLI command."""
    settings = settings or get_settings()
    schema = settings.rag_schema
    statements = [
        f"TRUNCATE TABLE {schema}.query_log RESTART IDENTITY CASCADE",
        f"TRUNCATE TABLE {schema}.ingest_run RESTART IDENTITY CASCADE",
        f"TRUNCATE TABLE {schema}.chunk RESTART IDENTITY CASCADE",
        f"TRUNCATE TABLE {schema}.document RESTART IDENTITY CASCADE",
        f"DROP TABLE IF EXISTS {schema}.langchain_pg_embedding CASCADE",
        f"DROP TABLE IF EXISTS {schema}.langchain_pg_collection CASCADE",
    ]
    with get_sync_engine().begin() as conn:
        for stmt in statements:
            conn.exec_driver_sql(stmt)


__all__ = [
    "RAG_SCHEMA",
    "check_connection",
    "dispose_engine",
    "dispose_sync_engine",
    "ensure_pgvector",
    "get_engine",
    "get_sessionmaker",
    "get_sync_engine",
    "init_sql_path",
    "reset_health_cache",
    "run_init_sql",
    "session_scope",
    "split_sql_statements",
    "truncate_all",
]
