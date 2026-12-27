"""Database engine and ORM regressions found while deploying to Neon/Postgres 18.

All three cases below were latent bugs that only surfaced on a real, live
database; the hermetic suite connects to nothing, so it could not see them.
"""

from __future__ import annotations

import pytest

from app.config import get_settings


# --------------------------------------------------------------------------- #
# PgBouncer rejects search_path as a startup parameter
# --------------------------------------------------------------------------- #
# Neon and other transaction-pooled endpoints refuse it outright:
#   ERROR: unsupported startup parameter in options: search_path
# The search path is now applied per transaction instead. These tests assert the
# startup packet stays clean, which is what the pooler actually cares about.
@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://u:p@host:5432/db",
        "postgresql+psycopg://u:p@host:5432/db",
    ],
    ids=["sync_url", "async_url"],
)
def test_settings_never_put_search_path_in_the_startup_packet(dsn: str) -> None:
    from app.config import Settings

    settings = Settings(database_url=dsn)
    assert "search_path" not in settings.psycopg_dsn
    assert "search_path" not in settings.sqlalchemy_dsn


def test_sync_engine_sends_no_options_startup_parameter() -> None:
    """The pooled engines must connect without an ``options`` key at all."""
    import app.db.engine as engine_mod

    captured: dict = {}
    real_create_engine = engine_mod.create_engine

    def spy_create_engine(url, **kwargs):
        captured.update(kwargs)
        # create_engine is lazy, so this builds a pool without dialling out.
        return real_create_engine(url, **kwargs)

    engine_mod.create_engine = spy_create_engine  # type: ignore[assignment]
    try:
        engine_mod.dispose_sync_engine()
        engine_mod.get_sync_engine()
    finally:
        engine_mod.create_engine = real_create_engine  # type: ignore[assignment]
        engine_mod.dispose_sync_engine()

    connect_args = captured.get("connect_args", {})
    assert "options" not in connect_args, (
        "a startup `options` parameter containing search_path is rejected by "
        "PgBouncer; the path must be set per transaction"
    )


def test_readonly_executor_sends_no_options_startup_parameter() -> None:
    from app.sql.executor import _install_readonly_transaction, _readonly_connect_args

    args = _readonly_connect_args(get_settings())
    assert "options" not in args

    # Hardening must be issued on transaction begin (SET TRANSACTION first),
    # never as -c startup options that PgBouncer rejects.
    import app.sql.executor as executor_mod

    registered: list[str] = []
    real_listens_for = executor_mod.event.listens_for

    def spy_listens_for(target, identifier, *args, **kwargs):
        registered.append(str(identifier))
        return real_listens_for(target, identifier, *args, **kwargs)

    engine = executor_mod.create_engine("postgresql://u:p@host:5432/db")
    executor_mod.event.listens_for = spy_listens_for  # type: ignore[assignment]
    try:
        _install_readonly_transaction(engine, get_settings())
        assert "begin" in registered, (
            "expected a transaction-begin hook to install read-only hardening"
        )
    finally:
        executor_mod.event.listens_for = real_listens_for  # type: ignore[assignment]
        engine.dispose()


def test_readonly_executor_engine_is_cached() -> None:
    from app.sql.executor import dispose_readonly_engine, get_readonly_engine

    dispose_readonly_engine()
    try:
        first = get_readonly_engine()
        second = get_readonly_engine()
        assert first is second, "creating a new engine per query defeats connection pooling"
    finally:
        dispose_readonly_engine()


def test_init_sql_migrates_legacy_user_column() -> None:
    from pathlib import Path

    sql = (Path(__file__).resolve().parents[1] / "sql" / "init_db.sql").read_text("utf-8")
    assert 'RENAME COLUMN "user" TO user_name' in sql


# --------------------------------------------------------------------------- #
# `user` is a reserved word in PostgreSQL 18
# --------------------------------------------------------------------------- #
def test_query_log_user_column_is_not_a_reserved_word() -> None:
    """Postgres 18 (what Neon runs) promotes USER to reserved.

    An unquoted ``user`` column fails to parse there, so the column is
    ``user_name`` while the Python attribute stays ``user``.
    """
    from app.db.orm import QueryLog

    assert "user_name" in QueryLog.__table__.c
    assert "user" not in QueryLog.__table__.c
    assert QueryLog.user.property.columns[0].name == "user_name"
    assert QueryLog.user.property.columns[0].table.schema == "rag"


def test_init_sql_does_not_declare_a_bare_user_column() -> None:
    from pathlib import Path

    sql = (Path(__file__).resolve().parents[1] / "sql" / "init_db.sql").read_text("utf-8")
    for line in sql.splitlines():
        stripped = line.strip().rstrip(",")
        assert stripped != "user varchar(128)", (
            "`user` is reserved in PostgreSQL 18 and will not parse"
        )


# --------------------------------------------------------------------------- #
# session.scalar() on a DELETE
# --------------------------------------------------------------------------- #
def test_provenance_delete_uses_execute_not_scalar() -> None:
    """A DELETE returns no rows, so asking for a scalar always raises.

    ``session.scalar(delete(...))`` raised ResourceClosedError on the first
    document ever ingested, which made the whole ingest command fail.
    """
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "app" / "ingest" / "pipeline.py"
    tree = ast.parse(path.read_text("utf-8"))

    offenders: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in {"scalar", "first", "one"}:
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "session":
            continue
        arg = node.args[0] if node.args else None
        if (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Name)
            and arg.func.id in {"delete", "update", "insert"}
        ):
            offenders.append(node.lineno)

    assert not offenders, (
        f"session.scalar()/first()/one() applied to DML at line(s) {offenders}: "
        "a DELETE has no rows to return and raises ResourceClosedError"
    )
