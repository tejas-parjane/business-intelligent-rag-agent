"""Text-to-SQL: catalog allow-list, safety guard, generator and read-only executor."""

from app.sql.catalog import build_catalog_prompt, catalog, refresh_catalog
from app.sql.executor import SqlExecutionError, execute_sql, execute_sql_async
from app.sql.generator import generate_and_execute, generate_sql
from app.sql.guard import SqlRejected, validate_sql

__all__ = [
    "SqlExecutionError",
    "SqlRejected",
    "build_catalog_prompt",
    "catalog",
    "execute_sql",
    "execute_sql_async",
    "generate_and_execute",
    "generate_sql",
    "refresh_catalog",
    "validate_sql",
]
