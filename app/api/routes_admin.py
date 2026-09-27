"""Admin endpoints: corpus statistics, catalog preview, maintenance."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status

from app.config import get_settings
from app.db.engine import run_init_sql, truncate_all
from app.db.vector import reset_store_cache
from app.ingest.pipeline import corpus_stats
from app.ingest.structured import TableError, describe_table
from app.models.api import TableColumn
from app.obs.logging import log
from app.obs.traces import purge_logs
from app.sql.guard import validate_sql

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/stats", summary="Corpus statistics")
async def stats() -> dict:
    """Document/chunk counts, collection sizes and recent run history."""
    return corpus_stats()


@router.get("/catalog/{table}", summary="Describe a business table")
async def describe(table: str) -> dict:
    """Column types and row estimate for one catalog table."""
    try:
        schema = describe_table(table)
    except TableError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {
        "name": schema.name,
        "qualified_name": schema.qualified_name,
        "row_count": schema.row_count,
        "columns": [
            TableColumn(
                name=c["name"], data_type=c["data_type"], nullable=c["nullable"]
            ).model_dump()
            for c in schema.columns
        ],
    }


@router.post("/sql/validate", summary="Validate SQL against the safety guard")
async def validate(payload: dict) -> dict:
    """Dry-run the guard.

    Exposed so an operator can see exactly why a query the model generated was
    rejected, without waiting for a question to fail.
    """
    sql = str(payload.get("sql", ""))
    require_limit = bool(payload.get("require_limit", True))
    max_rows = int(payload.get("max_rows", get_settings().sql_max_rows))
    report = validate_sql(sql, require_limit=require_limit, max_rows=max_rows)
    return {
        "ok": report.ok,
        "reason": report.reason,
        "tables": report.tables,
        "statements": report.statements,
    }


@router.post("/maintenance/purge-logs", summary="Delete query logs older than N days")
async def purge(older_than_days: int = Query(default=30, ge=1, le=3650)) -> dict:
    deleted = purge_logs(older_than_days)
    return {"deleted": deleted, "older_than_days": older_than_days}


@router.post("/maintenance/init-db", summary="Re-apply the schema bootstrap")
async def init_db() -> dict:
    run_init_sql()
    return {"status": "ok", "schema": get_settings().rag_schema}


@router.post("/maintenance/reset", status_code=status.HTTP_200_OK, summary="Wipe all RAG state")
async def reset(
    background: BackgroundTasks,
    confirm: bool = Query(default=False, description="Must be true to execute."),
) -> dict:
    """Drop every chunk, vector and log row.

    Requires ``confirm=true``: this destroys the ingested corpus and is not
    recoverable. The vector store's cached handles are dropped on the next task
    because their pooled connections point at the dropped tables.
    """
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Refusing to reset without confirm=true. This deletes all documents, "
            "embeddings and query logs.",
        )
    truncate_all()
    background.add_task(reset_store_cache)
    log.warning("admin.reset", confirmed=True)
    return {"status": "reset", "schema": get_settings().rag_schema}


@router.get("/guard/self-test", include_in_schema=False)
async def guard_self_test() -> dict:
    """Smoke-check that the guard still rejects the obvious attacks.

    Cheap enough to call from a health probe, and it catches an accidental
    weakening of the guard during a refactor.
    """
    attacks = {
        "stacked_write": "SELECT 1 FROM business.orders LIMIT 1; DROP TABLE business.orders",
        "pg_catalog": "SELECT * FROM pg_catalog.pg_authid LIMIT 1",
        "file_read": "SELECT pg_read_file('/etc/passwd') FROM business.orders LIMIT 1",
        "no_limit": "SELECT * FROM business.orders",
    }
    results = {name: not validate_sql(sql).ok for name, sql in attacks.items()}
    return {"all_blocked": all(results.values()), "results": results}
