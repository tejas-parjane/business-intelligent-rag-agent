"""Health and readiness endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Response, status

from app.config import get_settings
from app.db.engine import check_connection
from app.db.vector import count_chunks
from app.llm.chat import llm_available
from app.models.api import HealthResponse, HealthStatus
from app.obs.logging import log

router = APIRouter()

# The health endpoint is unauthenticated and typically exposed to load balancers
# and orchestrator probes, so it must not echo raw driver exceptions: those carry
# internal hostnames, ports, DSNs and server versions. Each dependency gets a
# short, stable verdict here; the full error is logged server-side instead.
_DB_OK = "ok"
_DB_DOWN = "unreachable"
_LLM_OK = "ok"
_LLM_MISSING = "not_configured"


def _classify_db(ok: bool, detail: str) -> str:
    """Reduce a connection check to a stable token.

    A failed *authentication* is an operator configuration problem and is worth
    distinguishing from the database being down, because the fix differs.
    """
    if ok:
        return _DB_OK
    lowered = detail.lower()
    if "password authentication failed" in lowered or "no password supplied" in lowered:
        return "auth_failed"
    if "does not exist" in lowered and "database" in lowered:
        return "missing_database"
    if "could not connect" in lowered or "connection refused" in lowered:
        return "unreachable"
    return "error"


@router.get("/health", response_model=HealthResponse, summary="Liveness and dependency check")
async def health(response: Response) -> HealthResponse:
    """Report dependency status.

    Returns 503 when the database is unreachable, so an orchestrator can tell
    "the process is up" apart from "the service is usable".
    """
    settings = get_settings()
    # Offloaded: check_connection is a blocking psycopg call and this route is
    # polled by the demo client, so running it inline would stall the whole
    # event loop whenever the database is slow or paused.
    db_ok, db_detail = await asyncio.to_thread(check_connection, settings)
    llm_ok, llm_detail = llm_available()

    if not db_ok:
        log.warning("health.database_down", detail=db_detail, dsn=settings.masked_dsn())
    if not llm_ok:
        log.warning("health.llm_unavailable", detail=llm_detail)

    collections: dict[str, int] = {}
    if db_ok:
        try:
            from app.db.vector import COLLECTION_DOCUMENTS, COLLECTION_TABLES

            collections = {
                COLLECTION_DOCUMENTS: count_chunks(COLLECTION_DOCUMENTS),
                COLLECTION_TABLES: count_chunks(COLLECTION_TABLES),
            }
        except Exception as exc:
            log.warning("health.collections_failed", error=str(exc))

    overall: HealthStatus = "ok" if db_ok and llm_ok else "degraded" if db_ok else "error"
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall,
        version=settings.app_version,
        # Short verdict plus the *masked* DSN, never the driver's exception text.
        database=f"{_classify_db(db_ok, db_detail)} ({settings.masked_dsn()})",
        llm=f"{_LLM_OK if llm_ok else _LLM_MISSING}: {llm_detail}",
        collections=collections,
    )


@router.get("/health/live", summary="Liveness probe")
async def live() -> dict[str, str]:
    """Process liveness only. Never touches a dependency."""
    return {"status": "ok", "version": get_settings().app_version}
