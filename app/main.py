"""FastAPI application factory.

Wires middleware, error handling, lifespan (DB bootstrap + client disposal) and
routers. Created via a factory so tests can build an isolated instance with
overridden settings.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from app.api.router import api_router, mount_write_routers
from app.config import Settings, get_settings
from app.db.engine import check_connection, dispose_engine, dispose_sync_engine, run_init_sql
from app.db.vector import reset_store_cache
from app.models.domain import new_id
from app.obs.logging import configure_logging, log

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

DESCRIPTION = """
Retrieval-augmented analytics over a document corpus and a business SQL replica.

* `POST /api/v1/ask` - answer a question with citations, from documents, live
  tables, or both.
* `POST /api/v1/ingest/documents` - ingest a directory or upload files.
* `POST /api/v1/ingest/tables` - vectorize business table rows.
* `GET  /api/v1/traces/{trace_id}` - full retrieval trace for one question.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Prefer whatever the factory was built with, so an injected test
    # configuration is honoured by startup too.
    settings = getattr(app.state, "settings", None) or get_settings()
    configure_logging(settings.log_level, settings.log_format)
    settings.require_safe_exposure()
    log.info(
        "app.startup",
        version=settings.app_version,
        environment=settings.environment,
        database=settings.masked_dsn(),
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        read_only=settings.demo_read_only,
        write_routes_authenticated=bool(settings.api_key.get_secret_value()),
        cors_origins=settings.cors_origins or "same-origin-only",
    )

    # Bootstrap the schema when the database is reachable. A cold database must
    # not stop the API from booting: /health reports it and the first request that
    # needs the vector store fails loudly with a useful error.
    #
    # The probe is a synchronous psycopg call, so it is offloaded to a worker
    # thread: running it inline would block the event loop and make the port
    # refuse connections until the connect timeout expires.
    if settings.environment != "test" and not settings.skip_db_bootstrap:
        try:
            ok, detail = await asyncio.to_thread(check_connection, settings)
        except Exception as exc:  # pragma: no cover - defensive
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        if ok:
            try:
                await asyncio.to_thread(run_init_sql, settings)
                log.info("app.schema_ready")
            except Exception as exc:
                log.error("app.schema_bootstrap_failed", error=str(exc))
        else:
            log.warning("app.database_unavailable", detail=detail)

    yield

    from app.sql.executor import dispose_readonly_engine

    dispose_engine()
    dispose_sync_engine()
    dispose_readonly_engine()
    reset_store_cache()
    log.info("app.shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application.

    ``settings`` is injectable so tests can exercise CORS, auth and read-only
    mode without mutating process-wide environment. Middleware configuration is
    baked in here at construction time, so a dependency override alone cannot
    change it.
    """
    settings = settings or get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.settings = settings

    # Token auth is carried in a header, not a cookie, so credentials are not
    # needed. Sending them with a wildcard origin would be rejected by browsers
    # anyway, and an empty origin list means same-origin only.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["x-trace-id", "x-response-time-ms", "Retry-After"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Bind a trace id + timing to every request, for log correlation."""
        trace_id = request.headers.get("x-trace-id") or new_id()
        structlog.contextvars.bind_contextvars(trace_id=trace_id, path=request.url.path)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("http.unhandled", method=request.method)
            structlog.contextvars.clear_contextvars()
            raise
        elapsed = int((time.perf_counter() - started) * 1000)
        response.headers["x-trace-id"] = trace_id
        response.headers["x-response-time-ms"] = str(elapsed)
        log.info(
            "http.request",
            method=request.method,
            status_code=response.status_code,
            duration_ms=elapsed,
        )
        structlog.contextvars.clear_contextvars()
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": _error_name(exc.status_code),
                "detail": str(exc.detail),
                "trace_id": getattr(request.state, "trace_id", None),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "detail": "Request body failed validation.",
                "issues": [
                    {"field": ".".join(str(p) for p in err["loc"][1:]), "message": err["msg"]}
                    for err in exc.errors()
                ],
            },
        )

    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError) -> JSONResponse:
        # TableError / SqlRejected / LoaderError are all ValueErrors by design.
        log.warning("http.bad_request", error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "bad_request", "detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("http.internal_error", error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "detail": "The request failed unexpectedly. The trace id identifies this failure in the logs.",
            },
        )

    app.include_router(api_router, prefix=settings.api_prefix)
    if settings.demo_read_only:
        log.info("app.read_only_mode", detail="ingest and admin routes are not mounted")
    else:
        mount_write_routers(app, prefix=settings.api_prefix)

    if settings.serve_web_ui and WEB_DIR.is_dir():
        # Mounted last so every API route, /docs and /openapi.json win first.
        # On Vercel, top-level middleware keeps the mount inside the function,
        # which guarantees the UI works even if public/ was not built.
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    else:

        @app.get("/", include_in_schema=False)
        async def root() -> dict[str, str]:
            return {
                "service": settings.app_name,
                "version": settings.app_version,
                "docs": "/docs",
                "health": f"{settings.api_prefix}/health",
                "mode": "read-only" if settings.demo_read_only else "read-write",
            }

    return app


def _error_name(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        409: "conflict",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_error",
        503: "service_unavailable",
    }.get(status_code, "error")


app = create_app()

__all__ = ["app", "create_app"]
