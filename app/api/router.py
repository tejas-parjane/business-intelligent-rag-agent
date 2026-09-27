"""API route aggregation.

Router mounting is exposure policy, not just wiring:

* Read-only demo mode (``DEMO_READ_ONLY=true``) mounts only the query, health and
  log surfaces. Ingestion, admin and maintenance routes are never registered, so
  they answer ``404`` - a caller cannot reach them with any token.
* Otherwise, the write-capable routers (ingest, admin) are mounted behind
  ``require_api_key`` via a router-level dependency, so adding a route to one of
  those modules cannot accidentally create an unauthenticated endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, FastAPI

from app.api import routes_admin, routes_health, routes_ingest, routes_logs, routes_query
from app.api.deps import require_api_key

# Routers whose endpoints can write, delete or execute against the database.
WRITE_ROUTERS = (routes_ingest, routes_admin)

api_router = APIRouter()
api_router.include_router(routes_health.router, tags=["health"])
api_router.include_router(routes_query.router, tags=["query"])
api_router.include_router(routes_logs.router, tags=["logs"])


def mount_write_routers(target: FastAPI | APIRouter, prefix: str = "") -> list[str]:
    """Attach the protected write routers. Returns the tags that were mounted.

    Called from the app factory so the same ``require_api_key`` dependency is
    applied uniformly, and so a read-only deployment can skip them entirely.
    """
    mounted: list[str] = []
    for module in WRITE_ROUTERS:
        target.include_router(
            module.router,
            prefix=prefix,
            tags=["ingest" if module is routes_ingest else "admin"],
            dependencies=[Depends(require_api_key)],
        )
        mounted.append("ingest" if module is routes_ingest else "admin")
    return mounted


__all__ = ["api_router", "mount_write_routers"]
