"""Query trace and telemetry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from app.models.api import QueryLogResponse
from app.obs.traces import aggregate_metrics, get_trace, recent_logs

router = APIRouter(prefix="/traces")


@router.get("", response_model=list[QueryLogResponse], summary="Recent query log")
async def list_traces(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[QueryLogResponse]:
    """Most recent answered questions, newest first."""
    return [QueryLogResponse(**row) for row in recent_logs(limit=limit, offset=offset)]


@router.get("/metrics", summary="Aggregated quality and latency metrics")
async def metrics(days: int = Query(default=7, ge=1, le=365)) -> dict:
    """Grounded/refusal/error rates and latency over a rolling window."""
    return aggregate_metrics(days=days)


@router.get("/{trace_id}", summary="Full retrieval trace for one question")
async def read_trace(trace_id: str) -> dict:
    """Every candidate chunk considered, with per-retriever scores and selection.

    This is the diagnostic view for a wrong answer: it shows what the retriever
    ranked highly, not just what the agent chose.
    """
    trace = get_trace(trace_id)
    if trace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No trace found for id '{trace_id}'.",
        )
    return trace
