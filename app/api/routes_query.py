"""Query endpoint: the primary surface of the service."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, status

from app.agent.graph import AgentContext, ask
from app.api.deps import limit_ask
from app.config import get_settings
from app.ingest.metadata import sanitize_filter
from app.models.api import AskRequest, AskResponse
from app.models.domain import SourceKind
from app.obs.logging import log

router = APIRouter()


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a business question with citations",
)
async def ask_question(
    payload: AskRequest,
    x_user: str | None = Header(default=None, description="Optional caller identity for audit"),
    _rate_limited: None = Depends(limit_ask),
) -> AskResponse:
    """Answer a question using the document corpus and/or the business tables.

    The agent chooses its own tools; ``allow_sql`` can be set to false to forbid
    database access for a request.
    """
    settings = get_settings()
    context = AgentContext(
        top_k=payload.top_k,
        alpha=payload.alpha,
        allow_sql=payload.allow_sql,
        source_kinds=payload.source_kinds,
        filters=sanitize_filter(payload.filters),
    )

    answer = await ask(
        payload.question,
        context=context,
        settings=settings,
        persist=True,
        user=x_user,
        include_debug=payload.include_debug,
    )

    log.info(
        "api.ask",
        trace_id=answer.trace_id,
        grounded=answer.grounded,
        citations=len(answer.citations),
        used_sql=answer.used_sql,
    )

    response = AskResponse.from_answer(answer)
    if payload.include_debug and answer.debug:
        response.debug = answer.debug
    return response


@router.get("/sources", summary="List source kinds available for filtering")
async def list_source_kinds() -> dict[str, list[str]]:
    return {"source_kinds": [kind.value for kind in SourceKind]}
