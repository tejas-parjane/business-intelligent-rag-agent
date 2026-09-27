"""Query trace persistence.

Every answered question writes two rows: a ``query_log`` summary and one
``retrieval_event`` per candidate chunk. Storing the *candidates*, not just the
selected ones, is what makes a recall regression diagnosable after the fact --
you can see what outranked the chunk you now know was correct.

Persistence is best-effort: a logging failure must never turn a good answer into
a 500.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import delete, func, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError

from app.db.engine import session_scope
from app.db.orm import QueryLog, RetrievalEvent
from app.models.domain import Answer, QueryLogRecord, utcnow
from app.obs.logging import log
from app.retrieval.hybrid import RetrievalTrace


def persist_query(
    record: QueryLogRecord,
    trace: RetrievalTrace | None = None,
    candidates: Sequence[Any] = (),
    selected_ids: Sequence[str] = (),
) -> bool:
    """Write the query log and retrieval events. Returns success."""
    selected = set(selected_ids)
    try:
        with session_scope() as session:
            existing = session.scalar(select(QueryLog).where(QueryLog.trace_id == record.trace_id))
            if existing is None:
                session.add(
                    QueryLog(
                        trace_id=record.trace_id,
                        question=record.question,
                        strategy=str(record.strategy),
                        answer_preview=record.answer_preview[:4000],
                        grounded=record.grounded,
                        refusal=record.refusal,
                        confidence=record.confidence,
                        citation_count=record.citation_count,
                        used_sql=record.used_sql,
                        sql_statements=record.sql_statements or None,
                        retrieved_ids=record.retrieved_ids or None,
                        retrieved_scores=record.retrieved_scores or None,
                        latency_ms=record.latency_ms,
                        llm_calls=record.llm_calls,
                        prompt_tokens=record.prompt_tokens,
                        completion_tokens=record.completion_tokens,
                        model=record.model,
                        user=record.user,
                        error=record.error,
                    )
                )
            else:
                # Same trace_id re-submitted (retry): update in place, do not duplicate.
                existing.latency_ms = record.latency_ms
                existing.error = record.error
                existing.answer_preview = record.answer_preview[:4000]

            for rank, chunk in enumerate(candidates, start=1):
                chunk_id = getattr(chunk, "chunk_id", None)
                if not chunk_id:
                    continue
                session.add(
                    RetrievalEvent(
                        trace_id=record.trace_id,
                        rank=rank,
                        chunk_id=chunk_id,
                        source_uri=getattr(chunk, "source_uri", "") or "",
                        score=float(getattr(chunk, "score", 0.0) or 0.0),
                        vector_score=getattr(chunk, "vector_score", None),
                        keyword_score=getattr(chunk, "keyword_score", None),
                        rerank_score=getattr(chunk, "rerank_score", None),
                        selected=chunk_id in selected,
                    )
                )
        return True
    except SQLAlchemyError as exc:
        log.warning("trace.persist_failed", trace_id=record.trace_id, error=str(exc))
        return False


def build_record(
    *,
    trace_id: str,
    question: str,
    answer: Answer,
    latency_ms: int,
    retrieved_scores: Sequence[float] = (),
    retrieved_ids: Sequence[str] = (),
    usage: dict[str, int] | None = None,
    user: str | None = None,
    error: str | None = None,
) -> QueryLogRecord:
    """Assemble a :class:`QueryLogRecord` from an answer plus retrieval stats."""
    usage = usage or {}
    return QueryLogRecord(
        trace_id=trace_id,
        question=question,
        strategy=answer.strategy,
        answer_preview=answer.answer[:2000],
        grounded=answer.grounded,
        refusal=answer.refusal,
        confidence=answer.confidence,
        citation_count=len(answer.citations),
        used_sql=answer.used_sql,
        sql_statements=answer.sql_statements,
        retrieved_ids=list(retrieved_ids),
        retrieved_scores=list(retrieved_scores),
        latency_ms=latency_ms,
        llm_calls=int(usage.get("calls", 0)),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        model=answer.model,
        user=user,
        error=error,
        created_at=utcnow(),
    )


def recent_logs(limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    """Most recent queries, newest first.

    Returns an empty list when telemetry storage is unreachable. These endpoints
    are read by operators *during* an incident, which is exactly when the
    database may be the thing that is broken; raising here would replace a
    useful "no rows" answer with a 500.
    """
    try:
        with session_scope() as session:
            rows = session.scalars(
                select(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit).offset(offset)
            ).all()
            return [
                {
                    "trace_id": r.trace_id,
                    "question": r.question,
                    "strategy": r.strategy,
                    "grounded": r.grounded,
                    "refusal": r.refusal,
                    "confidence": r.confidence,
                    "citation_count": r.citation_count,
                    "used_sql": r.used_sql,
                    "latency_ms": r.latency_ms,
                    "model": r.model,
                    "error": r.error,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
    except SQLAlchemyError as exc:
        log.warning("traces.recent_logs_failed", error=str(exc))
        return []


def get_trace(trace_id: str) -> dict[str, Any] | None:
    """Full trace: the query log row plus every candidate that was considered.

    Returns ``None`` when the trace does not exist *or* when telemetry storage is
    unreachable, so a single unavailable trace never becomes a server error.
    """
    try:
        with session_scope() as session:
            row = session.scalar(select(QueryLog).where(QueryLog.trace_id == trace_id))
            if row is None:
                return None
            events = session.scalars(
                select(RetrievalEvent)
                .where(RetrievalEvent.trace_id == trace_id)
                .order_by(RetrievalEvent.rank)
            ).all()
            return {
                "query": {
                    "trace_id": row.trace_id,
                    "question": row.question,
                    "strategy": row.strategy,
                    "answer_preview": row.answer_preview,
                    "grounded": row.grounded,
                    "refusal": row.refusal,
                    "confidence": row.confidence,
                    "citation_count": row.citation_count,
                    "used_sql": row.used_sql,
                    "sql_statements": row.sql_statements or [],
                    "latency_ms": row.latency_ms,
                    "llm_calls": row.llm_calls,
                    "prompt_tokens": row.prompt_tokens,
                    "completion_tokens": row.completion_tokens,
                    "model": row.model,
                    "error": row.error,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                },
                "candidates": [
                    {
                        "rank": e.rank,
                        "chunk_id": e.chunk_id,
                        "source_uri": e.source_uri,
                        "score": e.score,
                        "vector_score": e.vector_score,
                        "keyword_score": e.keyword_score,
                        "rerank_score": e.rerank_score,
                        "selected": e.selected,
                    }
                    for e in events
                ],
            }
    except SQLAlchemyError as exc:
        log.warning("traces.get_trace_failed", trace_id=trace_id, error=str(exc))
        return None


def aggregate_metrics(days: int = 7) -> dict[str, Any]:
    """Operational summary for dashboards and regression gates.

    Returns zeroed counters when telemetry storage is unreachable, so a
    dashboard renders as "no data" rather than failing.
    """
    since = utcnow().timestamp() - days * 86400
    try:
        with session_scope() as session:
            total = session.scalar(
                select(func.count())
                .select_from(QueryLog)
                .where(QueryLog.created_at > _from_epoch(since))
            )
            grounded = session.scalar(
                select(func.count())
                .select_from(QueryLog)
                .where(QueryLog.created_at > _from_epoch(since), QueryLog.grounded.is_(True))
            )
            refusals = session.scalar(
                select(func.count())
                .select_from(QueryLog)
                .where(QueryLog.created_at > _from_epoch(since), QueryLog.refusal.is_(True))
            )
            errors = session.scalar(
                select(func.count())
                .select_from(QueryLog)
                .where(QueryLog.created_at > _from_epoch(since), QueryLog.error.is_not(None))
            )
            avg_latency = session.scalar(
                select(func.avg(QueryLog.latency_ms)).where(
                    QueryLog.created_at > _from_epoch(since)
                )
            )
            by_strategy = dict(
                session.execute(
                    select(QueryLog.strategy, func.count())
                    .where(QueryLog.created_at > _from_epoch(since))
                    .group_by(QueryLog.strategy)
                ).all()
            )
            sql_heavy = session.scalar(
                select(func.count())
                .select_from(QueryLog)
                .where(QueryLog.created_at > _from_epoch(since), QueryLog.used_sql.is_(True))
            )
    except SQLAlchemyError as exc:
        log.warning("traces.aggregate_failed", error=str(exc))
        return {
            "window_days": days,
            "queries": 0,
            "grounded_rate": 0.0,
            "refusal_rate": 0.0,
            "error_rate": 0.0,
            "sql_usage_rate": 0.0,
            "avg_latency_ms": 0.0,
            "by_strategy": {},
            "unavailable": True,
        }

    total = int(total or 0)
    return {
        "window_days": days,
        "queries": total,
        "grounded_rate": round(int(grounded or 0) / total, 4) if total else 0.0,
        "refusal_rate": round(int(refusals or 0) / total, 4) if total else 0.0,
        "error_rate": round(int(errors or 0) / total, 4) if total else 0.0,
        "sql_usage_rate": round(int(sql_heavy or 0) / total, 4) if total else 0.0,
        "avg_latency_ms": round(float(avg_latency or 0.0), 1),
        "by_strategy": {str(k): int(v) for k, v in by_strategy.items()},
    }


def _from_epoch(ts: float):
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ts, tz=UTC)


def purge_logs(older_than_days: int = 30) -> int:
    """Retention job. Returns rows deleted."""
    cutoff = _from_epoch(utcnow().timestamp() - older_than_days * 86400)
    with session_scope() as session:
        # execute() is typed as the broad Result base; a DELETE always yields a
        # CursorResult here, which is the only one carrying rowcount.
        result = cast(
            "CursorResult[Any]",
            session.execute(delete(QueryLog).where(QueryLog.created_at < cutoff)),
        )
        session.execute(delete(RetrievalEvent).where(RetrievalEvent.created_at < cutoff))
        return int(result.rowcount or 0)


__all__ = [
    "aggregate_metrics",
    "build_record",
    "get_trace",
    "persist_query",
    "purge_logs",
    "recent_logs",
]
