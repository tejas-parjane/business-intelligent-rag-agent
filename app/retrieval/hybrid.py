"""Hybrid retrieval: pgvector + PostgreSQL full-text, fused with RRF.

Why two retrievers rather than one:

* **Vector search** finds paraphrase ("how much did we make" ~ "revenue") but is
  blind to exact identifiers. A question naming ``Fabrikam Logistics`` or order
  ``1020`` ranks poorly on cosine similarity, because a single rare token barely
  moves an embedding.
* **Full-text search** nails identifiers, product codes and quoted phrases, but
  fails on paraphrase and on questions whose terms simply do not appear in the
  document ("why did churn rise?" against a memo that says "retention declined").

Fusion uses Reciprocal Rank Fusion rather than a weighted score sum. RRF only
needs each retriever's *ranking*, so it is immune to the fact that cosine
similarity (0..1) and ``ts_rank_cd`` (0..~0.1) live on incomparable scales -- a
weighted sum would require per-corpus calibration that silently rots as the
corpus changes. ``alpha`` therefore selects the candidate pool per retriever
rather than blending scores.

The keyword side joins to the provenance tables, so keyword hits also carry the
metadata needed to build a citation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text as sa_text

from app.config import get_settings
from app.db import vector as vectordb
from app.db.engine import get_sync_engine
from app.models.domain import RetrievalStrategy, RetrievedChunk, SourceKind
from app.retrieval.rerank import rerank

RRF_K = 60.0
"""Rank-fusion damping constant. Larger values flatten the contribution of the
top ranks; 60 is the value from the original RRF paper and is rarely worth tuning."""


@dataclass(slots=True)
class RetrievalTrace:
    """Everything the retriever did, for logging and offline analysis."""

    query: str
    strategy: RetrievalStrategy
    alpha: float
    candidate_k: int
    vector_ids: list[str] = field(default_factory=list)
    keyword_ids: list[str] = field(default_factory=list)
    selected_ids: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    # Partial-failure diagnostics live here, not in `counts`: that dict is typed
    # int-valued and is persisted verbatim as a telemetry payload.
    vector_error: str | None = None
    duration_ms: int = 0


# --------------------------------------------------------------------------- #
# query preparation
# --------------------------------------------------------------------------- #
_TS_STOP = re.compile(r"[^\w\s]", re.UNICODE)


def to_tsquery(query: str) -> str:
    """Build a safe ``websearch_to_tsquery``-style AND/OR query.

    Operators and quotes are stripped rather than escaped: a malformed tsquery
    raises inside PostgreSQL, which would fail the whole request, and full-text
    is a recall path that the vector side can cover anyway.
    """
    cleaned = _TS_STOP.sub(" ", query.lower())
    tokens = [t for t in cleaned.split() if len(t) > 1 and not t.isdigit()]
    if not tokens:
        return ""
    return " OR ".join(tokens)


# --------------------------------------------------------------------------- #
# individual retrievers
# --------------------------------------------------------------------------- #
def _vector_search_sync(
    query: str,
    k: int,
    collection: str,
    metadata_filter: dict[str, Any] | None,
) -> list[tuple[str, str, float, dict[str, Any]]]:
    """pgvector search. pgvector returns cosine *distance*; converted to similarity."""
    store = vectordb.get_store(collection)
    results = store.similarity_search_with_score(query, k=k, filter=metadata_filter or None)
    out: list[tuple[str, str, float, dict[str, Any]]] = []
    for doc, distance in results:
        similarity = 1.0 - float(distance)
        out.append((str(doc.id or ""), doc.page_content, similarity, dict(doc.metadata or {})))
    return out


def _keyword_search_sync(
    query: str,
    k: int,
    source_kinds: Sequence[SourceKind] | None,
    metadata_filter: dict[str, Any] | None,
) -> list[tuple[str, str, float, dict[str, Any]]]:
    """Weighted ts_rank_cd search over ``rag.chunk``."""
    settings = get_settings()
    tsquery = to_tsquery(query)
    if not tsquery:
        return []

    clauses: list[str] = []
    params: dict[str, Any] = {"k": k, "tsquery": tsquery}
    if source_kinds:
        kinds = [str(s) for s in source_kinds]
        clauses.append("c.source_kind = ANY(:kinds)")
        params["kinds"] = kinds
    for key, value in (metadata_filter or {}).items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue  # never interpolate an unvalidated key into SQL
        clauses.append(f"c.metadata ->> :key_{key} = :val_{key}")
        params[f"key_{key}"] = key
        params[f"val_{key}"] = str(value)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT c.id, c.text, c.source_uri, c.title, c.page, c.section,
               c.source_kind, c.row_locator, c.metadata,
               ts_rank_cd(c.search_vector, websearch_to_tsquery('english', :tsquery)) AS rank
        FROM {settings.rag_schema}.chunk c
        {where}
        ORDER BY rank DESC, c.id
        LIMIT :k
    """
    with get_sync_engine().connect() as conn:
        rows = conn.execute(sa_text(sql), params).mappings().all()

    out = []
    for row in rows:
        out.append(
            (
                row["id"],
                row["text"],
                float(row["rank"] or 0.0),
                {
                    "source_uri": row["source_uri"],
                    "title": row["title"],
                    "page": row["page"],
                    "section": row["section"],
                    "source_kind": row["source_kind"],
                    "row_locator": row["row_locator"],
                    **(row["metadata"] or {}),
                },
            )
        )
    return out


# --------------------------------------------------------------------------- #
# fusion
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    weights: list[float] | None = None,
    k: float = RRF_K,
) -> dict[str, float]:
    """Fuse rankings by ``sum(weight / (k + rank))``. Ties broken by first list."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for ids, weight in zip(ranked_lists, weights, strict=True):
        for rank, doc_id in enumerate(ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank)
    return fused


def _build_chunk(
    chunk_id: str,
    text: str,
    meta: dict[str, Any],
    score: float,
    vector_score: float | None,
    keyword_score: float | None,
) -> RetrievedChunk:
    source_kind = meta.get("source_kind", SourceKind.DOCUMENT.value)
    try:
        kind = SourceKind(str(source_kind))
    except ValueError:
        kind = SourceKind.DOCUMENT
    row_locator = meta.get("row_locator")
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        vector_score=vector_score,
        keyword_score=keyword_score,
        source_kind=kind,
        source_uri=str(meta.get("source_uri", "")),
        title=str(meta.get("title", "")),
        page=meta.get("page"),
        section=meta.get("section"),
        row_locator=row_locator if isinstance(row_locator, dict) else None,
        metadata={
            k: v
            for k, v in meta.items()
            if k not in {"source_uri", "title", "page", "section", "row_locator"}
        },
    )


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
async def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    candidate_k: int | None = None,
    alpha: float | None = None,
    source_kinds: Sequence[SourceKind] | None = None,
    filters: dict[str, Any] | None = None,
    do_rerank: bool | None = None,
) -> tuple[list[RetrievedChunk], RetrievalTrace]:
    """Retrieve the most relevant chunks for ``query``.

    Args:
        top_k: how many chunks to return after fusion/reranking.
        candidate_k: per-retriever pool size before fusion.
        alpha: 1.0 = vector only, 0.0 = keyword only. Intermediate = both.
        source_kinds: restrict to document and/or table chunks.
        filters: exact-match metadata filters (e.g. ``{"fiscal_year": "2025"}``).
        do_rerank: override the configured rerank switch.

    Returns:
        ``(chunks, trace)``. ``chunks`` is empty -- never an error -- when nothing
        matches or the vector store is unavailable.
    """
    import asyncio
    import time

    settings = get_settings()
    started = time.perf_counter()

    final_k = top_k or settings.retrieval_top_k
    pool = candidate_k or settings.retrieval_candidate_k
    weight = settings.retrieval_alpha if alpha is None else max(0.0, min(1.0, alpha))
    pool = max(pool, final_k)

    trace = RetrievalTrace(
        query=query, strategy=RetrievalStrategy.NONE, alpha=weight, candidate_k=pool
    )

    vector_hits: list[tuple[str, str, float, dict[str, Any]]] = []
    keyword_hits: list[tuple[str, str, float, dict[str, Any]]] = []
    vector_error: str | None = None

    if weight > 0:
        collection = (
            vectordb.COLLECTION_TABLES
            if source_kinds == [SourceKind.TABLE]
            else vectordb.COLLECTION_DOCUMENTS
        )
        try:
            vector_hits = await asyncio.to_thread(
                _vector_search_sync, query, pool, collection, filters
            )
        except Exception as exc:
            vector_error = f"{type(exc).__name__}: {exc}"
            if source_kinds is None and source_kinds != [SourceKind.TABLE]:
                try:
                    vector_hits = await asyncio.to_thread(
                        _vector_search_sync, query, pool, vectordb.COLLECTION_TABLES, filters
                    )
                except Exception:
                    vector_hits = []

    if weight < 1.0:
        try:
            keyword_hits = await asyncio.to_thread(
                _keyword_search_sync, query, pool, source_kinds, filters
            )
        except Exception as exc:
            if vector_error is None:
                vector_error = f"keyword search unavailable: {type(exc).__name__}"

    trace.vector_ids = [h[0] for h in vector_hits]
    trace.keyword_ids = [h[0] for h in keyword_hits]

    if not vector_hits and not keyword_hits:
        trace.duration_ms = int((time.perf_counter() - started) * 1000)
        trace.counts = {"vector": 0, "keyword": 0, "fused": 0, "selected": 0}
        return [], trace

    if not vector_hits:
        strategy = RetrievalStrategy.KEYWORD
    elif not keyword_hits:
        strategy = RetrievalStrategy.VECTOR
    else:
        strategy = RetrievalStrategy.HYBRID
    trace.strategy = strategy

    by_id: dict[str, RetrievedChunk] = {}
    for chunk_id, text, similarity, meta in vector_hits:
        by_id[chunk_id] = _build_chunk(chunk_id, text, meta, similarity, similarity, None)
    for chunk_id, text, rank, meta in keyword_hits:
        if chunk_id in by_id:
            by_id[chunk_id].keyword_score = rank
        else:
            by_id[chunk_id] = _build_chunk(chunk_id, text, meta, rank, None, rank)

    if len(vector_hits) > 1 and len(keyword_hits) > 1:
        fused = reciprocal_rank_fusion(
            [trace.vector_ids, trace.keyword_ids],
            weights=[weight, 1.0 - weight],
        )
        for chunk_id, chunk in by_id.items():
            if chunk_id in fused:
                chunk.score = fused[chunk_id]

    ranked = sorted(by_id.values(), key=lambda c: c.score, reverse=True)[:pool]
    trace.counts = {
        "vector": len(vector_hits),
        "keyword": len(keyword_hits),
        "fused": len(by_id),
    }
    if vector_error:
        trace.vector_error = vector_error

    use_rerank = settings.rerank_enabled if do_rerank is None else do_rerank
    if use_rerank and len(ranked) > 1:
        selected = await rerank(query, ranked, top_n=final_k)
    else:
        selected = ranked[:final_k]

    trace.selected_ids = [c.chunk_id for c in selected]
    trace.counts["selected"] = len(selected)
    trace.duration_ms = int((time.perf_counter() - started) * 1000)
    return selected, trace


async def retrieve_for_source_kind(
    query: str, source_kind: SourceKind, **kwargs
) -> tuple[list[RetrievedChunk], RetrievalTrace]:
    return await retrieve(query, source_kinds=[source_kind], **kwargs)


__all__ = [
    "RRF_K",
    "RetrievalTrace",
    "reciprocal_rank_fusion",
    "retrieve",
    "retrieve_for_source_kind",
    "to_tsquery",
]
