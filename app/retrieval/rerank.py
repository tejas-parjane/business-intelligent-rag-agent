"""Cross-encoder reranking (optional second-stage).

Reranking roughly doubles retrieval cost, so it is skipped unless configured.
The scorer is pluggable and resolved in this order:

1. ``RERANK_MODEL`` naming a Cohere model -> ``langchain_cohere``.
2. ``RERANK_MODEL`` naming a Jina model -> ``langchain_community`` Jina reranker.
3. Neither -> a local lexical n-gram overlap heuristic.

The fallback is intentional rather than a stub: it always populates
``rerank_score``, so scores stay comparable between a laptop with no rerank
endpoint and production with a real cross-encoder, and the evaluation harness
can attribute quality changes to the reranker rather than to missing data.

Reranking is an optimisation, never a requirement: any provider failure degrades
to the heuristic instead of failing the request.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from langchain_core.documents import Document

from app.config import get_settings
from app.models.domain import RetrievedChunk

# query terms ignored by the lexical fallback scorer
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "what",
        "which",
        "how",
        "many",
        "much",
        "do",
        "does",
        "did",
        "we",
        "our",
        "us",
        "you",
        "your",
        "it",
        "its",
        "that",
        "this",
    ]
)

Scorer = Callable[[str, list[Document]], list[tuple[Document, float]]]


def _grams(value: str, n: int = 2) -> set[str]:
    words = [w for w in re_split(value) if len(w) > 1 and w not in _STOPWORDS]
    singles = set(words)
    singles.update(" ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1)))
    return singles


def re_split(value: str) -> list[str]:
    """Split on any non-alphanumeric, lowercased."""
    out, buf = [], []
    for ch in value.lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out


def lexical_overlap(query: str, text: str, *, n: int = 2) -> float:
    """n-gram overlap of the query against the text, in [0, 1]."""
    q = _grams(query, n)
    if not q:
        return 0.0
    return len(q & _grams(text, n)) / len(q)


def _cohere_scorer(model: str) -> Scorer | None:
    try:
        from langchain_cohere import CohereRerank
    except ImportError:
        return None

    compressor = CohereRerank(model=model)

    def score(query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        compressed = compressor.compress_documents(docs, query)
        out = []
        for doc in compressed:
            value = doc.metadata.get("relevance_score")
            out.append((doc, float(value) if value is not None else 0.0))
        return out

    return score


def _jina_scorer(model: str) -> Scorer | None:
    try:
        from langchain_community.document_compressors import JinaRerank
    except ImportError:
        return None

    compressor = JinaRerank(model=model)

    def score(query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        compressed = compressor.compress_documents(docs, query)
        return [(doc, float(doc.metadata.get("relevance_score", 0.0))) for doc in compressed]

    return score


def _resolve_scorer() -> tuple[Scorer, str]:
    """Pick a rerank provider, falling back to local lexical overlap."""
    model = get_settings().rerank_model
    if model:
        lowered = model.lower()
        if "cohere" in lowered:
            scorer = _cohere_scorer(model)
            if scorer:
                return scorer, f"cohere:{model}"
        if "jina" in lowered:
            scorer = _jina_scorer(model)
            if scorer:
                return scorer, f"jina:{model}"

    def local(query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        return [(doc, lexical_overlap(query, doc.page_content)) for doc in docs]

    return local, "lexical-overlap"


def scorer_name() -> str:
    """Which reranker is active. Recorded in evaluation output."""
    return _resolve_scorer()[1]


def _to_documents(chunks: list[RetrievedChunk]) -> list[Document]:
    return [
        Document(
            id=c.chunk_id,
            page_content=c.text,
            metadata={
                "chunk_id": c.chunk_id,
                "source_uri": c.source_uri,
                "title": c.title,
                "source_kind": str(c.source_kind),
            },
        )
        for c in chunks
    ]


async def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """Rerank ``chunks`` against ``query``, returning the best ``top_n``."""
    if not chunks:
        return []

    settings = get_settings()
    keep = top_n or settings.rerank_top_n
    if not settings.rerank_enabled or len(chunks) == 1:
        return chunks[:keep]

    scorer, _ = _resolve_scorer()
    by_id = {c.chunk_id: c for c in chunks}

    try:
        scored = await asyncio.to_thread(scorer, query, _to_documents(chunks))
    except Exception:
        scored = [(doc, lexical_overlap(query, doc.page_content)) for doc in _to_documents(chunks)]

    out: list[RetrievedChunk] = []
    for doc, score in scored:
        original = by_id.get(doc.id or "")
        if original is None:
            continue
        original.rerank_score = float(score)
        out.append(original)

    out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
    return out[:keep]


__all__ = [
    "Scorer",
    "lexical_overlap",
    "re_split",
    "rerank",
    "scorer_name",
]
