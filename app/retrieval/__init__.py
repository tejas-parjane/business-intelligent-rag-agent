"""Retrieval: hybrid vector + keyword search with RRF fusion and optional reranking."""

from app.retrieval.hybrid import (
    RetrievalTrace,
    reciprocal_rank_fusion,
    retrieve,
    retrieve_for_source_kind,
    to_tsquery,
)
from app.retrieval.rerank import rerank, scorer_name

__all__ = [
    "RetrievalTrace",
    "reciprocal_rank_fusion",
    "rerank",
    "retrieve",
    "retrieve_for_source_kind",
    "scorer_name",
    "to_tsquery",
]
