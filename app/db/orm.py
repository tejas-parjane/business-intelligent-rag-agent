"""SQLAlchemy ORM models for RAG provenance and telemetry.

The pgvector embedding table itself is owned by ``langchain_postgres``
(``rag.langchain_pg_embedding``). We mirror every chunk here so that we can do
keyword search, show provenance and record lineage without giving up the vector
index. The join key is ``chunk.id``, which we also use as the pgvector row id.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import get_settings

RAG_SCHEMA = get_settings().rag_schema


class Base(DeclarativeBase):
    """Declarative base bound to the ``rag`` schema.

    A ``MetaData`` object (not a dict) carries the schema, so CREATE TABLE and
    every index declared alongside a table land in ``rag`` automatically.
    """

    metadata = MetaData(schema=RAG_SCHEMA)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class Document(Base, TimestampMixin):
    """One logical source document, keyed by a stable ``source_uri``."""

    __tablename__ = "document"
    __table_args__ = (Index("ix_document_source_kind", "source_kind"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_uri: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    first_ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(nullable=False, default=True)

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan", lazy="selectin"
    )


class Chunk(Base):
    """A retrievable passage. Its ``id`` is also the pgvector embedding row id."""

    __tablename__ = "chunk"
    __table_args__ = (
        Index("ix_chunk_document_ordinal", "document_id", "ordinal"),
        Index("ix_chunk_source_kind", "source_kind"),
        # NOTE: `search_vector` (weighted tsvector + GIN index) is a generated
        # column that only sql/init_db.sql can create. Do not bootstrap this schema
        # with Base.metadata.create_all -- it would omit the column and the keyword
        # search path would break at runtime. Always use run_init_sql().
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{RAG_SCHEMA}.document.id", ondelete="CASCADE"), nullable=False
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_estimate: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    source_uri: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(String(512), nullable=True)
    row_locator: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class IngestRun(Base):
    """Audit trail for one invocation of the ingestion pipeline."""

    __tablename__ = "ingest_run"
    __table_args__ = (Index("ix_ingest_run_started_at", "started_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    chunks_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunks_deleted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    characters: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class QueryLog(Base):
    """Per-question telemetry: latency, strategy, grounding, token spend."""

    __tablename__ = "query_log"
    __table_args__ = (
        Index("ix_query_log_created_at", "created_at"),
        Index("ix_query_log_strategy", "strategy"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    answer_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")
    grounded: Mapped[bool] = mapped_column(nullable=False, default=True)
    refusal: Mapped[bool] = mapped_column(nullable=False, default=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    citation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    used_sql: Mapped[bool] = mapped_column(nullable=False, default=False)
    sql_statements: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    retrieved_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    retrieved_scores: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Mapped to user_name because `user` is reserved in PostgreSQL 18; the
    # Python-facing attribute stays `user` so callers are unaffected.
    user: Mapped[str | None] = mapped_column("user_name", String(128), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )


class RetrievalEvent(Base):
    """Per-retrieval-call trace, so quality regressions are diagnosable after the fact."""

    __tablename__ = "retrieval_event"
    __table_args__ = (Index("ix_retrieval_event_trace_id", "trace_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_uri: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    vector_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    keyword_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rerank_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    selected: Mapped[bool] = mapped_column(nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


__all__ = [
    "Base",
    "Chunk",
    "Document",
    "IngestRun",
    "QueryLog",
    "RetrievalEvent",
]
