"""HTTP request/response schemas. Kept free of business logic on purpose."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.domain import Answer, Citation, RetrievalStrategy, SourceKind

HealthStatus = Literal["ok", "degraded", "error"]


class HealthResponse(BaseModel):
    status: HealthStatus
    version: str
    database: str
    llm: str
    collections: dict[str, int] = Field(default_factory=dict)


class AskRequest(BaseModel):
    """Primary query endpoint payload."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50, description="Overrides RETRIEVAL_TOP_K.")
    alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Hybrid weight. 1.0 = pure vector, 0.0 = pure keyword.",
    )
    allow_sql: bool = Field(default=True, description="Permit the agent to query business tables.")
    source_kinds: list[SourceKind] | None = Field(
        default=None, description="Restrict retrieval to these source kinds."
    )
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description='Exact-match metadata filters, e.g. {"source_kind": "document"}.',
    )
    include_debug: bool = False

    @field_validator("question")
    @classmethod
    def _strip_question(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class CitationModel(Citation):
    """Serialized citation (identical shape, separate name for the OpenAPI schema)."""


class AskResponse(BaseModel):
    trace_id: str
    answer: str
    citations: list[CitationModel] = Field(default_factory=list)
    strategy: RetrievalStrategy
    confidence: float
    grounded: bool
    refusal: bool
    used_sql: bool = False
    latency_ms: int
    model: str | None = None
    sql_statements: list[str] = Field(default_factory=list)
    retrieved_scores: list[float] = Field(default_factory=list)
    debug: dict[str, Any] | None = None

    @classmethod
    def from_answer(
        cls, answer: Answer, retrieved_scores: list[float] | None = None
    ) -> AskResponse:
        return cls(
            trace_id=answer.trace_id,
            answer=answer.answer,
            citations=[CitationModel.model_validate(c.model_dump()) for c in answer.citations],
            strategy=answer.strategy,
            confidence=answer.confidence,
            grounded=answer.grounded,
            refusal=answer.refusal,
            used_sql=answer.used_sql,
            latency_ms=answer.latency_ms or 0,
            model=answer.model,
            sql_statements=answer.sql_statements,
            retrieved_scores=retrieved_scores or [],
        )


class AskDebug(BaseModel):
    """Raw intermediate state. Only returned when ``include_debug`` is true."""

    retrieved: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    sql_results: list[dict[str, Any]] = Field(default_factory=list)


class DocumentIngestRequest(BaseModel):
    """Ingest already-materialized text (used by the API, not by the CLI)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    source_uri: str = Field(min_length=1, description="Stable identifier, e.g. memos://q3-plan.md")
    title: str | None = None
    source_kind: SourceKind = SourceKind.DOCUMENT
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    sources: list[dict[str, Any]] = Field(default_factory=list)
    total_chunks: int = 0
    duration_ms: int = 0


class TableIngestRequest(BaseModel):
    """Serialize a business table into vectorized prose rows."""

    model_config = ConfigDict(extra="forbid")

    table: str = Field(description="Table name inside BUSINESS_SCHEMA.")
    text_columns: list[str] = Field(default_factory=list)
    label_columns: list[str] = Field(
        default_factory=list,
        description="Columns rendered as 'name: value' pairs in the prose row.",
    )
    template: str | None = Field(
        default=None, description="Optional str.format template using {column} placeholders."
    )
    limit: int | None = Field(default=None, ge=1, le=100_000)
    where: str | None = Field(
        default=None, description="Optional simple SQL predicate, e.g. \"region = 'EU'\"."
    )
    collection: str | None = None


class TablePreviewRequest(BaseModel):
    table: str
    limit: int = Field(default=5, ge=1, le=100)


class TableColumn(BaseModel):
    name: str
    data_type: str
    nullable: bool
    sample: Any | None = None


class TablePreviewResponse(BaseModel):
    table: str
    row_count_estimate: int
    columns: list[TableColumn] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)


class QueryLogResponse(BaseModel):
    trace_id: str
    question: str
    strategy: RetrievalStrategy
    grounded: bool
    confidence: float
    citation_count: int
    used_sql: bool
    latency_ms: int
    model: str | None
    created_at: str
    error: str | None = None


class DeleteDocumentResponse(BaseModel):
    source_uri: str
    chunks_deleted: int


class ErrorResponse(BaseModel):
    error: str
    detail: str
    trace_id: str | None = None
