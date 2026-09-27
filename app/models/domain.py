"""Core domain types shared by every layer of the pipeline.

These are deliberately separate from the HTTP request/response models in
``app.models.api``: the domain layer must not know that it is exposed over HTTP.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    """Timezone-aware current time (kept in one place for testability)."""
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex


class SourceKind(StrEnum):
    """Where a piece of knowledge came from."""

    DOCUMENT = "document"
    """A free-text artefact (PDF, Markdown, HTML, ...) chunked and embedded."""

    TABLE = "table"
    """A row of a business table serialized to prose and embedded."""


class RetrievalStrategy(StrEnum):
    """How the router chose to satisfy a question."""

    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    SQL = "sql"
    NONE = "none"


class Citation(BaseModel):
    """A single, verifiable pointer back to the evidence behind an answer."""

    model_config = ConfigDict(frozen=True)

    citation_id: str = Field(description="Stable id referenced from the answer text, e.g. [C1].")
    source_kind: SourceKind
    source_uri: str = Field(description="File path, URL or business://table/row locator.")
    title: str = Field(description="Human readable label for the source.")
    snippet: str = Field(default="", description="Verbatim excerpt actually used.")
    score: float | None = Field(default=None, description="Retrieval score, higher is better.")
    page: int | None = None
    section: str | None = None
    row_locator: dict[str, Any] | None = Field(
        default=None, description="Primary-key style locator for table-backed evidence."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("snippet")
    @classmethod
    def _trim_snippet(cls, v: str) -> str:
        return v.strip()


class RetrievedChunk(BaseModel):
    """A candidate passage plus the provenance needed to cite it."""

    chunk_id: str
    text: str
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    source_kind: SourceKind = SourceKind.DOCUMENT
    source_uri: str = ""
    title: str = ""
    page: int | None = None
    section: str | None = None
    row_locator: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_citation(self, citation_id: str, snippet_chars: int = 320) -> Citation:
        snippet = self.text.strip()
        if len(snippet) > snippet_chars:
            snippet = snippet[:snippet_chars].rsplit(" ", 1)[0] + "…"
        return Citation(
            citation_id=citation_id,
            source_kind=self.source_kind,
            source_uri=self.source_uri,
            title=self.title or self.source_uri,
            snippet=snippet,
            score=self.score,
            page=self.page,
            section=self.section,
            row_locator=self.row_locator,
            metadata=self.metadata,
        )


class Answer(BaseModel):
    """The final, cited response returned to the caller."""

    answer: str = Field(description="Natural-language answer with inline [Cn] citations.")
    citations: list[Citation] = Field(default_factory=list)
    strategy: RetrievalStrategy = RetrievalStrategy.NONE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    used_sql: bool = False
    sql_statements: list[str] = Field(default_factory=list)
    refusal: bool = Field(default=False, description="True when the agent declined to answer.")
    grounded: bool = Field(
        default=True, description="False when claims lacked supporting evidence."
    )
    model: str | None = None
    latency_ms: int | None = None
    trace_id: str = Field(default_factory=new_id)
    debug: dict[str, Any] | None = Field(
        default=None, description="Intermediate state; populated only when requested."
    )

    @property
    def cited_ids(self) -> set[str]:
        """Citation ids actually referenced in the answer body."""
        import re

        return set(re.findall(r"\[(C\d+)\]", self.answer))


class SqlResult(BaseModel):
    """Outcome of one text-to-SQL round trip."""

    question: str
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str | None = None
    duration_ms: int = 0
    explanation: str | None = None

    def as_table_markdown(self, max_rows: int = 25) -> str:
        """Render as a compact Markdown table for the LLM and for logs."""
        if not self.rows:
            return "_(no rows)_"
        head = self.columns or list(self.rows[0].keys())
        shown = self.rows[:max_rows]
        lines = [
            "| " + " | ".join(str(h) for h in head) + " |",
            "| " + " | ".join("---" for _ in head) + " |",
        ]
        for row in shown:
            lines.append("| " + " | ".join(_cell(row.get(h)) for h in head) + " |")
        table = "\n".join(lines)
        if self.row_count > len(shown):
            table += f"\n\n_({self.row_count} rows total, showing {len(shown)})_"
        return table


def _cell(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, float):
        return f"{value:,.4g}"
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text[:120] + ("…" if len(text) > 120 else "")


class IngestReport(BaseModel):
    """Result of an ingestion run, per source."""

    source_uri: str
    source_kind: SourceKind
    document_id: str = Field(default_factory=new_id)
    chunks_written: int = 0
    chunks_replaced: int = 0
    characters: int = 0
    embedding_model: str = ""
    status: Literal["ok", "skipped", "failed"] = "ok"
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: int = 0


class QueryLogRecord(BaseModel):
    """Persisted per-query telemetry, also emitted to the application log."""

    trace_id: str
    question: str
    strategy: RetrievalStrategy
    answer_preview: str = ""
    grounded: bool = True
    refusal: bool = False
    confidence: float = 0.0
    citation_count: int = 0
    used_sql: bool = False
    sql_statements: list[str] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    retrieved_scores: list[float] = Field(default_factory=list)
    latency_ms: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None
    user: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- #
# deterministic id helpers
# --------------------------------------------------------------------------- #
def stable_id(*parts: str, length: int = 32) -> str:
    """Content-addressed id so re-ingesting the same source does not duplicate rows."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:length]


PositiveInt = Annotated[int, Field(gt=0)]
