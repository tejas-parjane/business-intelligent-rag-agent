"""Structured data ingestion: business table rows -> vectorized prose.

Text-to-SQL answers aggregate over many rows, which is exactly the wrong shape
for a citation. Vectorizing each row separately gives a second retrieval path
that can quote a *specific* customer or order, and lets semantic search find
"our biggest APAC logistics account" without generating SQL first.

Row -> prose matters: an embedding of ``customer_id | 3 | Fabrikam Logistics``
captures almost nothing. A natural sentence carrying the column *names* embeds
far better and produces readable snippets when cited.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy import text as sa_text

from app.config import get_settings
from app.db import vector as vectordb
from app.db.engine import get_sync_engine, session_scope
from app.db.orm import Chunk, Document
from app.ingest.chunking import TextChunk, chunk_table_row
from app.ingest.metadata import build_meta, json_safe, make_document_id
from app.models.domain import IngestReport, SourceKind

# Identifier regex; anything outside this is rejected before it reaches the driver.
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


class TableError(ValueError):
    """Raised for unknown tables, bad predicates or unreadable column metadata."""


@dataclass(slots=True)
class TableSchema:
    name: str
    qualified_name: str
    columns: list[dict[str, Any]]
    row_count: int

    @property
    def column_names(self) -> list[str]:
        return [c["name"] for c in self.columns]

    def as_prompt_catalog(self) -> str:
        lines = [f"TABLE {self.qualified_name}  (~{self.row_count} rows)"]
        for col in self.columns:
            null = "NULL" if col["nullable"] else "NOT NULL"
            lines.append(f"  - {col['name']}: {col['data_type']} {null}")
        return "\n".join(lines)


def validate_identifier(name: str) -> str:
    """Allow-list a SQL identifier. Blocks injection via table/column names."""
    import re

    if not re.fullmatch(_IDENT, name or ""):
        raise TableError(f"Invalid SQL identifier: {name!r}")
    return name


def table_uri(table: str) -> str:
    return f"business://{validate_identifier(table)}"


# --------------------------------------------------------------------------- #
# introspection
# --------------------------------------------------------------------------- #
def list_tables() -> list[str]:
    settings = get_settings()
    with get_sync_engine().connect() as conn:
        rows = conn.execute(
            sa_text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = :schema AND table_type = 'BASE TABLE'
                ORDER BY table_name
                """
            ),
            {"schema": settings.business_schema},
        ).fetchall()
    return [r[0] for r in rows]


def describe_table(table: str, sample: int = 3) -> TableSchema:
    settings = get_settings()
    validate_identifier(table)
    qualified = f"{settings.business_schema}.{table}"
    with get_sync_engine().connect() as conn:
        columns = [
            {
                "name": r[0],
                "data_type": r[1],
                "nullable": r[2] == "YES",
            }
            for r in conn.execute(
                sa_text(
                    """
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_schema = :schema AND table_name = :table
                    ORDER BY ordinal_position
                    """
                ),
                {"schema": settings.business_schema, "table": table},
            ).fetchall()
        ]
        if not columns:
            raise TableError(f"Table {qualified} does not exist or has no columns")
        estimate = int(
            conn.execute(
                sa_text("SELECT reltuples::bigint FROM pg_class WHERE relname = :t"),
                {"t": table},
            ).scalar()
            or 0
        )
        if estimate == 0:  # reltuples is -1/0 until the table is analysed
            estimate = int(conn.execute(sa_text(f"SELECT count(*) FROM {qualified}")).scalar() or 0)

    _ = sample
    return TableSchema(name=table, qualified_name=qualified, columns=columns, row_count=estimate)


def preview_table(table: str, limit: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
    settings = get_settings()
    validate_identifier(table)
    qualified = f"{settings.business_schema}.{table}"
    with get_sync_engine().connect() as conn:
        rows = (
            conn.execute(
                sa_text(f"SELECT * FROM {qualified} LIMIT :lim"), {"lim": max(1, min(limit, 100))}
            )
            .mappings()
            .all()
        )
    if not rows:
        return [], []
    return list(rows[0].keys()), [dict(r) for r in rows]


def validate_where(where: str | None) -> str:
    """Accept a single simple predicate. Rejects anything with a semicolon."""
    if not where or not where.strip():
        return ""
    clause = where.strip()
    if ";" in clause:
        raise TableError("WHERE clause must not contain a semicolon")
    import re

    if re.search(r"\b(union|insert|update|delete|drop|alter|create|copy|grant)\b", clause, re.I):
        raise TableError(f"Disallowed keyword in WHERE clause: {clause!r}")
    return clause


# --------------------------------------------------------------------------- #
# row rendering
# --------------------------------------------------------------------------- #
def _render_value(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Decimal):
        return f"{float(value):,.2f}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def humanize_column(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def render_row(
    row: dict[str, Any],
    *,
    table: str,
    text_columns: list[str],
    label_columns: list[str],
    template: str | None = None,
) -> str:
    """Render one table row as a single natural-language line.

    ``text_columns`` become a prose sentence; ``label_columns`` become explicit
    ``Name: value`` pairs so the embedding sees the column name next to the value.
    """
    parts: list[str] = []

    if template:
        try:
            parts.append(template.format(**row).strip())
        except KeyError as exc:
            raise TableError(f"Template references unknown column {exc}") from exc
    elif text_columns:
        pieces = [
            f"{humanize_column(col)} {_render_value(row[col])}"
            for col in text_columns
            if col in row and row[col] is not None
        ]
        if pieces:
            parts.append(f"{humanize_column(table)} record: " + "; ".join(pieces) + ".")
    else:
        pieces = [
            f"{humanize_column(c)} {_render_value(row[c])}" for c in row if row[c] is not None
        ]
        parts.append(f"{humanize_column(table)} record: " + "; ".join(pieces[:12]) + ".")

    facts = [
        f"{humanize_column(col)}: {_render_value(row[col])}"
        for col in label_columns
        if col in row and row[col] is not None
    ]
    if facts:
        parts.append(" | ".join(facts) + ".")
    return " ".join(parts).strip()


def build_locator(table: str, row: dict[str, Any], pk_columns: list[str]) -> dict[str, Any]:
    """A stable, quotable pointer back to the exact row."""
    locator: dict[str, Any] = {k: _render_value(v) for k, v in row.items() if k in pk_columns}
    locator["__table__"] = table
    return locator


def primary_key_columns(schema: TableSchema) -> list[str]:
    names = [c["name"] for c in schema.columns]
    if "order_id" in names:
        return ["order_id"]
    for candidate in ("customer_id", "product_id", "target_id", "id"):
        if candidate in names:
            return [candidate]
    return [names[0]] if names else []


# --------------------------------------------------------------------------- #
# ingestion
# --------------------------------------------------------------------------- #
def row_to_chunk(
    row: dict[str, Any],
    *,
    table: str,
    ordinal: int,
    document_id: str,
    text_columns: list[str],
    label_columns: list[str],
    template: str | None,
    pk_columns: list[str],
) -> TextChunk:
    text = render_row(
        row,
        table=table,
        text_columns=text_columns,
        label_columns=label_columns,
        template=template,
    )
    locator = build_locator(table, row, pk_columns)
    meta = build_meta(
        source_uri=table_uri(table),
        text=text,
        title=f"{humanize_column(table)} rows",
        source_kind=SourceKind.TABLE,
        section=table,
        extra={"table": table, "row_ordinal": ordinal},
    )
    return chunk_table_row(text, meta, locator, ordinal, document_id=document_id)


async def ingest_table(
    table: str,
    *,
    text_columns: list[str] | None = None,
    label_columns: list[str] | None = None,
    template: str | None = None,
    where: str | None = None,
    limit: int | None = None,
    force: bool = False,
) -> IngestReport:
    """Vectorize every row of ``table`` as its own chunk.

    Args:
        text_columns: columns rendered into the prose sentence.
        label_columns: columns rendered as ``Name: value`` pairs.
        template: optional ``str.format`` template over column names.
        where: simple predicate, e.g. ``"region = 'EMEA'"``.
        limit: cap on rows processed.
    """
    settings = get_settings()
    started = time.perf_counter()
    schema = describe_table(table)
    validate_where(where)

    text_columns = text_columns or _guess_text_columns(schema)
    label_columns = label_columns or [c for c in schema.column_names if c not in text_columns]
    unknown = [c for c in (*text_columns, *label_columns) if c not in schema.column_names]
    if unknown:
        raise TableError(f"Unknown column(s) for {schema.qualified_name}: {', '.join(unknown)}")

    pk_columns = primary_key_columns(schema)
    source_uri = table_uri(table)
    document_id = make_document_id(source_uri, f"{table}:{where or ''}")

    report = IngestReport(
        source_uri=source_uri,
        source_kind=SourceKind.TABLE,
        document_id=document_id,
        embedding_model=settings.embedding_model,
    )

    with session_scope() as session:
        existing = session.get(Document, document_id)
        if existing is not None and not force:
            row_count = session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
            )
            if int(row_count or 0) > 0:
                report.status = "skipped"
                report.chunks_written = 0
                report.warnings.append(
                    f"{table} already ingested ({row_count} rows); pass force=True to rebuild"
                )
                report.duration_ms = int((time.perf_counter() - started) * 1000)
                return report

    # Fetch rows.
    where_sql = f"WHERE {where}" if where else ""
    limit_sql = f"LIMIT {int(limit)}" if limit else ""
    query = f"SELECT * FROM {schema.qualified_name} {where_sql} {limit_sql}".strip()
    with get_sync_engine().connect() as conn:
        rows = [dict(r) for r in conn.execute(sa_text(query)).mappings().all()]

    if not rows:
        report.status = "skipped"
        report.warnings.append("no rows matched")
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        return report

    chunks = [
        row_to_chunk(
            row,
            table=table,
            ordinal=i,
            document_id=document_id,
            text_columns=text_columns,
            label_columns=label_columns,
            template=template,
            pk_columns=pk_columns,
        )
        for i, row in enumerate(rows)
    ]
    report.characters = sum(len(c.text) for c in chunks)

    # Replace any previous vectors for this table, then write the new set.
    with session_scope() as session:
        stale = list(
            session.scalars(select(Chunk.id).where(Chunk.document_id == document_id)).all()
        )
    if stale:
        await vectordb.delete_by_ids(stale, vectordb.COLLECTION_TABLES)

    await vectordb.add_documents(
        [vectordb.chunk_to_document(c) for c in chunks], vectordb.COLLECTION_TABLES
    )

    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            doc = Document(
                id=document_id,
                source_uri=source_uri,
                title=f"{humanize_column(table)} rows",
                source_kind=str(SourceKind.TABLE),
            )
            session.add(doc)
        doc.content_hash = document_id
        doc.doc_metadata = json_safe(
            {
                "table": table,
                "text_columns": text_columns,
                "label_columns": label_columns,
                "where": where,
                "row_count": len(rows),
            }
        )
        session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        for chunk in chunks:
            session.add(
                Chunk(
                    id=chunk.id,
                    document_id=document_id,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    token_estimate=chunk.token_estimate,
                    char_start=0,
                    char_end=len(chunk.text),
                    source_kind=str(SourceKind.TABLE),
                    source_uri=source_uri,
                    title=chunk.title,
                    section=table,
                    row_locator=json_safe(chunk.row_locator),
                    chunk_metadata=json_safe(chunk.to_metadata()),
                )
            )

    report.chunks_written = len(chunks)
    report.duration_ms = int((time.perf_counter() - started) * 1000)
    return report


def _guess_text_columns(schema: TableSchema) -> list[str]:
    """Pick columns that read naturally in a sentence (names, titles, statuses)."""
    preferred = (
        "customer_name",
        "product_name",
        "order_date",
        "status",
        "segment",
        "region",
        "category",
        "quarter",
        "country",
        "industry",
        "channel",
    )
    available = set(schema.column_names)
    return [c for c in preferred if c in available]


__all__ = [
    "TableError",
    "TableSchema",
    "build_locator",
    "describe_table",
    "humanize_column",
    "ingest_table",
    "list_tables",
    "preview_table",
    "primary_key_columns",
    "render_row",
    "row_to_chunk",
    "table_uri",
    "validate_identifier",
    "validate_where",
]
