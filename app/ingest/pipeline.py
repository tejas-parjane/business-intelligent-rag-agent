"""Ingestion pipeline: files/text -> chunks -> embeddings -> pgvector + provenance.

The write path is deliberately idempotent. Re-ingesting an unchanged source
produces the same content-addressed chunk ids, so the pipeline detects "nothing
changed" and skips the embedding call entirely. When content *has* changed we
delete the previous chunks (both provenance rows and vector rows) before writing
the new set, which prevents orphaned vectors from surfacing in search results.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select

from app.config import get_settings
from app.db import vector as vectordb
from app.db.engine import session_scope
from app.db.orm import Chunk, Document, IngestRun
from app.ingest.chunking import TextChunk, chunk_text, summarize
from app.ingest.loaders import LoaderError, discover_files, load_path
from app.ingest.metadata import (
    build_meta,
    infer_title,
    json_safe,
    make_document_id,
    merge_metadata,
    uri_for_path,
)
from app.models.domain import IngestReport, SourceKind, new_id


@dataclass(slots=True)
class ExistingDocument:
    id: str
    content_hash: str | None
    chunk_ids: list[str]


def _lookup_document(session, source_uri: str) -> ExistingDocument | None:
    doc = session.scalar(select(Document).where(Document.source_uri == source_uri))
    if doc is None:
        return None
    chunk_ids = list(session.scalars(select(Chunk.id).where(Chunk.document_id == doc.id)).all())
    return ExistingDocument(id=doc.id, content_hash=doc.content_hash, chunk_ids=chunk_ids)


def _write_provenance(session, meta, chunks: list[TextChunk]) -> None:
    """Upsert the document row and replace its chunk rows."""
    document_id = (
        chunks[0].document_id if chunks else make_document_id(meta.source_uri, meta.content_hash)
    )

    existing = session.get(Document, document_id)
    if existing is None:
        # Same URI, new content -> the old row (with a different id) is removed.
        # execute(), not scalar(): a DELETE returns no rows, so asking for a
        # scalar would raise ResourceClosedError.
        session.execute(
            delete(Document).where(
                Document.source_uri == meta.source_uri, Document.id != document_id
            )
        )
        existing = Document(
            id=document_id,
            source_uri=meta.source_uri,
            title=meta.title,
            source_kind=str(meta.source_kind),
        )
        session.add(existing)

    existing.title = meta.title
    existing.source_kind = str(meta.source_kind)
    existing.content_hash = meta.content_hash
    existing.doc_metadata = json_safe(meta.extra)
    existing.is_active = True
    existing.last_ingested_at = func.now()

    session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    for chunk in chunks:
        session.add(
            Chunk(
                id=chunk.id,
                document_id=document_id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                token_estimate=chunk.token_estimate,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                source_kind=str(chunk.source_kind),
                source_uri=chunk.source_uri,
                title=chunk.title,
                page=chunk.page,
                section=chunk.section,
                row_locator=json_safe(chunk.row_locator) if chunk.row_locator else None,
                chunk_metadata=json_safe(chunk.to_metadata()),
            )
        )


def _record_run(
    session,
    *,
    run_id: str,
    report: IngestReport,
    embedding_model: str,
    chunks_deleted: int,
) -> None:
    session.add(
        IngestRun(
            id=new_id(),
            run_id=run_id,
            source_uri=report.source_uri,
            source_kind=str(report.source_kind),
            status=report.status,
            chunks_written=report.chunks_written,
            chunks_deleted=chunks_deleted,
            characters=report.characters,
            embedding_model=embedding_model,
            message=report.error or ("; ".join(report.warnings) or None),
            duration_ms=report.duration_ms,
        )
    )


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #
async def ingest_text(
    text: str,
    *,
    source_uri: str,
    title: str | None = None,
    source_kind: SourceKind = SourceKind.DOCUMENT,
    metadata: dict[str, Any] | None = None,
    force: bool = False,
    run_id: str | None = None,
) -> IngestReport:
    """Ingest a single in-memory document. Used by the HTTP API and by tests."""
    settings = get_settings()
    started = time.perf_counter()
    run = run_id or new_id()
    report = IngestReport(source_uri=source_uri, source_kind=source_kind)
    report.embedding_model = settings.embedding_model

    if not text.strip():
        report.status = "skipped"
        report.warnings.append("empty text")
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        return report

    resolved_title = title or infer_title(text, Path(source_uri), {})
    meta = build_meta(
        source_uri=source_uri,
        text=text,
        title=resolved_title,
        source_kind=source_kind,
        extra=merge_metadata({}, metadata or {}),
    )
    report.document_id = make_document_id(source_uri, meta.content_hash)
    report.characters = len(text)

    chunks = chunk_text(text, meta, document_id=report.document_id)
    if not chunks:
        report.status = "skipped"
        report.warnings.append("produced no chunks")
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        return report

    with session_scope() as session:
        existing = _lookup_document(session, source_uri)
        if existing and existing.content_hash == meta.content_hash and not force:
            report.status = "skipped"
            report.warnings.append("content hash unchanged; no re-embed performed")
            report.chunks_written = 0
            report.document_id = existing.id
            report.duration_ms = int((time.perf_counter() - started) * 1000)
            return report

        collection = vectordb.COLLECTIONS.get(source_kind, vectordb.COLLECTION_DOCUMENTS)
        deleted = 0
        if existing:
            # Remove stale vectors from every collection the source may have used.
            for name in set(vectordb.COLLECTIONS.values()) | {collection}:
                await vectordb.delete_by_ids(existing.chunk_ids, name)
            session.execute(delete(Chunk).where(Chunk.document_id == existing.id))
            deleted = len(existing.chunk_ids)

        await vectordb.add_documents([vectordb.chunk_to_document(c) for c in chunks], collection)
        _write_provenance(session, meta, chunks)
        _record_run(
            session,
            run_id=run,
            report=report,
            embedding_model=settings.embedding_model,
            chunks_deleted=deleted,
        )

    report.chunks_written = len(chunks)
    report.chunks_replaced = deleted
    report.duration_ms = int((time.perf_counter() - started) * 1000)
    report.warnings.extend(_quality_warnings(chunks))
    return report


async def ingest_file(
    path: Path,
    *,
    docs_root: Path | None = None,
    metadata: dict[str, Any] | None = None,
    force: bool = False,
    run_id: str | None = None,
) -> IngestReport:
    """Ingest one file from disk."""
    started = time.perf_counter()
    run = run_id or new_id()
    source_uri = uri_for_path(path, docs_root)
    report = IngestReport(source_uri=source_uri, source_kind=SourceKind.DOCUMENT)
    report.embedding_model = get_settings().embedding_model

    try:
        loaded = load_path(path)
    except LoaderError as exc:
        report.status = "failed"
        report.error = str(exc)
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        with session_scope() as session:
            _record_run(
                session,
                run_id=run,
                report=report,
                embedding_model=report.embedding_model,
                chunks_deleted=0,
            )
        return report

    report = await ingest_text(
        loaded.text,
        source_uri=source_uri,
        title=loaded.metadata.get("title") or infer_title(loaded.text, path, loaded.metadata),
        source_kind=SourceKind.DOCUMENT,
        metadata=merge_metadata(loaded.metadata, metadata or {}),
        force=force,
        run_id=run,
    )
    report.duration_ms = int((time.perf_counter() - started) * 1000)
    return report


async def ingest_path(
    root: Path,
    *,
    docs_root: Path | None = None,
    metadata: dict[str, Any] | None = None,
    force: bool = False,
    recursive: bool = True,
    on_report=None,
) -> list[IngestReport]:
    """Ingest a file or a directory tree. One failure does not abort the batch."""
    docs_root = docs_root or (root if root.is_dir() else root.parent)
    files = discover_files(root, recursive=recursive)
    reports: list[IngestReport] = []
    for file_path in files:
        report = await ingest_file(file_path, docs_root=docs_root, metadata=metadata, force=force)
        reports.append(report)
        if on_report is not None:
            on_report(report)
    return reports


def _quality_warnings(chunks: Sequence[TextChunk]) -> list[str]:
    """Surface chunking pathologies so bad input is visible in the ingest report."""
    stats = summarize(list(chunks))
    warnings: list[str] = []
    if chunks:
        tiny = sum(1 for c in chunks if len(c.text) < 40)
        if tiny > len(chunks) * 0.25:
            warnings.append(f"{tiny}/{len(chunks)} chunks are very short (<40 chars)")
        huge = sum(1 for c in chunks if len(c.text) > get_settings().chunk_size * 1.6)
        if huge:
            warnings.append(f"{huge} chunk(s) exceeded the configured chunk size")
    _ = stats
    return warnings


# --------------------------------------------------------------------------- #
# deletion / introspection
# --------------------------------------------------------------------------- #
async def delete_source(source_uri: str) -> int:
    """Remove a source's chunks from both provenance and the vector store."""
    with session_scope() as session:
        doc = session.scalar(select(Document).where(Document.source_uri == source_uri))
        if doc is None:
            return 0
        chunk_ids = list(session.scalars(select(Chunk.id).where(Chunk.document_id == doc.id)).all())
        for name in set(vectordb.COLLECTIONS.values()):
            await vectordb.delete_by_ids(chunk_ids, name)
        session.delete(doc)
        return len(chunk_ids)


def corpus_stats() -> dict[str, Any]:
    """Corpus-level counts for the admin/health endpoints."""
    with session_scope() as session:
        total_chunks = session.scalar(select(func.count()).select_from(Chunk)) or 0
        total_docs = session.scalar(select(func.count()).select_from(Document)) or 0
        total_runs = session.scalar(select(func.count()).select_from(IngestRun)) or 0
        by_kind = dict(
            session.execute(
                select(Chunk.source_kind, func.count()).group_by(Chunk.source_kind)
            ).all()
        )
    stats: dict[str, Any] = {
        "documents": int(total_docs),
        "chunks": int(total_chunks),
        "ingest_runs": int(total_runs),
        "chunks_by_kind": {str(k): int(v) for k, v in by_kind.items()},
    }
    try:
        stats["vector_collections"] = vectordb.store_stats()
    except Exception as exc:
        stats["vector_collections"] = f"unavailable: {type(exc).__name__}"
    return stats


__all__ = [
    "ExistingDocument",
    "corpus_stats",
    "delete_source",
    "ingest_file",
    "ingest_path",
    "ingest_text",
]
