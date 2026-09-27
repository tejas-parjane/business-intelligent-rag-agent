"""Ingestion endpoints: documents (upload or path) and business tables."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.config import get_settings
from app.ingest.loaders import SUPPORTED_SUFFIXES, LoaderError, discover_files
from app.ingest.pipeline import delete_source, ingest_file, ingest_path, ingest_text
from app.ingest.structured import (
    TableError,
    describe_table,
    ingest_table,
    preview_table,
)
from app.models.api import (
    DeleteDocumentResponse,
    DocumentIngestRequest,
    IngestResponse,
    TableColumn,
    TableIngestRequest,
    TablePreviewRequest,
    TablePreviewResponse,
)
from app.obs.logging import log

router = APIRouter(prefix="/ingest", tags=["ingest"])

# Uploads land in a temp dir that is removed after ingestion, so nothing the
# service stores points at a path that will not exist on the next request.
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.post("/text", response_model=IngestResponse, summary="Ingest a single document")
async def ingest_raw_text(payload: DocumentIngestRequest) -> IngestResponse:
    """Ingest text supplied directly in the request body.

    Idempotent: re-posting identical content skips re-embedding.
    """
    started = time.perf_counter()
    report = await ingest_text(
        payload.text,
        source_uri=payload.source_uri,
        title=payload.title,
        source_kind=payload.source_kind,
        metadata=payload.metadata,
    )
    return IngestResponse(
        sources=[report.model_dump(mode="json")],
        total_chunks=report.chunks_written,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


@router.post("/documents", response_model=IngestResponse, summary="Ingest a directory")
async def ingest_directory(
    path: str = Form(..., description="Absolute or repo-relative directory to ingest."),
    recursive: bool = Form(default=True),
    force: bool = Form(default=False, description="Re-embed even if the hash is unchanged."),
) -> IngestResponse:
    """Walk a directory and ingest every supported file.

    One failing file does not abort the batch; the failure is reported per source.
    """
    root = Path(path).expanduser()
    if not root.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Path not found: {path}")

    started = time.perf_counter()
    try:
        files = discover_files(root, recursive=recursive)
    except LoaderError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"No ingestible files under {path}. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
            ),
        )

    reports = await ingest_path(root, docs_root=root, force=force)
    return IngestResponse(
        sources=[r.model_dump(mode="json") for r in reports],
        total_chunks=sum(r.chunks_written for r in reports),
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


@router.post("/upload", response_model=IngestResponse, summary="Upload files")
async def upload_files(
    files: list[UploadFile] = File(..., description="One or more documents."),
    force: bool = Form(default=False),
) -> IngestResponse:
    """Upload one or more documents. Filenames become the source URIs."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No files were uploaded."
        )

    started = time.perf_counter()
    reports: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="bi-rag-upload-") as tmp:
        tmp_dir = Path(tmp)
        total_bytes = 0

        for upload in files:
            name = Path(upload.filename or "unnamed").name
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                reports.append(
                    {
                        "source_uri": name,
                        "status": "failed",
                        "error": f"Unsupported file type '{suffix or 'unknown'}'",
                        "chunks_written": 0,
                    }
                )
                continue

            data = await upload.read()
            total_bytes += len(data)
            if total_bytes > _MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Upload exceeds the {_MAX_UPLOAD_BYTES} byte limit.",
                )

            target = tmp_dir / name
            target.write_bytes(data)
            report = await ingest_file(target, docs_root=tmp_dir, force=force)
            reports.append(report.model_dump(mode="json"))

    log.info(
        "api.upload", files=len(files), chunks=sum(r.get("chunks_written", 0) for r in reports)
    )
    return IngestResponse(
        sources=reports,
        total_chunks=sum(r.get("chunks_written", 0) for r in reports),
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


@router.post("/tables", response_model=IngestResponse, summary="Vectorize a business table")
async def ingest_business_table(payload: TableIngestRequest) -> IngestResponse:
    """Serialize each row of a catalog table to prose and embed it.

    Gives a citation per row, which text-to-SQL aggregation cannot provide.
    """
    started = time.perf_counter()
    try:
        report = await ingest_table(
            payload.table,
            text_columns=payload.text_columns or None,
            label_columns=payload.label_columns or None,
            template=payload.template,
            where=payload.where,
            limit=payload.limit,
            force=True,
        )
    except TableError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    return IngestResponse(
        sources=[report.model_dump(mode="json")],
        total_chunks=report.chunks_written,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


@router.get("/tables", summary="List catalog tables available for vectorization")
async def list_business_tables() -> dict:
    from app.sql.catalog import catalog_is_live, refresh_catalog

    entries = refresh_catalog()
    return {
        "schema": get_settings().business_schema,
        "introspection_available": catalog_is_live(),
        "tables": [
            {
                "name": e.name,
                "rows": e.row_count,
                "columns": [c["name"] for c in e.columns],
                "description": e.description,
            }
            for e in entries
        ],
    }


@router.post("/tables/preview", response_model=TablePreviewResponse, summary="Preview a table")
async def preview(payload: TablePreviewRequest) -> TablePreviewResponse:
    """Sample rows so an operator can choose text_columns/label_columns sensibly."""
    try:
        schema = describe_table(payload.table)
        rows = preview_table(payload.table, payload.limit)[1]
    except TableError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return TablePreviewResponse(
        table=payload.table,
        row_count_estimate=schema.row_count,
        columns=[
            TableColumn(
                name=c["name"],
                data_type=c["data_type"],
                nullable=c["nullable"],
                sample=rows[0].get(c["name"]) if rows else None,
            )
            for c in schema.columns
        ],
        rows=rows,
    )


@router.delete("/documents", response_model=DeleteDocumentResponse, summary="Delete a source")
async def delete_document(source_uri: str) -> DeleteDocumentResponse:
    """Remove a source's chunks from both the vector store and the provenance tables."""
    deleted = await delete_source(source_uri)
    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No ingested source with uri '{source_uri}'.",
        )
    return DeleteDocumentResponse(source_uri=source_uri, chunks_deleted=deleted)
