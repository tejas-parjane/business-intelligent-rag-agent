"""Ingestion: loaders, metadata, chunking and the write pipeline."""

from app.ingest.chunking import TextChunk, chunk_table_row, chunk_text
from app.ingest.loaders import LoaderError, discover_files, load_path
from app.ingest.pipeline import corpus_stats, delete_source, ingest_file, ingest_path, ingest_text
from app.ingest.structured import TableError, describe_table, ingest_table, list_tables

__all__ = [
    "LoaderError",
    "TableError",
    "TextChunk",
    "chunk_table_row",
    "chunk_text",
    "corpus_stats",
    "delete_source",
    "describe_table",
    "discover_files",
    "ingest_file",
    "ingest_path",
    "ingest_table",
    "ingest_text",
    "list_tables",
    "load_path",
]
