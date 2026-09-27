"""pgvector-backed vector store access.

``langchain_postgres.PGVector`` owns the physical embedding table
(``rag.langchain_pg_embedding``); this module owns everything around it: lazy
construction, collection naming, health checks and thread-pool offloading so the
synchronous store can be used from async request handlers.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

from app.config import get_settings
from app.db.engine import get_sync_engine
from app.models.domain import SourceKind

if TYPE_CHECKING:
    from app.ingest.chunking import TextChunk

# Two collections keep document and table-row namespaces separable, which lets the
# retriever run a pure-vector search over one without dragging in the other.
COLLECTION_DOCUMENTS = "bi_documents"
COLLECTION_TABLES = "bi_tables"

COLLECTIONS: dict[SourceKind, str] = {
    SourceKind.DOCUMENT: COLLECTION_DOCUMENTS,
    SourceKind.TABLE: COLLECTION_TABLES,
}

_stores: dict[str, PGVector] = {}
_lock = threading.Lock()


def get_store(collection: str = COLLECTION_DOCUMENTS) -> PGVector:
    """Return (and cache) a ``PGVector`` instance for ``collection``."""
    with _lock:
        store = _stores.get(collection)
        if store is None:
            settings = get_settings()
            if (
                not settings.embedding_client_api_key.get_secret_value()
                and not settings.embedding_client_base_url
            ):
                raise RuntimeError(
                    "No embedding credentials configured. Set OPENAI_API_KEY, or "
                    "EMBEDDING_API_KEY / EMBEDDING_BASE_URL (see .env.example)."
                )
            from app.llm.chat import get_embeddings

            store = PGVector(
                embeddings=get_embeddings(),
                connection=get_sync_engine(),
                collection_name=collection,
                embedding_length=settings.embedding_dim,
                distance_strategy=DistanceStrategy.COSINE,
                use_jsonb=True,
                create_extension=True,
            )
            _stores[collection] = store
        return store


def get_store_for_kind(source_kind: SourceKind) -> PGVector:
    return get_store(COLLECTIONS.get(source_kind, COLLECTION_DOCUMENTS))


def reset_store_cache() -> None:
    """Drop cached handles. Required after ``truncate_all`` or in tests."""
    with _lock:
        _stores.clear()


# --------------------------------------------------------------------------- #
# async offloading
# --------------------------------------------------------------------------- #
async def _to_thread(fn, *args, **kwargs):
    return await asyncio.to_thread(fn, *args, **kwargs)


async def add_documents(
    documents: list[Document], collection: str = COLLECTION_DOCUMENTS
) -> list[str]:
    """Embed and persist documents. Returns the generated ids."""
    if not documents:
        return []
    store = get_store(collection)
    return await _to_thread(store.add_documents, documents)


async def add_texts(
    texts: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str],
    collection: str = COLLECTION_DOCUMENTS,
) -> list[str]:
    if not texts:
        return []
    store = get_store(collection)
    return await _to_thread(store.add_texts, texts, metadatas, ids)


async def delete_by_ids(ids: list[str], collection: str = COLLECTION_DOCUMENTS) -> None:
    if not ids:
        return
    store = get_store(collection)
    await _to_thread(store.delete, ids)


async def delete_collection(collection: str) -> None:
    store = get_store(collection)
    await _to_thread(store.delete_collection)


async def similarity_search_with_score(
    query: str,
    k: int = 8,
    collection: str = COLLECTION_DOCUMENTS,
    filter: dict[str, Any] | None = None,
) -> list[tuple[Document, float]]:
    """Vector search. Returns ``(document, cosine_distance)`` pairs.

    pgvector reports cosine *distance*; the retriever converts to similarity.
    """
    store = get_store(collection)
    return await _to_thread(store.similarity_search_with_score, query, k, filter)


async def drop_and_recreate(collection: str) -> None:
    store = get_store(collection)
    await _to_thread(store.drop_tables)


def collection_exists(collection: str) -> bool:
    from sqlalchemy import text

    schema = get_settings().rag_schema
    with get_sync_engine().connect() as conn:
        exists = conn.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = :schema AND table_name = :table"
            ),
            {"schema": schema, "table": "langchain_pg_collection"},
        ).fetchone()
        if exists is None:
            return False
        row = conn.execute(
            text(f"SELECT 1 FROM {schema}.langchain_pg_collection WHERE name = :name"),
            {"name": collection},
        ).fetchone()
        return row is not None


def count_chunks(collection: str = COLLECTION_DOCUMENTS) -> int:
    from sqlalchemy import text

    schema = get_settings().rag_schema
    with get_sync_engine().connect() as conn:
        row = conn.execute(
            text(
                f"""
                SELECT count(*)
                FROM {schema}.langchain_pg_embedding e
                JOIN {schema}.langchain_pg_collection c ON c.uuid = e.collection_id
                WHERE c.name = :name
                """
            ),
            {"name": collection},
        ).fetchone()
        return int(row[0]) if row else 0


def store_stats() -> dict[str, int]:
    """Chunk counts per collection, for the health endpoint."""
    return {name: count_chunks(name) for name in (COLLECTION_DOCUMENTS, COLLECTION_TABLES)}


# --------------------------------------------------------------------------- #
# bridge to the ingestion layer
# --------------------------------------------------------------------------- #
def chunk_to_document(chunk: TextChunk) -> Document:
    """Convert an internal :class:`TextChunk` into a LangChain ``Document``.

    The metadata keys here are a contract with :mod:`app.retrieval.hybrid` and
    with the evaluation harness; changing one means changing both.
    """
    metadata: dict[str, Any] = {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "source_uri": chunk.source_uri,
        "source_kind": chunk.source_kind,
        "title": chunk.title,
        "ordinal": chunk.ordinal,
    }
    if chunk.page is not None:
        metadata["page"] = chunk.page
    if chunk.section:
        metadata["section"] = chunk.section
    if chunk.row_locator:
        metadata["row_locator"] = chunk.row_locator
    # Underscore-prefixed keys are langchain-postgres filtered columns; plain keys
    # ride along in the jsonb metadata blob.
    metadata.update(chunk.metadata)
    return Document(id=chunk.id, page_content=chunk.text, metadata=metadata)


__all__ = [
    "COLLECTIONS",
    "COLLECTION_DOCUMENTS",
    "COLLECTION_TABLES",
    "add_documents",
    "add_texts",
    "chunk_to_document",
    "collection_exists",
    "count_chunks",
    "delete_by_ids",
    "delete_collection",
    "drop_and_recreate",
    "get_store",
    "get_store_for_kind",
    "reset_store_cache",
    "similarity_search_with_score",
    "store_stats",
]
