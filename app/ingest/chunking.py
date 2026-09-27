"""Structure-aware chunking.

Naive fixed-size chunking breaks business documents in exactly the places that
matter: mid-sentence, mid-table, and mid-number-list. This module instead:

1. Splits the document into sections at heading boundaries (Markdown, Setext or
   ``[page N]`` markers), tracking the heading path and page for each.
2. Chunks within a section using recursive character splitting, which prefers to
   break on the coarsest natural boundary that fits.
3. Merges runt chunks into their neighbour so no citation points at 12 words.
4. Strips boilerplate (running headers/footers, TOCs) that would otherwise
   dominate embeddings and dilute relevance scores.

Chunk ids are content-addressed, so re-ingesting an unchanged document is a
no-op rather than a duplicate.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.ingest.metadata import (
    ChunkMeta,
    Segment,
    hash_content,
    make_document_id,
    split_sentences,
    stable_id,
)
from app.models.domain import SourceKind

_ATX = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")
_SETEXT = re.compile(r"^(?P<underline>={2,}|-{2,})\s*$")
_PAGE_MARK = re.compile(r"^\[page (?P<page>\d+)]\s*$")
_FENCE = re.compile(r"^\s*(?:```|~~~)")

# Preferred break points, coarsest first.
_SEPARATORS = [
    "\n\n## ",  # major heading
    "\n\n### ",  # sub-heading
    "\n\n",  # paragraph
    "\n",
    ". ",  # sentence
    ", ",
    "; ",
    " ",
    "",
]

# Lines that appear on nearly every page of a paginated document.
# Deliberately anchored: a boilerplate line is a line that is *entirely* made of
# furniture, never a line that merely contains it. The copyright branch accepts
# "©", "© 2025" and "(c) 2025"; the page-number branch accepts both "- 4 -" and
# "---- 4 ----".
_BOILERPLATE = re.compile(
    r"^(?:"
    r"page\s+\d+(?:\s+of\s+\d+)?|"
    r"confidential|proprietary|"
    r"(?:©|\(c\)|copyright)\s*(?:\d{4})?|"
    r"internal\s+use\s+only|"
    r"[-\u2013\u2014]{1,4}\s*\d{1,4}\s*[-\u2013\u2014]{1,4}"
    r")$",
    re.IGNORECASE,
)
_TOC_LINE = re.compile(r"^\S.{0,120}?[.·]{2,}\s*\d{1,4}$")


@dataclass(slots=True)
class TextChunk:
    """A retrievable, citable unit of knowledge."""

    id: str
    text: str
    ordinal: int
    document_id: str
    source_uri: str
    source_kind: SourceKind
    title: str
    char_start: int
    char_end: int
    page: int | None = None
    section: str | None = None
    heading_path: tuple[str, ...] = ()
    row_locator: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        """~4 characters per token. Cheap and good enough for budgeting."""
        return max(1, len(self.text) // 4)

    def to_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "source_uri": self.source_uri,
            "title": self.title,
            "source_kind": str(self.source_kind),
            "ordinal": self.ordinal,
        }
        if self.page is not None:
            meta["page"] = self.page
        if self.section:
            meta["section"] = self.section
        if self.heading_path:
            meta["heading_path"] = list(self.heading_path)
        if self.row_locator:
            meta["row_locator"] = self.row_locator
        meta.update(self.metadata or {})
        return meta


# --------------------------------------------------------------------------- #
# sectioning
# --------------------------------------------------------------------------- #
def strip_boilerplate(lines: list[str]) -> list[str]:
    """Drop running headers/footers and table-of-contents lines.

    Lines inside a fenced code block are preserved verbatim. A YAML or SQL snippet
    containing a line like ``CONFIDENTIAL`` is data, not page furniture, and
    silently dropping it would corrupt the chunk that an operator later tries to
    debug.
    """
    kept: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
            kept.append(line)
            continue
        if in_fence:
            kept.append(line)
            continue
        stripped = line.strip()
        if _BOILERPLATE.match(stripped) or _TOC_LINE.match(stripped):
            continue
        kept.append(line)
    return kept


def segment_document(text: str) -> list[Segment]:
    """Split a document into heading-scoped sections with char offsets.

    Code fences are respected so that a ``#`` inside a shell comment does not
    create a bogus section boundary.
    """
    lines = text.split("\n")
    segments: list[Segment] = []

    heading_stack: list[str] = []
    buffer: list[str] = []
    buf_start = 0
    cursor = 0
    in_fence = False
    current_page: int | None = None

    def flush() -> None:
        nonlocal buffer, buf_start
        body = "\n".join(strip_boilerplate(buffer)).strip()
        if body:
            segments.append(
                Segment(
                    text=body,
                    heading_path=tuple(heading_stack),
                    page=current_page,
                    char_start=buf_start,
                    char_end=cursor,
                )
            )
        buffer = []

    for line in lines:
        cursor += len(line) + 1  # +1 for the newline consumed by split

        if _FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue

        page_match = _PAGE_MARK.match(line.strip())
        if page_match and not in_fence:
            flush()
            current_page = int(page_match.group("page"))
            buf_start = cursor
            continue

        if not in_fence:
            atx = _ATX.match(line)
            if atx:
                flush()
                buf_start = cursor
                level = len(atx.group("hashes"))
                title = atx.group("title").strip()
                del heading_stack[level - 1 :]
                heading_stack.append(title)
                continue

            # Setext: a line of === or --- directly under a non-empty line.
            if _SETEXT.match(line) and buffer and buffer[-1].strip():
                candidate = buffer.pop().strip()
                if not in_fence and len(candidate) < 200:
                    level = 1 if line.strip()[0] == "=" else 2
                    flush()
                    buf_start = cursor
                    del heading_stack[level - 1 :]
                    heading_stack.append(candidate)
                    continue
                buffer.append(candidate)

        buffer.append(line)

    flush()
    return segments


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def build_splitter(
    chunk_size: int | None = None, chunk_overlap: int | None = None
) -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        length_function=len,
        keep_separator=True,
        separators=_SEPARATORS,
    )


def _merge_runts(parts: list[str], min_size: int, max_size: int) -> list[str]:
    """Fold chunks smaller than ``min_size`` into a neighbour when it fits."""
    if not parts:
        return []
    merged: list[str] = []
    for part in parts:
        if merged and len(part) < min_size and len(merged[-1]) + len(part) <= max_size:
            merged[-1] = f"{merged[-1].rstrip()}\n\n{part.lstrip()}"
        else:
            merged.append(part)
    return merged


def chunk_text(
    text: str,
    meta: ChunkMeta,
    *,
    document_id: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_size: int | None = None,
) -> list[TextChunk]:
    """Segment, split and package ``text`` into :class:`TextChunk` objects.

    Args:
        text: normalized document text.
        meta: provenance for the whole document; per-section values override it.
        document_id: reuse an existing id when re-ingesting; derived otherwise.
    """
    settings = get_settings()
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    floor = min_size if min_size is not None else settings.chunk_min_size

    doc_id = document_id or make_document_id(meta.source_uri, meta.content_hash)
    splitter = build_splitter(size, overlap)
    segments = segment_document(text)

    if not segments:
        cleaned = text.strip()
        if not cleaned:
            return []
        segments = [
            Segment(text=cleaned, heading_path=(), page=meta.page, char_start=0, char_end=len(text))
        ]

    base_meta = meta.to_metadata()
    ordinal = 0
    out: list[TextChunk] = []

    for segment in segments:
        section = segment.heading_path[-1] if segment.heading_path else meta.section
        pieces = splitter.split_text(segment.text)
        pieces = _merge_runts([p for p in (x.strip() for x in pieces) if p], floor, size)

        for piece in pieces:
            if not piece:
                continue
            # Content-addressed id: stable across re-ingest, unique per content+position.
            chunk_id = stable_id(meta.source_uri, section or "", str(ordinal), hash_content(piece))
            chunk_meta = dict(base_meta)
            chunk_meta.pop("page", None)
            if segment.heading_path:
                chunk_meta["heading_path"] = list(segment.heading_path)
            out.append(
                TextChunk(
                    id=chunk_id,
                    text=piece,
                    ordinal=ordinal,
                    document_id=doc_id,
                    source_uri=meta.source_uri,
                    source_kind=meta.source_kind,
                    title=meta.title,
                    char_start=segment.char_start,
                    char_end=segment.char_start + len(piece),
                    page=segment.page or meta.page,
                    section=section,
                    heading_path=segment.heading_path,
                    metadata={
                        k: v
                        for k, v in chunk_meta.items()
                        if k not in {"source_uri", "title", "source_kind"}
                    },
                )
            )
            ordinal += 1

    return out


def chunk_from_segments(
    segments: Iterable[Segment],
    meta: ChunkMeta,
    *,
    document_id: str | None = None,
) -> list[TextChunk]:
    """Chunk pre-segmented text (used by the structured/table ingester)."""
    joined = "\n\n".join(s.text for s in segments)
    return chunk_text(joined, meta, document_id=document_id)


def chunk_table_row(
    text: str,
    meta: ChunkMeta,
    row_locator: dict[str, Any],
    ordinal: int,
    document_id: str | None = None,
) -> TextChunk:
    """One business table row -> exactly one chunk.

    Rows are never merged or split: a citation should point at exactly the row
    the answer was derived from.
    """
    doc_id = document_id or make_document_id(meta.source_uri, meta.content_hash)
    chunk_id = stable_id(meta.source_uri, str(ordinal), row_locator.get("__row__", ""))
    return TextChunk(
        id=chunk_id,
        text=text.strip(),
        ordinal=ordinal,
        document_id=doc_id,
        source_uri=meta.source_uri,
        source_kind=SourceKind.TABLE,
        title=meta.title,
        char_start=0,
        char_end=len(text),
        page=None,
        section=meta.section,
        heading_path=tuple(meta.heading_path),
        row_locator=row_locator,
        metadata=meta.to_metadata(),
    )


def summarize(chunks: list[TextChunk]) -> dict[str, Any]:
    """Aggregate stats for an ingest report."""
    if not chunks:
        return {"chunks": 0, "characters": 0, "avg_chars": 0, "min_chars": 0, "max_chars": 0}
    sizes = [len(c.text) for c in chunks]
    return {
        "chunks": len(chunks),
        "characters": sum(sizes),
        "avg_chars": round(sum(sizes) / len(sizes), 1),
        "min_chars": min(sizes),
        "max_chars": max(sizes),
        "sections": len({c.section for c in chunks}),
    }


__all__ = [
    "TextChunk",
    "build_splitter",
    "chunk_from_segments",
    "chunk_table_row",
    "chunk_text",
    "segment_document",
    "split_sentences",
    "strip_boilerplate",
    "summarize",
]
