"""Chunking: section detection, boundaries, id stability, provenance."""

from __future__ import annotations

import json

import pytest

from app.ingest.chunking import (
    TextChunk,
    chunk_table_row,
    chunk_text,
    segment_document,
    strip_boilerplate,
    summarize,
)
from app.ingest.metadata import ChunkMeta
from app.models.domain import SourceKind


def meta(**kwargs) -> ChunkMeta:
    defaults = {
        "source_uri": "policy.md",
        "title": "Policy",
        "content_hash": "abc123",
    }
    return ChunkMeta(**{**defaults, **kwargs})


# --------------------------------------------------------------------------- #
# sectioning
# --------------------------------------------------------------------------- #
def test_splits_on_atx_headings() -> None:
    segments = segment_document("# Title\n\nintro text\n\n## Second\n\nmore text\n")
    assert len(segments) == 2
    assert segments[0].heading_path == ("Title",)
    assert segments[1].heading_path == ("Title", "Second")


def test_heading_path_shrinks_on_dedent() -> None:
    segments = segment_document("# A\n\nbody a\n\n## B\n\ntext b\n\n# C\n\ntext c\n")
    paths = [s.heading_path for s in segments]
    assert ("A",) in paths
    assert ("A", "B") in paths
    assert paths[-1] == ("C",)


def test_empty_section_is_not_emitted() -> None:
    # "# A" immediately followed by "## B" has no body of its own.
    segments = segment_document("# A\n\n## B\n\ntext b\n")
    assert [s.heading_path for s in segments] == [("A", "B")]


def test_setext_heading_is_recognised() -> None:
    segments = segment_document("Overview\n=========\n\nbody text\n")
    assert segments[0].heading_path == ("Overview",)


def test_page_markers_set_the_page() -> None:
    segments = segment_document("[page 1]\n\nfirst page text\n\n[page 2]\n\nsecond page text\n")
    pages = [s.page for s in segments if s.text]
    assert 1 in pages and 2 in pages


def test_hash_inside_code_fence_is_not_a_heading() -> None:
    text = "# Real Heading\n\nintro\n\n```sh\n# not a heading\nls\n```\n\ntail\n"
    segments = segment_document(text)
    for segment in segments:
        assert "not a heading" not in segment.heading_path


def test_fenced_content_is_not_treated_as_boilerplate() -> None:
    segments = segment_document("```yaml\nconfidential: true\nPage 3 of 12\n```\n")
    body = " ".join(s.text for s in segments)
    assert "confidential: true" in body


@pytest.mark.parametrize(
    "line",
    ["Page 3 of 12", "page 7", "CONFIDENTIAL", "Proprietary", "Real content"],
)
def test_boilerplate_is_matched(line: str) -> None:
    expected = [] if line != "Real content" else ["Real content"]
    assert strip_boilerplate([line]) == expected


@pytest.mark.parametrize(
    "line",
    [
        "© 2025",
        "©",
        "(c) 2025",
        "Copyright 2025",
        "Internal use only",
        "- 4 -",
        "---- 4 ----",
    ],
)
def test_furniture_variants_are_dropped(line: str) -> None:
    assert strip_boilerplate([line, "Body text"]) == ["Body text"]


def test_content_containing_furniture_is_kept() -> None:
    line = "The retention figure is page 7 of the appendix and is marked confidential."
    assert strip_boilerplate([line]) == [line]


def test_toc_lines_are_dropped() -> None:
    lines = ["Introduction ......... 3", "Methods .............. 7", "Body paragraph here."]
    assert "Body paragraph here." in strip_boilerplate(lines)


def test_empty_document_yields_no_segments() -> None:
    assert segment_document("") == []
    assert segment_document("\n\n   \n") == []


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def test_short_document_is_one_chunk() -> None:
    chunks = chunk_text("A short policy statement about refunds.", meta())
    assert len(chunks) == 1
    assert "refunds" in chunks[0].text


def test_long_document_respects_chunk_size() -> None:
    text = "\n\n".join(f"Paragraph {i} about quarterly revenue and churn." for i in range(200))
    chunks = chunk_text(text, meta(), chunk_size=400, chunk_overlap=50, min_size=100)
    assert len(chunks) > 1
    # Overlap means a splitter can emit a chunk slightly over the nominal size.
    assert all(len(c.text) <= 500 for c in chunks)


def test_runt_chunks_are_merged_away() -> None:
    text = "# Heading\n\n" + "\n\n".join(f"tiny line {i}" for i in range(30))
    chunks = chunk_text(text, meta(), chunk_size=300, chunk_overlap=0, min_size=150)
    tiny = [c for c in chunks if len(c.text) < 40]
    assert not tiny, f"unmerged runt chunks: {[c.text for c in tiny]}"


def test_ordinals_are_dense_and_ordered() -> None:
    text = "\n\n".join(f"Section body number {i}." for i in range(60))
    chunks = chunk_text(text, meta(), chunk_size=200, chunk_overlap=0, min_size=50)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_all_chunks_share_the_document_id() -> None:
    text = "\n\n".join(f"Body {i}." for i in range(40))
    chunks = chunk_text(text, meta(), chunk_size=150, chunk_overlap=0, min_size=50)
    assert len({c.document_id for c in chunks}) == 1


def test_chunk_ids_are_content_addressed_and_stable() -> None:
    text = "# Heading\n\n" + "Revenue grew in EMEA. " * 40
    first = chunk_text(text, meta(), chunk_size=200, chunk_overlap=0, min_size=50)
    second = chunk_text(text, meta(), chunk_size=200, chunk_overlap=0, min_size=50)
    assert [c.id for c in first] == [c.id for c in second]


def test_edited_content_changes_chunk_ids() -> None:
    base = "# H\n\n" + "Revenue grew. " * 40
    edited = "# H\n\n" + "Revenue shrank dramatically. " * 40
    a = chunk_text(base, meta(), chunk_size=200, chunk_overlap=0, min_size=50)
    b = chunk_text(edited, meta(), chunk_size=200, chunk_overlap=0, min_size=50)
    assert [c.id for c in a] != [c.id for c in b]


def test_section_is_attached_to_each_chunk() -> None:
    text = "# Refund Policy\n\nbody\n\n## Timeline\n\nmore body\n"
    chunks = chunk_text(text, meta(), chunk_size=2000)
    sections = {c.section for c in chunks}
    assert "Refund Policy" in sections
    assert "Timeline" in sections


def test_heading_path_is_recorded() -> None:
    text = "# A\n\n## B\n\nbody text here\n"
    chunks = chunk_text(text, meta(), chunk_size=2000)
    assert any(c.heading_path == ("A", "B") for c in chunks)


def test_offsets_are_within_document_bounds() -> None:
    text = "# H\n\n" + "Sentence about retention. " * 50
    chunks = chunk_text(text, meta(), chunk_size=300, chunk_overlap=0, min_size=50)
    for chunk in chunks:
        assert 0 <= chunk.char_start <= len(text)
        assert chunk.char_start <= chunk.char_end


def test_empty_text_yields_no_chunks() -> None:
    assert chunk_text("", meta()) == []
    assert chunk_text("   \n\n  ", meta()) == []


def test_token_estimate_is_positive() -> None:
    chunk = chunk_text("short text", meta())[0]
    assert chunk.token_estimate >= 1


def test_to_metadata_carries_provenance() -> None:
    text = "# H\n\nbody\n"
    chunk = chunk_text(text, meta(), chunk_size=2000)[0]
    payload = chunk.to_metadata()
    for key in ("source_uri", "title", "source_kind", "ordinal"):
        assert key in payload
    json.dumps(payload)  # must be JSON-serialisable for pgvector metadata


# --------------------------------------------------------------------------- #
# table rows
# --------------------------------------------------------------------------- #
def test_table_row_becomes_exactly_one_chunk() -> None:
    row_meta = meta(source_uri="business://orders", title="Orders", source_kind=SourceKind.TABLE)
    locator = {"table": "orders", "primary_key": {"order_id": 7}}
    chunk = chunk_table_row("Order 7: 1200 USD", row_meta, locator, ordinal=0)
    assert isinstance(chunk, TextChunk)
    assert chunk.source_kind is SourceKind.TABLE
    assert chunk.row_locator == locator


def test_table_row_ids_differ_per_ordinal() -> None:
    row_meta = meta(source_uri="business://orders", source_kind=SourceKind.TABLE)
    ids = {chunk_table_row("row", row_meta, {"table": "orders"}, ordinal=i).id for i in range(20)}
    assert len(ids) == 20


# --------------------------------------------------------------------------- #
# summarize
# --------------------------------------------------------------------------- #
def test_summarize_empty() -> None:
    assert summarize([])["chunks"] == 0


def test_summarize_reports_extremes() -> None:
    text = "# H\n\n" + "A moderately long sentence about things. " * 20
    chunks = chunk_text(text, meta(), chunk_size=300, chunk_overlap=0, min_size=50)
    stats = summarize(chunks)
    assert stats["chunks"] == len(chunks)
    assert stats["min_chars"] <= stats["avg_chars"] <= stats["max_chars"]
