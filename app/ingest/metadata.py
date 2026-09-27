"""Chunk metadata extraction.

The goal of this module is that every chunk carries enough provenance to be
cited and filtered: where it came from, what heading it sits under, and which
section of the source it spans. Filters are only offered when they are
*reliable* -- a guessed value is worse than no value, because a wrong filter
silently hides documents.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.models.domain import SourceKind, stable_id

# Markdown ATX headings: '# Title', '### Subsection', optionally closed with '#'.
_ATX = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")
_SETEXT = re.compile(r"^(?P<underline>=+|-+)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
# Page markers written by the PDF loader.
_PAGE_MARK = re.compile(r"^\[page (?P<page>\d+)]\s*$")

_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

# Only these are exposed as exact-match filters on the /ask endpoint. Everything
# else is metadata for display or ranking only.
FILTERABLE_KEYS = frozenset(
    {"source_kind", "source_uri", "document_id", "title", "fiscal_year", "region", "quarter"}
)


@dataclass(slots=True)
class ChunkMeta:
    """Structured metadata attached to every chunk before chunking."""

    source_uri: str
    title: str
    source_kind: SourceKind = SourceKind.DOCUMENT
    section: str | None = None
    heading_path: list[str] = field(default_factory=list)
    page: int | None = None
    fiscal_year: int | None = None
    quarter: str | None = None
    region: str | None = None
    content_hash: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_uri": self.source_uri,
            "title": self.title,
            "source_kind": str(self.source_kind),
        }
        if self.section:
            out["section"] = self.section[:512]
        if self.heading_path:
            out["heading_path"] = self.heading_path[:8]
        if self.page is not None:
            out["page"] = self.page
        if self.fiscal_year is not None:
            out["fiscal_year"] = self.fiscal_year
        if self.quarter:
            out["quarter"] = self.quarter
        if self.region:
            out["region"] = self.region
        if self.content_hash:
            out["content_hash"] = self.content_hash
        out.update(self.extra)
        return out


@dataclass(slots=True)
class Segment:
    """A logical section of a document, with its char offsets into the source."""

    text: str
    heading_path: tuple[str, ...]
    page: int | None = None
    char_start: int = 0
    char_end: int = 0


def hash_content(text: str) -> str:
    """Whitespace-insensitive content hash, so reformatting does not force a re-embed."""
    normalised = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def humanize_stem(stem: str) -> str:
    """``q3-revenue_review`` -> ``Q3 Revenue Review``."""
    words = re.split(r"[-_]+", stem)
    pretty = " ".join(w for w in (w.strip() for w in words) if w)
    return re.sub(r"\b[a-z]", lambda m: m.group().upper(), pretty) or stem


def uri_for_path(path: Path, docs_root: Path | None) -> str:
    """Stable, portable source URI.

    Relative to ``docs_root`` when the file lives under it, so moving the checkout
    does not orphan previously-ingested documents.
    """
    resolved = path.resolve()
    if docs_root:
        try:
            return resolved.relative_to(docs_root.resolve()).as_posix()
        except ValueError:
            pass
    return resolved.as_uri() if resolved.is_absolute() else resolved.as_posix()


def infer_title(text: str, path: Path, loaded_metadata: dict[str, Any]) -> str:
    """Pick a title: loader-supplied > first H1 > filename."""
    if loaded_metadata.get("title"):
        return str(loaded_metadata["title"])[:512]
    for line in text.split("\n", 40):
        match = _ATX.match(line.strip())
        if match and len(match.group("hashes")) == 1:
            return match.group("title")[:512]
    return humanize_stem(path.stem)[:512]


def infer_period(text: str) -> tuple[int | None, str | None]:
    """Best-effort fiscal year and quarter.

    A document mentioning several years is genuinely ambiguous, so we return the
    *most recent* year found rather than the first; the caller should treat this
    as a hint, not a fact.
    """
    years = [int(m.group()) for m in re.finditer(r"\b((?:19|20)\d{2})\b", text)]
    if not years:
        return None, None
    year = max(years)

    quarter: str | None = None
    window = text
    for pattern, value in (
        (r"\bQ([1-4])\b", None),
        (r"\bfirst quarter\b", "Q1"),
        (r"\bsecond quarter\b", "Q2"),
        (r"\bthird quarter\b", "Q3"),
        (r"\bfourth quarter\b", "Q4"),
        (r"\b([1-4])Q\b", None),
    ):
        match = re.search(pattern, window, re.IGNORECASE)
        if match:
            quarter = value if value is not None else f"Q{match.group(1)}"
            break
    return year, quarter


_REGIONS = ("AMER", "EMEA", "APAC", "LATAM", "North America", "Europe", "Asia Pacific")


def infer_region(text: str) -> str | None:
    upper = text.upper()
    for region in _REGIONS:
        if region.upper() in upper:
            return region
    return None


def build_meta(
    *,
    source_uri: str,
    text: str,
    title: str,
    source_kind: SourceKind = SourceKind.DOCUMENT,
    page: int | None = None,
    section: str | None = None,
    heading_path: tuple[str, ...] = (),
    extra: dict[str, Any] | None = None,
) -> ChunkMeta:
    """Assemble a :class:`ChunkMeta`, filling in inferred fields."""
    fiscal_year, quarter = infer_period(text)
    known = {"title", "source_uri", "source_kind", "page", "section", "loader", "page_count"}
    passthrough = {k: v for k, v in (extra or {}).items() if k not in known}
    return ChunkMeta(
        source_uri=source_uri,
        title=title,
        source_kind=source_kind,
        section=section,
        heading_path=list(heading_path),
        page=page,
        fiscal_year=fiscal_year,
        quarter=quarter,
        region=infer_region(text),
        content_hash=hash_content(text),
        extra=passthrough,
    )


def sanitize_filter(raw: dict[str, Any] | None) -> dict[str, str]:
    """Keep only allow-listed filter keys and coerce values to strings.

    Unknown keys are dropped rather than passed through: an unfiltered or
    wrongly-filtered query is a correctness bug the caller cannot see.
    """
    if not raw:
        return {}
    clean: dict[str, str] = {}
    for key, value in raw.items():
        if key not in FILTERABLE_KEYS or value is None:
            continue
        if isinstance(value, bool):
            clean[key] = "true" if value else "false"
        else:
            clean[key] = str(value)
    return clean


def merge_metadata(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge override into base; caller values win except for provenance.

    Provenance keys are taken from ``base`` and *kept*, not dropped. A caller must
    not be able to rewrite where a chunk claims to come from, and dropping the
    key altogether would be worse: the chunk would silently lose the
    ``source_uri`` and ``title`` that its citation is built from.
    """
    protected = {"source_uri", "title", "source_kind", "page", "chunk_id", "document_id"}
    merged = {k: v for k, v in base.items() if k not in override}
    merged.update({k: v for k, v in override.items() if k not in protected})
    for key in protected:
        if key in base and key not in merged:
            merged[key] = base[key]
    return merged


def make_document_id(source_uri: str, content_hash: str) -> str:
    return stable_id(source_uri, content_hash, length=32)


def json_safe(value: Any) -> Any:
    """Coerce metadata values into something JSONB can store."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [json_safe(v) for v in value]
    return str(value)


def split_sentences(text: str) -> list[str]:
    """Cheap sentence splitter. Deliberately not a full NLP segmenter."""
    parts = [p.strip() for p in _SENTENCE_END.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


__all__ = [
    "FILTERABLE_KEYS",
    "ChunkMeta",
    "Segment",
    "build_meta",
    "hash_content",
    "humanize_stem",
    "infer_period",
    "infer_region",
    "infer_title",
    "json_safe",
    "make_document_id",
    "merge_metadata",
    "sanitize_filter",
    "split_sentences",
    "uri_for_path",
]
