"""Document loaders.

Plain-text formats are parsed here in-house to avoid a heavy PDF/HTML toolchain;
PDF support is delegated to LangChain's optional integrations when installed.
Each loader returns ``(text, base_metadata)``.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".text", ".log"}
CODE_SUFFIXES = {".py", ".sql", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sh"}
SUPPORTED_SUFFIXES = (
    TEXT_SUFFIXES
    | CODE_SUFFIXES
    | {
        ".json",
        ".csv",
        ".tsv",
        ".html",
        ".htm",
        ".pdf",
        ".docx",
    }
)

_WS_RUN = re.compile(r"[ \t]+")
_BLANK_RUN = re.compile(r"\n{3,}")


class LoaderError(RuntimeError):
    """Raised when a source cannot be turned into text."""


class DocumentLoader(Protocol):
    def __call__(self, path: Path) -> tuple[str, dict[str, Any]]: ...


@dataclass(slots=True)
class LoadedDocument:
    """Raw material handed to the chunker."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# normalizers
# --------------------------------------------------------------------------- #
def normalize_whitespace(text: str) -> str:
    """Collapse runaway spaces/blank lines while preserving paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("", "")
    text = "\n".join(_WS_RUN.sub(" ", line).rstrip() for line in text.split("\n"))
    return _BLANK_RUN.sub("\n\n", text).strip()


def _strip_html(text: str) -> tuple[str, dict[str, Any]]:
    """Minimal HTML -> text. Drops script/style blocks and emits a title if present."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
    title = (
        normalize_whitespace(re.sub(r"<[^>]+>", " ", title_match.group(1))) if title_match else ""
    )

    text = re.sub(
        r"<(script|style|noscript)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL
    )
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    # Keep block structure legible for the chunker.
    text = re.sub(r"</(p|div|li|tr|h[1-6]|section|article)>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    import html as html_mod

    text = html_mod.unescape(text)
    return normalize_whitespace(text), {"title": title} if title else {}


def _delimited_to_text(raw: str, delimiter: str) -> str:
    """Render a CSV/TSV as a Markdown table so the chunker keeps row context."""
    sample = raw[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=delimiter)
    except csv.Error:
        dialect = csv.excel_tab if delimiter == "\t" else csv.excel
    reader = csv.reader(io.StringIO(raw), dialect)
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return ""
    header, *body = rows
    lines = ["| " + " | ".join(h.strip() for h in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in body[:2000]:
        padded = (list(row) + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(c.strip().replace("|", "\\|") for c in padded) + " |")
    if len(body) > 2000:
        lines.append(f"\n_... {len(body) - 2000} further rows omitted_")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_text_file(path: Path) -> LoadedDocument:
    text = normalize_whitespace(path.read_text(encoding="utf-8", errors="replace"))
    if not text:
        raise LoaderError(f"{path.name} decoded to empty text (is it a binary file?)")
    return LoadedDocument(text=text, metadata={"loader": "text"})


def load_pdf_file(path: Path) -> LoadedDocument:
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise LoaderError(
            "PDF support requires langchain-community and pypdf. "
            "Install with: pip install langchain-community pypdf"
        ) from exc

    pages = PyPDFLoader(str(path)).load()
    if not pages:
        raise LoaderError(f"No extractable text in {path.name} (scanned image?)")
    parts, title = [], ""
    for page_no, page in enumerate(pages, start=1):
        body = normalize_whitespace(page.page_content or "")
        if not body:
            continue
        parts.append(f"[page {page_no}]\n{body}")
        if page_no == 1:
            first_line = body.split("\n", 1)[0].strip()
            if first_line and len(first_line) < 200:
                title = first_line
    return LoadedDocument(
        text="\n\n".join(parts),
        metadata={"loader": "pdf", "page_count": len(pages), "title": title},
    )


def load_delimited(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    return LoadedDocument(
        text=_delimited_to_text(raw, delimiter),
        metadata={"loader": "delimited", "delimiter": delimiter},
    )


def load_html(path: Path) -> LoadedDocument:
    text, meta = _strip_html(path.read_text(encoding="utf-8", errors="replace"))
    if not text:
        raise LoaderError(f"{path.name} contained no readable text")
    return LoadedDocument(text=text, metadata={"loader": "html", **meta})


def load_json(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        # Fall back to treating it as flat text rather than failing the whole ingest.
        return LoadedDocument(
            text=normalize_whitespace(raw), metadata={"loader": "json-fallback", "error": str(exc)}
        )
    return LoadedDocument(
        text=normalize_whitespace(json.dumps(parsed, indent=2, ensure_ascii=False)),
        metadata={"loader": "json"},
    )


def load_docx(path: Path) -> LoadedDocument:
    try:
        import docx  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise LoaderError("DOCX support requires python-docx. pip install python-docx") from exc
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    if document.tables:
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append("| " + " | ".join(cells) + " |")
    title = document.core_properties.title or ""
    return LoadedDocument(
        text=normalize_whitespace("\n\n".join(parts)),
        metadata={"loader": "docx", "title": title},
    )


_DISPATCH = {
    ".pdf": load_pdf_file,
    ".csv": load_delimited,
    ".tsv": load_delimited,
    ".html": load_html,
    ".htm": load_html,
    ".json": load_json,
    ".docx": load_docx,
}


def load_path(path: Path) -> LoadedDocument:
    """Load any supported file, dispatching on suffix."""
    if not path.exists():
        raise LoaderError(f"No such file: {path}")
    if not path.is_file():
        raise LoaderError(f"Not a file: {path}")

    suffix = path.suffix.lower()
    loader = _DISPATCH.get(suffix, load_text_file)
    if suffix not in SUPPORTED_SUFFIXES:
        raise LoaderError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    document = loader(path)
    if not document.text.strip():
        raise LoaderError(f"{path.name} produced no text after normalization")
    return document


def discover_files(root: Path, recursive: bool = True) -> list[Path]:
    """List ingestible files under ``root`` (a file path is returned as-is)."""
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise LoaderError(f"No such path: {root}")

    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in sorted(root.glob(pattern))
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith((".", "~$"))
    ]
    return files


__all__ = [
    "CODE_SUFFIXES",
    "SUPPORTED_SUFFIXES",
    "TEXT_SUFFIXES",
    "LoadedDocument",
    "LoaderError",
    "discover_files",
    "load_delimited",
    "load_docx",
    "load_html",
    "load_json",
    "load_path",
    "load_pdf_file",
    "load_text_file",
    "normalize_whitespace",
]
