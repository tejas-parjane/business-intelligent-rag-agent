"""Loaders: every supported format must yield clean text and sane metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ingest.loaders import (
    SUPPORTED_SUFFIXES,
    LoaderError,
    discover_files,
    load_delimited,
    load_html,
    load_json,
    load_path,
    load_text_file,
    normalize_whitespace,
)


def write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
def test_normalize_whitespace_collapses_horizontal_runs() -> None:
    assert normalize_whitespace("a  b\tc") == "a b c"


def test_normalize_whitespace_preserves_paragraph_breaks() -> None:
    # Paragraph structure is the basis of section detection and of the
    # grounding check, so it must survive normalisation.
    assert normalize_whitespace("a\n\n\n\nb") == "a\n\nb"


def test_normalize_whitespace_trims() -> None:
    assert normalize_whitespace("  \n text \n ") == "text"


def test_normalize_whitespace_keeps_single_newlines() -> None:
    assert "\n" in normalize_whitespace("line one\nline two")


# --------------------------------------------------------------------------- #
# plain text / markdown
# --------------------------------------------------------------------------- #
def test_load_markdown(tmp_path: Path) -> None:
    path = write(tmp_path / "policy.md", "# Refund Policy\n\nRefunds take five days.\n")
    doc = load_path(path)
    assert "Refund Policy" in doc.text
    assert "five days" in doc.text
    assert doc.metadata.get("loader")


def test_load_txt(tmp_path: Path) -> None:
    path = write(tmp_path / "notes.txt", "Some plain notes.\n")
    assert "plain notes" in load_path(path).text


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    path = write(tmp_path / "archive.zip", "binary-ish")
    with pytest.raises(LoaderError):
        load_path(path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(LoaderError):
        load_path(tmp_path / "nope.md")


# --------------------------------------------------------------------------- #
# html
# --------------------------------------------------------------------------- #
def test_html_strips_tags_and_scripts(tmp_path: Path) -> None:
    html = """
    <html><head><title>T</title><style>.a{color:red}</style></head>
    <body><script>alert('x')</script><h1>Revenue</h1><p>Rose twelve percent.</p></body></html>
    """
    doc = load_html(write(tmp_path / "page.html", html))
    assert "Rose twelve percent" in doc.text
    assert "Revenue" in doc.text
    assert "<script" not in doc.text
    assert "alert(" not in doc.text
    assert "color:red" not in doc.text


def test_html_decodes_entities(tmp_path: Path) -> None:
    doc = load_html(write(tmp_path / "e.html", "<p>Churn &amp; retention &lt;5%</p>"))
    assert "&" in doc.text
    assert "&amp;" not in doc.text


# --------------------------------------------------------------------------- #
# json
# --------------------------------------------------------------------------- #
def test_json_is_flattened_to_readable_text(tmp_path: Path) -> None:
    payload = {"quarter": "Q3", "region": "EMEA", "revenue": 1250000}
    doc = load_json(write(tmp_path / "d.json", json.dumps(payload)))
    assert "EMEA" in doc.text
    assert "Q3" in doc.text
    assert "1250000" in doc.text


def test_json_array_of_objects(tmp_path: Path) -> None:
    payload = [{"a": 1}, {"b": 2}]
    doc = load_json(write(tmp_path / "d.json", json.dumps(payload)))
    assert "1" in doc.text and "2" in doc.text


def test_malformed_json_degrades_to_flat_text(tmp_path: Path) -> None:
    # Deliberate: one unparseable file must not abort a batch ingest. The
    # failure is recorded in metadata so it is still visible.
    doc = load_json(write(tmp_path / "bad.json", "{not json"))
    assert doc.metadata["loader"] == "json-fallback"
    assert doc.metadata["error"]
    assert "not json" in doc.text


# --------------------------------------------------------------------------- #
# delimited
# --------------------------------------------------------------------------- #
def test_csv_is_rendered_as_rows(tmp_path: Path) -> None:
    csv = "order_id,total,region\n1,100,EMEA\n2,200,APAC\n"
    doc = load_delimited(write(tmp_path / "o.csv", csv))
    assert "EMEA" in doc.text
    assert "APAC" in doc.text
    assert "order_id" in doc.text


def test_tsv_is_detected(tmp_path: Path) -> None:
    tsv = "order_id\ttotal\n1\t100\n"
    assert "100" in load_path(write(tmp_path / "o.tsv", tsv)).text


def test_empty_csv_is_handled(tmp_path: Path) -> None:
    doc = load_delimited(write(tmp_path / "empty.csv", ""))
    assert doc.text == "" or isinstance(doc.text, str)


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def test_discover_finds_supported_files(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    write(tmp_path / "a.md", "# A")
    write(tmp_path / "sub" / "b.txt", "B")
    write(tmp_path / "skip.zip", "x")
    found = {p.name for p in discover_files(tmp_path)}
    assert found == {"a.md", "b.txt"}


def test_discover_non_recursive(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    write(tmp_path / "a.md", "# A")
    write(tmp_path / "sub" / "b.md", "# B")
    found = {p.name for p in discover_files(tmp_path, recursive=False)}
    assert found == {"a.md"}


def test_discover_single_file(tmp_path: Path) -> None:
    path = write(tmp_path / "a.md", "# A")
    assert discover_files(path) == [path]


def test_discover_empty_dir(tmp_path: Path) -> None:
    assert discover_files(tmp_path) == []


def test_supported_suffixes_cover_the_sample_corpus(docs_dir: Path) -> None:
    for path in docs_dir.glob("*"):
        assert path.suffix.lower() in SUPPORTED_SUFFIXES, f"{path.name} would not be ingested"


def test_sample_corpus_files_all_load(docs_dir: Path) -> None:
    for path in discover_files(docs_dir):
        doc = load_path(path)
        assert doc.text.strip(), f"{path.name} produced empty text"
        assert len(doc.text) > 100, f"{path.name} produced suspiciously little text"


def test_txt_loader_is_reachable_directly(tmp_path: Path) -> None:
    doc = load_text_file(write(tmp_path / "x.txt", "direct call"))
    assert "direct call" in doc.text
