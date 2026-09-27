"""Citation resolution: the guarantee that [Cn] points at real evidence."""

from __future__ import annotations

import pytest

from app.agent.citations import (
    attach_citations,
    build_citations,
    dedupe_citations,
    estimate_confidence,
    extract_markers,
    grounding_report,
    looks_like_refusal,
)
from app.models.domain import RetrievedChunk, SourceKind


def make_chunk(
    cid: str, *, score: float = 0.02, section: str | None = None, uri: str | None = None
):
    return RetrievedChunk(
        chunk_id=cid,
        text=f"Evidence body for {cid}.",
        score=score,
        vector_score=score,
        keyword_score=None,
        source_kind=SourceKind.DOCUMENT,
        source_uri=uri or f"{cid}.md",
        title=f"{cid}.md",
        section=section,
    )


# --------------------------------------------------------------------------- #
# marker extraction
# --------------------------------------------------------------------------- #
def test_extracts_markers_in_order() -> None:
    assert extract_markers("A [C2] then [C1] then [C2] again.") == ["C2", "C1"]


def test_extracts_nothing_from_uncited_text() -> None:
    assert extract_markers("No citations here.") == []


def test_handles_empty_and_none() -> None:
    assert extract_markers("") == []
    assert extract_markers(None) == []


# --------------------------------------------------------------------------- #
# id assignment
# --------------------------------------------------------------------------- #
def test_ids_are_positional_and_dense() -> None:
    chunks = [make_chunk(f"c{i}") for i in range(5)]
    citations = build_citations(chunks)
    assert sorted(citations) == ["C1", "C2", "C3", "C4", "C5"]


def test_id_order_matches_retrieval_order() -> None:
    # [C3] must be the third passage, because that is how the context block
    # numbered them. If these two orders ever diverge, citations lie.
    chunks = [make_chunk(f"c{i}") for i in range(3)]
    citations = build_citations(chunks)
    assert citations["C1"].source_uri == "c0.md"
    assert citations["C3"].source_uri == "c2.md"


# --------------------------------------------------------------------------- #
# attach_citations
# --------------------------------------------------------------------------- #
def test_resolves_valid_markers() -> None:
    chunks = [make_chunk("c0"), make_chunk("c1")]
    text, citations, dangling = attach_citations("Revenue rose [C1] while churn fell [C2].", chunks)
    assert [c.citation_id for c in citations] == ["C1", "C2"]
    assert dangling == []
    assert "[C1]" in text


def test_dangling_marker_is_dropped_not_emitted() -> None:
    chunks = [make_chunk("c0")]
    text, citations, dangling = attach_citations("Revenue rose [C1] sharply [C9].", chunks)
    assert dangling == ["C9"]
    assert "[C9]" not in text, "a marker with no evidence must never reach the user"
    assert [c.citation_id for c in citations] == ["C1"]


def test_dangling_removal_does_not_break_sentences() -> None:
    chunks = [make_chunk("c0")]
    text, _, _ = attach_citations("The rate rose [C1] sharply [C9].", chunks)
    assert "  " not in text
    assert " ." not in text
    assert text.strip().endswith(".")


def test_uncited_answer_yields_no_citations() -> None:
    chunks = [make_chunk("c0")]
    _text, citations, dangling = attach_citations("I have no idea.", chunks)
    assert citations == []
    assert dangling == []


def test_only_referenced_chunks_are_cited() -> None:
    chunks = [make_chunk(f"c{i}") for i in range(4)]
    _, citations, _ = attach_citations("Only this one [C2].", chunks)
    assert [c.citation_id for c in citations] == ["C2"]


def test_orphan_evidence_is_not_cited() -> None:
    chunks = [make_chunk(f"c{i}") for i in range(4)]
    _, citations, _ = attach_citations("One fact [C1].", chunks)
    assert len(citations) == 1


def test_empty_answer_text() -> None:
    chunks = [make_chunk("c0")]
    text, citations, _ = attach_citations("", chunks)
    assert text == "" and citations == []


# --------------------------------------------------------------------------- #
# dedupe
# --------------------------------------------------------------------------- #
def test_dedupe_keeps_best_scoring_snippet_per_source() -> None:
    citations = build_citations(
        [
            make_chunk("a", score=0.01, section="One", uri="doc.md"),
            make_chunk("b", score=0.05, section="One", uri="doc.md"),
        ]
    )
    deduped = dedupe_citations(list(citations.values()))
    assert len(deduped) == 1
    assert deduped[0].score == 0.05


def test_dedupe_keeps_distinct_sections() -> None:
    citations = build_citations(
        [
            make_chunk("a", section="One", uri="doc.md"),
            make_chunk("b", section="Two", uri="doc.md"),
        ]
    )
    assert len(dedupe_citations(list(citations.values()))) == 2


# --------------------------------------------------------------------------- #
# grounding
# --------------------------------------------------------------------------- #
def test_fully_cited_answer_is_grounded() -> None:
    chunks = [make_chunk("c0"), make_chunk("c1")]
    text, citations, _ = attach_citations(
        "Net retention was 108 percent in Q3 [C1]. Churn stayed at 1.4 percent [C2].", chunks
    )
    assert grounding_report(text, citations) is True


def test_uncited_paragraph_is_not_grounded() -> None:
    chunks = [make_chunk("c0")]
    text, citations, _ = attach_citations(
        "Retention was 108 percent [C1].\n\nChurn was terrible.", chunks
    )
    assert grounding_report(text, citations) is False


def test_uncited_answer_is_not_grounded() -> None:
    assert grounding_report("A long uncited factual claim about revenue.", []) is False


def test_empty_answer_is_not_grounded() -> None:
    assert grounding_report("", []) is False


def test_caveats_and_headings_do_not_break_grounding() -> None:
    chunks = [make_chunk("c0")]
    text, citations, _ = attach_citations(
        "## Findings\n\nNet retention was 108 percent in Q3 [C1].\n\nCaveats: sample size is small.",
        chunks,
    )
    assert grounding_report(text, citations) is True


def test_trivial_paragraphs_are_skipped() -> None:
    chunks = [make_chunk("c0")]
    text, citations, _ = attach_citations("Yes.\n\nNet retention was 108 percent [C1].", chunks)
    assert grounding_report(text, citations) is True


# --------------------------------------------------------------------------- #
# confidence
# --------------------------------------------------------------------------- #
def test_confidence_is_zero_when_ungrounded() -> None:
    assert estimate_confidence([make_chunk("c")], [], grounded=False, used_sql=False) == 0.0


def test_confidence_is_zero_without_evidence() -> None:
    assert estimate_confidence([], [], grounded=True, used_sql=True) == 0.0


def test_confidence_is_bounded_and_rises_with_coverage() -> None:
    chunks = [make_chunk("c0", score=0.03)]
    few = estimate_confidence(
        chunks, build_citations(chunks[:1]).values(), grounded=True, used_sql=False
    )
    many_chunks = [make_chunk(f"c{i}", score=0.03) for i in range(4)]
    many = estimate_confidence(
        many_chunks, build_citations(many_chunks).values(), grounded=True, used_sql=False
    )
    assert 0.0 <= few < many <= 1.0


def test_sql_usage_raises_confidence() -> None:
    chunks = [make_chunk("c0", score=0.03)]
    cited = build_citations(chunks).values()
    without = estimate_confidence(chunks, cited, grounded=True, used_sql=False)
    with_sql = estimate_confidence(chunks, cited, grounded=True, used_sql=True)
    assert with_sql > without


# --------------------------------------------------------------------------- #
# refusal detection
# --------------------------------------------------------------------------- #
def test_refusal_without_evidence() -> None:
    assert looks_like_refusal("I do not have information about that.", []) is True


def test_cited_answer_is_not_a_refusal() -> None:
    chunks = [make_chunk("c0")]
    assert looks_like_refusal("The documents do not contain it [C1].", chunks) is False


def test_confident_answer_is_not_a_refusal() -> None:
    assert looks_like_refusal("Revenue grew 12 percent.", []) is False


@pytest.mark.parametrize(
    "phrase",
    [
        "insufficient_evidence",
        "the documents do not contain that",
        "no information about pricing tiers",
        "this is not covered by any source",
        "I cannot answer that",
        "I don't have that data",
    ],
)
def test_refusal_phrases(phrase: str) -> None:
    assert looks_like_refusal(phrase, []) is True
