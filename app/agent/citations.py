"""Citation extraction and validation.

The agent is instructed to cite ``[C1]``, ``[C2]``... but instructions are not
guarantees. This module is the enforcement point: it parses the markers out of
the answer, maps them back to the chunks that were actually retrieved, and
resolves the result into :class:`Citation` objects.

Two failure modes are handled explicitly, because both are common in practice:

* **Dangling citation** -- the model cites ``[C9]`` when only 6 passages existed.
  The marker is dropped rather than emitted, so a citation can never point at
  evidence that was never shown.
* **Orphan citation** -- retrieved evidence that the answer never referenced.
  These are dropped, so ``citations`` contains exactly what the answer used.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.models.domain import Citation, RetrievedChunk
from app.obs.logging import log

_MARKER = re.compile(r"\[(C\d+)]")
# "According to [C1], ..." / "([C1], p. 3)" -- keep the marker, drop nothing else.
_INLINE_REF = re.compile(r"\s*\(?(?:see\s+)?((?:\[C\d+]\s*)+)\)?", re.IGNORECASE)


def extract_markers(text: str) -> list[str]:
    """Citation ids referenced in the answer, in order, de-duplicated."""
    seen: dict[str, None] = {}
    for marker in _MARKER.findall(text or ""):
        seen.setdefault(marker, None)
    return list(seen)


def normalize_markers(text: str) -> str:
    """Collapse ``[C1][C2]`` and ``[C1] [C2]`` into a consistent ``[C1] [C2]``."""
    if not text:
        return ""
    return re.sub(
        r"\s*((?:\[C\d+]\s*)+)", lambda m: " " + m.group(1).strip().replace(" ", " "), text
    )


def build_citations(chunks: Sequence[RetrievedChunk]) -> dict[str, Citation]:
    """Pre-assign ``[Cn]`` to each chunk. Index order is the citation id order.

    This must use the same ordering as :func:`app.agent.tools.render_context`,
    otherwise ``[C3]`` in the answer would point at a different passage.
    """
    out: dict[str, Citation] = {}
    for index, chunk in enumerate(chunks, start=1):
        out[f"C{index}"] = chunk.to_citation(f"C{index}")
    return out


def attach_citations(
    answer_text: str,
    chunks: Sequence[RetrievedChunk],
) -> tuple[str, list[Citation], list[str]]:
    """Resolve the answer's markers against retrieved chunks.

    Returns ``(cleaned_answer, citations, dangling_ids)``.
    """
    available = build_citations(chunks)
    referenced = extract_markers(answer_text)
    if not referenced:
        return answer_text.strip(), [], []

    valid = [cid for cid in referenced if cid in available]
    dangling = [cid for cid in referenced if cid not in available]
    if dangling:
        log.warning("citation.dangling", dropped=dangling)

    cleaned = answer_text
    for cid in dangling:
        cleaned = re.sub(rf"\[{cid}]", "", cleaned)
    # Whitespace tidy-up after marker removal. Only *horizontal* runs are
    # collapsed: paragraph breaks, bullet lists and Markdown tables are structure
    # the model was asked to produce, and flattening them would also destroy the
    # paragraph boundaries `grounding_report` checks.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # A marker that opened a sentence left a leading space behind.
    cleaned = re.sub(r"(^|\n) +", r"\1", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = cleaned.strip()

    citations = [available[cid] for cid in valid]
    return cleaned, citations, dangling


def dedupe_citations(citations: Sequence[Citation]) -> list[Citation]:
    """Collapse citations pointing at the same source, keeping the best snippet."""
    best: dict[str, Citation] = {}
    for citation in citations:
        key = f"{citation.source_kind}:{citation.source_uri}:{citation.section or ''}"
        current = best.get(key)
        if current is None or (citation.score or 0.0) > (current.score or 0.0):
            best[key] = citation
    return list(best.values())


def grounding_report(answer_text: str, citations: Sequence[Citation]) -> bool:
    """True when every factual sentence carries at least one valid citation.

    Deliberately strict: an answer with an uncited second paragraph is reported as
    ungrounded so the quality dashboard surfaces it, even if paragraph one is
    properly cited.
    """
    if not answer_text.strip():
        return False
    if not citations:
        return False

    valid = {c.citation_id for c in citations}
    paragraphs = [p for p in answer_text.split("\n\n") if p.strip()]
    checked = 0
    for paragraph in paragraphs:
        stripped = paragraph.strip()
        # Skip pure structure: headings, table rows, the caveats line.
        if stripped.startswith(("#", "|", "---")) or stripped.lower().startswith("caveats:"):
            continue
        # Very short interjections ("Yes.", "No data.") carry no claim to support.
        # The threshold is deliberately low: an uncited factual sentence must not
        # escape grounding just for being brief.
        if len(stripped) < 12:
            continue
        checked += 1
        markers = set(_MARKER.findall(stripped))
        if not markers or not markers.issubset(valid):
            return False
    return checked > 0


def estimate_confidence(
    chunks: Sequence[RetrievedChunk],
    citations: Sequence[Citation],
    *,
    grounded: bool,
    used_sql: bool,
) -> float:
    """Heuristic 0-1 confidence.

    Deliberately simple and inspectable. A learned confidence would be better but
    is not trustworthy without labelled calibration data, and a confidently wrong
    number on a dashboard is worse than an obviously low one.
    """
    if not grounded or not chunks:
        return 0.0

    top = max((c.score for c in chunks if c.score is not None), default=0.0)
    # RRF scores are small (~0.03); normalise against the theoretical maximum.
    retrieval_component = min(1.0, (top / 0.033) ** 0.5) if top > 0 else 0.0

    coverage = min(1.0, len(citations) / 3.0)
    sql_component = 0.6 if used_sql else 0.0
    score = 0.55 * retrieval_component + 0.30 * coverage + 0.15 * sql_component
    return round(min(1.0, score), 3)


def looks_like_refusal(answer_text: str, chunks: Sequence[RetrievedChunk]) -> bool:
    """True when the model declined because the corpus had nothing."""
    lowered = answer_text.lower()
    markers = (
        "insufficient_evidence",
        "do not contain",
        "does not contain",
        "no information",
        "not covered",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "no matching",
        "i don't have",
        "i do not have",
    )
    if not any(m in lowered for m in markers):
        return False
    return not chunks or not _MARKER.search(answer_text)


__all__ = [
    "attach_citations",
    "build_citations",
    "dedupe_citations",
    "estimate_confidence",
    "extract_markers",
    "grounding_report",
    "looks_like_refusal",
    "normalize_markers",
]
