"""Hybrid retrieval: RRF fusion, query sanitising, degradation."""

from __future__ import annotations

import pytest

from app.retrieval.hybrid import RRF_K, reciprocal_rank_fusion, to_tsquery


# --------------------------------------------------------------------------- #
# reciprocal rank fusion
# --------------------------------------------------------------------------- #
def test_single_list_preserves_order() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]])
    assert list(fused) == ["a", "b", "c"]
    assert fused["a"] > fused["b"] > fused["c"]


def test_agreement_is_rewarded() -> None:
    # "x" is rank 2 in both lists; "a" is rank 1 in one and absent from the other.
    fused = reciprocal_rank_fusion([["a", "x"], ["x", "b"]])
    assert fused["x"] > fused["a"]
    assert fused["x"] > fused["b"]


def test_scores_use_the_paper_formula() -> None:
    fused = reciprocal_rank_fusion([["a"], ["a"]], weights=[1.0, 1.0])
    assert fused["a"] == pytest.approx(2.0 / (RRF_K + 1))


def test_weights_scale_contribution() -> None:
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[0.9, 0.1])
    assert fused["a"] > fused["b"]


def test_id_appearing_twice_accumulates() -> None:
    once = reciprocal_rank_fusion([["a"]])
    twice = reciprocal_rank_fusion([["a"], ["a"]])
    assert twice["a"] > once["a"]


def test_empty_lists() -> None:
    assert reciprocal_rank_fusion([]) == {}
    assert reciprocal_rank_fusion([[], []]) == {}


def test_rank_beats_list_length() -> None:
    # Rank 1 of a 50-item list must outrank rank 2 of a 2-item list, so a bigger
    # candidate pool cannot silently promote a document merely by being in it.
    fused = reciprocal_rank_fusion([[f"d{i}" for i in range(50)], ["q0", "q1"]])
    assert fused["d0"] > fused["q1"]


def test_appearing_in_both_lists_outranks_single_high_rank() -> None:
    # "x" is rank 2 in the first list and rank 1 in the second; "a" is only rank 1.
    fused = reciprocal_rank_fusion([["a", "x"], ["x"]])
    assert fused["x"] > fused["a"]


def test_duplicate_ids_in_one_list_do_not_break_anything() -> None:
    fused = reciprocal_rank_fusion([["a", "a", "b"]])
    assert fused["a"] > fused["b"]


# --------------------------------------------------------------------------- #
# tsquery sanitising
# --------------------------------------------------------------------------- #
def test_simple_query_becomes_or_terms() -> None:
    assert to_tsquery("quarterly revenue") == "quarterly OR revenue"


def test_punctuation_is_stripped() -> None:
    assert "&" not in to_tsquery("revenue & churn")
    assert "'" not in to_tsquery("what's revenue")


def test_single_characters_are_dropped() -> None:
    assert to_tsquery("a b revenue") == "revenue"


def test_pure_numbers_yield_empty_query() -> None:
    # A bare number is more likely an id to be looked up than a search term.
    assert to_tsquery("12345") == ""


def test_operator_injection_cannot_survive() -> None:
    hostile = "revenue'; DROP TABLE business.orders; --"
    built = to_tsquery(hostile)
    assert ";" not in built and "'" not in built and "-" not in built
    assert "drop" in built  # kept as a harmless search term


def test_empty_query() -> None:
    assert to_tsquery("") == ""
    assert to_tsquery("   ") == ""
    assert to_tsquery("!!!") == ""


def test_query_is_lowercased() -> None:
    assert to_tsquery("EMEA Revenue") == "emea OR revenue"


# --------------------------------------------------------------------------- #
# degradation: retrieval must return empty, not raise
# --------------------------------------------------------------------------- #
async def test_retrieve_returns_empty_when_nothing_is_available() -> None:
    """No database must mean "no results", never a 500."""
    from app.models.domain import RetrievalStrategy
    from app.retrieval.hybrid import retrieve

    chunks, trace = await retrieve("anything at all", top_k=3)
    assert chunks == []
    assert trace.strategy is RetrievalStrategy.NONE
    assert trace.counts["selected"] == 0
    assert trace.duration_ms >= 0
