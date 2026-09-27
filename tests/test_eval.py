"""Evaluation: metric definitions, dataset loading, report aggregation.

The golden set is the regression gate for the whole pipeline, so its own
structure is asserted here: a set with no refusal case, or with duplicate ids,
would silently stop testing the thing that matters most.
"""

from __future__ import annotations

import json

import pytest

from app.eval.dataset import EvalCase, load_dataset
from app.eval.metrics import (
    MetricResult,
    citation_coverage,
    citation_precision,
    hit_rate,
    ndcg_at_k,
    normalize_bool,
    numeric_agreement,
    parse_json_response,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)


# --------------------------------------------------------------------------- #
# recall / precision
# --------------------------------------------------------------------------- #
def test_recall_perfect() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "b"], 3) == pytest.approx(1.0)


def test_recall_partial() -> None:
    assert recall_at_k(["a", "x"], ["a", "b"], 2) == pytest.approx(0.5)


def test_recall_respects_k() -> None:
    # b is retrieved but not in the top 2, so it does not count.
    assert recall_at_k(["a", "x", "b"], ["a", "b"], 2) == pytest.approx(0.5)


def test_recall_with_no_relevant_labels_is_vacuously_perfect() -> None:
    assert recall_at_k(["a"], [], 1) == 1.0


def test_precision_perfect() -> None:
    assert precision_at_k(["a", "b"], ["a", "b"], 2) == pytest.approx(1.0)


def test_precision_penalises_over_broad_retrieval() -> None:
    assert precision_at_k(["a", "x", "y"], ["a"], 3) < 0.5


def test_precision_of_nothing_retrieved() -> None:
    assert precision_at_k([], ["a"], 5) == 0.0


def test_precision_divides_by_what_was_retrieved() -> None:
    # P@k is relative to the results actually returned: asking for 5 and getting
    # 1 perfect hit is precision 1.0, not 0.2.
    assert precision_at_k(["a"], ["a"], 5) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# rank metrics
# --------------------------------------------------------------------------- #
def test_reciprocal_rank_first() -> None:
    assert reciprocal_rank(["a", "b"], ["a"]) == 1.0


def test_reciprocal_rank_second() -> None:
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == pytest.approx(0.5)


def test_reciprocal_rank_miss() -> None:
    assert reciprocal_rank(["a", "b"], ["z"]) == 0.0


def test_reciprocal_rank_empty() -> None:
    assert reciprocal_rank([], ["a"]) == 0.0


def test_ndcg_perfect() -> None:
    assert ndcg_at_k(["a", "b", "c"], ["a", "b", "c"], 3) == pytest.approx(1.0)


def test_ndcg_penalises_low_placement() -> None:
    good = ndcg_at_k(["a", "b", "c"], ["a"], 3)
    bad = ndcg_at_k(["b", "c", "a"], ["a"], 3)
    assert 0.0 < bad < good <= 1.0


def test_ndcg_without_labels_is_vacuously_perfect() -> None:
    # Consistent with recall@k: an unlabelled case cannot be failed on ranking.
    assert ndcg_at_k(["a"], [], 1) == 1.0


def test_hit_rate() -> None:
    assert hit_rate(["a", "b"], ["b"], k=2) == 1.0
    assert hit_rate(["a", "b"], ["z"], k=2) == 0.0


def test_hit_rate_defaults_to_top_one() -> None:
    assert hit_rate(["a", "b"], ["b"]) == 0.0
    assert hit_rate(["a", "b"], ["a"]) == 1.0


# --------------------------------------------------------------------------- #
# citation metrics
# --------------------------------------------------------------------------- #
def test_citation_precision_counts_dangling_markers() -> None:
    assert citation_precision("Rose [C1] and fell [C9].", ["C1"]) == pytest.approx(0.5)


def test_citation_precision_all_valid() -> None:
    assert citation_precision("Rose [C1] and fell [C2].", ["C1", "C2"]) == 1.0


def test_citation_precision_of_uncited_answer() -> None:
    assert citation_precision("No markers here.", ["C1"]) == 0.0


def test_citation_coverage_of_uncited_answer() -> None:
    assert citation_coverage("A claim. Another claim.") == 0.0


def test_citation_coverage_of_fully_cited_answer() -> None:
    answer = (
        "Net revenue retention reached 108 percent in Q3 [C1]. "
        "Gross churn held steady at 1.4 percent across the cohort [C2]."
    )
    assert citation_coverage(answer) == 1.0


def test_citation_coverage_is_partial_when_a_sentence_is_uncited() -> None:
    answer = (
        "Net revenue retention reached 108 percent in Q3 [C1]. "
        "Gross churn held steady at 1.4 percent across the entire cohort."
    )
    assert 0.0 < citation_coverage(answer) < 1.0


def test_citation_coverage_of_answer_with_no_substantive_sentences() -> None:
    # Nothing substantive to support, so there is nothing to measure.
    assert citation_coverage("Yes.") == 0.0


# --------------------------------------------------------------------------- #
# numeric agreement
# --------------------------------------------------------------------------- #
def test_numeric_agreement_perfect() -> None:
    assert numeric_agreement("Revenue was 1250000 USD.", "revenue 1250000") == pytest.approx(1.0)


@pytest.mark.parametrize(
    "answer",
    [
        "Revenue was 1,250,000 USD.",
        "Revenue was $1,250,000 USD.",
        "Revenue was 1250000.00 USD.",
    ],
)
def test_numeric_agreement_ignores_digit_formatting(answer: str) -> None:
    # Grouping and currency decoration are presentation, not correctness. Scoring
    # these as disagreements would make the metric fire on formatting noise.
    assert numeric_agreement(answer, "revenue 1250000") == pytest.approx(1.0)


def test_numeric_agreement_keeps_percent_distinct() -> None:
    assert numeric_agreement("Retention was 12%.", "retention 12") == 0.0
    assert numeric_agreement("Retention was 12%.", "retention 12%") == pytest.approx(1.0)


def test_numeric_agreement_detects_a_wrong_figure() -> None:
    assert numeric_agreement("Revenue was 999 USD.", "revenue 1250000") == 0.0


def test_numeric_agreement_is_partial() -> None:
    score = numeric_agreement("Totals were 10 and 20 and 999.", "10 and 20")
    assert score == pytest.approx(1.0)
    score = numeric_agreement("Totals were 10 and 999.", "10 and 20")
    assert score == pytest.approx(0.5)


def test_numeric_agreement_is_none_without_reference_numbers() -> None:
    assert numeric_agreement("Revenue rose.", "revenue rose") is None


def test_numeric_agreement_is_none_without_a_reference() -> None:
    assert numeric_agreement("Revenue was 5.", None) is None


# --------------------------------------------------------------------------- #
# token f1
# --------------------------------------------------------------------------- #
def test_token_f1_identical() -> None:
    assert token_f1("the quick brown fox", "the quick brown fox") == pytest.approx(1.0)


def test_token_f1_disjoint() -> None:
    assert token_f1("alpha beta", "gamma delta") == 0.0


def test_token_f1_is_order_insensitive() -> None:
    assert token_f1("a b c", "c b a") == pytest.approx(1.0)


def test_token_f1_partial() -> None:
    assert 0.0 < token_f1("net revenue retention 108 percent", "retention was 108 percent") < 1.0


def test_token_f1_empty_reference() -> None:
    assert token_f1("text", "") == 0.0


# --------------------------------------------------------------------------- #
# judge-response parsing
# --------------------------------------------------------------------------- #
def test_parse_plain_json() -> None:
    assert parse_json_response('{"faithful": true}')["faithful"] is True


def test_parse_json_wrapped_in_prose() -> None:
    raw = 'Sure! Here is my verdict:\n```json\n{"faithful": false}\n```\nHope that helps.'
    assert parse_json_response(raw)["faithful"] is False


def test_parse_json_from_garbage() -> None:
    assert parse_json_response("not json at all") == {}


def test_parse_empty() -> None:
    assert parse_json_response("") == {}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(True, True), (False, False), ("true", True), ("no", False), ("maybe", None)],
)
def test_normalize_bool(raw: object, expected: bool | None) -> None:
    assert normalize_bool(raw) is expected


# --------------------------------------------------------------------------- #
# metric container
# --------------------------------------------------------------------------- #
def test_metric_result_rounds_for_reporting() -> None:
    payload = MetricResult(name="mrr", score=0.123456).as_dict()
    assert payload["score"] == 0.1235
    assert payload["name"] == "mrr"


# --------------------------------------------------------------------------- #
# golden set
# --------------------------------------------------------------------------- #
def test_golden_set_loads_cleanly(golden_set) -> None:
    load = load_dataset(str(golden_set))
    assert load.dataset is not None
    assert not load.warnings
    assert len(load.dataset.cases) >= 5


def test_case_ids_are_unique(golden_set) -> None:
    load = load_dataset(str(golden_set))
    ids = [c.id for c in load.dataset.cases]
    assert len(ids) == len(set(ids))


def test_every_case_is_actionable(golden_set) -> None:
    load = load_dataset(str(golden_set))
    for case in load.dataset.cases:
        assert case.question.strip()
        assert case.category


def test_set_covers_all_three_categories(golden_set) -> None:
    load = load_dataset(str(golden_set))
    categories = {c.category for c in load.dataset.cases}
    assert {"narrative", "analytical", "refusal"} <= categories


def test_analytical_cases_require_a_numeric_reference(golden_set) -> None:
    # An analytical case with no reference answer cannot detect a wrong figure,
    # which is the failure mode that matters most for a BI tool.
    load = load_dataset(str(golden_set))
    for case in load.dataset.cases:
        if case.category == "analytical":
            assert case.reference_answer, f"{case.id} has no reference answer"


def test_case_round_trips_through_json() -> None:
    case = EvalCase(id="c1", question="What drove churn?", category="narrative")
    assert json.loads(case.model_dump_json())["id"] == "c1"


def test_missing_dataset_reports_an_error(tmp_path) -> None:
    load = load_dataset(str(tmp_path / "nope.yaml"))
    assert load.dataset is None
    assert load.error


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def test_score_retrieval_perfect_hit(sample_chunks) -> None:
    from app.eval.runner import score_retrieval

    case = EvalCase(
        id="c1",
        question="What was EMEA retention?",
        category="narrative",
        relevant_sources=["retention.md"],
    )
    scores = score_retrieval(
        case,
        sample_chunks,
        [c.chunk_id for c in sample_chunks],
        k=3,
    )
    assert scores["mrr"].score == pytest.approx(1.0)
    assert scores["mrr"].passed is not False
    assert scores["recall@3"].score == pytest.approx(1.0)


def test_score_retrieval_miss_is_flagged(sample_chunks) -> None:
    from app.eval.runner import score_retrieval

    case = EvalCase(
        id="c1",
        question="What?",
        category="narrative",
        relevant_sources=["a-document-that-is-not-there.md"],
    )
    scores = score_retrieval(case, sample_chunks, [c.chunk_id for c in sample_chunks], k=3)
    # Per-metric pass/fail is decided against the dataset thresholds during
    # aggregation, not per case, so only the score is meaningful here.
    assert scores["mrr"].score == 0.0
    assert scores["recall@3"].score == 0.0


def test_score_retrieval_skips_unlabelled_cases(sample_chunks) -> None:
    from app.eval.runner import score_retrieval

    case = EvalCase(id="c1", question="What?", category="narrative")
    assert score_retrieval(case, sample_chunks, [c.chunk_id for c in sample_chunks], k=3) == {}
