
import pytest

from sales_assistant.modules.evaluation.metrics import (
    calculate_ranking_metrics,
)


def test_all_relevant_sources_retrieved_at_top():

    expected = ["A", "B"]

    retrieved = ["A", "B", "C"]

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        expected,
        retrieved,
    )

    assert recall5 == 1.0
    assert recall10 == 1.0
    assert mrr == 1.0
    assert ndcg5 == 1.0


def test_relevant_sources_ranked_lower():

    expected = ["A", "B"]

    retrieved = ["C", "A", "D", "B", "E"]

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        expected,
        retrieved,
    )

    assert recall5 == 1.0
    assert recall10 == 1.0
    assert mrr == 0.5
    assert ndcg5 == pytest.approx(0.6509, abs=0.0001)


def test_no_relevant_sources_retrieved():

    expected = ["A", "B"]

    retrieved = ["C", "D", "E"]

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        expected,
        retrieved,
    )

    assert recall5 == 0.0
    assert recall10 == 0.0
    assert mrr == 0.0
    assert ndcg5 == 0.0


def test_duplicate_retrieved_sources_are_removed():

    expected = ["A", "B"]

    retrieved = ["C", "A", "A", "B"]

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        expected,
        retrieved,
    )

    assert recall5 == 1.0
    assert recall10 == 1.0
    assert mrr == 0.5


def test_url_trailing_slashes_are_normalized():

    expected = ["https://example.com/page/"]

    retrieved = ["https://example.com/page"]

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        expected,
        retrieved,
    )

    assert recall5 == 1.0
    assert mrr == 1.0
    assert ndcg5 == 1.0


def test_empty_expected_sources():

    recall5, recall10, mrr, ndcg5 = calculate_ranking_metrics(
        [],
        ["A", "B"],
    )

    assert recall5 == 1.0
    assert recall10 == 1.0
    assert mrr == 1.0
    assert ndcg5 == 1.0
