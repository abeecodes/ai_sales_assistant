
import pytest

from sales_assistant.infrastructure.retrieval.rrf import (
    ReciprocalRankFusion,
)


@pytest.fixture
def fusion():
    return ReciprocalRankFusion(k=60)


def make_result(chunk_id, content="Test content"):
    return {
        "chunk_id": chunk_id,
        "content": content,
    }


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError, match="greater than 0"):
        ReciprocalRankFusion(k=0)


@pytest.mark.parametrize("top_k", [0, -1, 51])
def test_rrf_rejects_invalid_top_k(fusion, top_k):
    with pytest.raises(ValueError, match="top_k must be between 1 and 50"):
        fusion.fuse([], top_k=top_k)


def test_rrf_combines_two_ranked_lists(fusion):
    semantic_results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    keyword_results = [
        make_result("B"),
        make_result("D"),
        make_result("A"),
    ]

    results = fusion.fuse(
        [semantic_results, keyword_results],
        top_k=10,
    )

    assert len(results) == 4

    # B appears at rank 2 semantically and rank 1 by keyword.
    # It should receive the highest fused score.
    assert results[0]["chunk_id"] == "B"


def test_rrf_rewards_chunks_found_by_both_methods(fusion):
    semantic_results = [
        make_result("A"),
        make_result("B"),
    ]

    keyword_results = [
        make_result("B"),
        make_result("A"),
    ]

    results = fusion.fuse(
        [semantic_results, keyword_results]
    )

    assert results[0]["chunk_id"] == "A"
    assert results[0]["rrf_score"] == pytest.approx(
        (1 / 61) + (1 / 62)
    )


def test_rrf_handles_empty_result_lists(fusion):
    results = fusion.fuse(
        [
            [],
            [],
        ]
    )

    assert results == []


def test_rrf_handles_one_empty_result_list(fusion):
    semantic_results = [
        make_result("A"),
        make_result("B"),
    ]

    results = fusion.fuse(
        [
            semantic_results,
            [],
        ]
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "A"


def test_rrf_does_not_duplicate_chunks(fusion):
    semantic_results = [
        make_result("A"),
        make_result("A"),
        make_result("B"),
    ]

    results = fusion.fuse([semantic_results])

    assert len(results) == 2

    chunk_a = next(
        item for item in results
        if item["chunk_id"] == "A"
    )

    # Only its first occurrence contributes.
    assert chunk_a["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_preserves_original_result_data(fusion):
    semantic_results = [
        {
            "chunk_id": "A",
            "content": "Mainland business setup",
            "source_url": "https://www.inzone.ae/",
            "similarity_score": 0.89,
        }
    ]

    results = fusion.fuse([semantic_results])

    assert results[0]["content"] == "Mainland business setup"
    assert results[0]["source_url"] == "https://www.inzone.ae/"
    assert results[0]["similarity_score"] == 0.89


def test_rrf_respects_top_k(fusion):
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
        make_result("D"),
    ]

    fused = fusion.fuse([results], top_k=2)

    assert len(fused) == 2
    assert [item["chunk_id"] for item in fused] == ["A", "B"]


def test_rrf_records_original_ranks(fusion):
    semantic_results = [
        make_result("A"),
        make_result("B"),
    ]

    keyword_results = [
        make_result("B"),
        make_result("A"),
    ]

    results = fusion.fuse(
        [semantic_results, keyword_results]
    )

    chunk_a = next(
        item for item in results
        if item["chunk_id"] == "A"
    )

    assert chunk_a["retrieval_ranks"] == {
        0: 1,
        1: 2,
    }
