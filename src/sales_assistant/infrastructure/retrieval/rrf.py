
from collections import defaultdict
from typing import Any


class ReciprocalRankFusion:
    """
    Combines multiple ranked retrieval result lists
    using Reciprocal Rank Fusion.
    """

    def __init__(self, k: int = 60) -> None:
        if k <= 0:
            raise ValueError("RRF constant k must be greater than 0.")

        self.k = k

    def fuse(
        self,
        ranked_lists: list[list[dict[str, Any]]],
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
    
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50.")

        scores = defaultdict(float)
        documents = {}
        ranks = defaultdict(dict)

        for list_index, results in enumerate(ranked_lists):

            # Prevent duplicate chunks in one ranked list
            # from contributing more than once.
            seen = set()

            for rank, result in enumerate(results, start=1):

                chunk_id = result["chunk_id"]

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                scores[chunk_id] += 1.0 / (self.k + rank)

                ranks[chunk_id][list_index] = rank

                if chunk_id not in documents:
                    documents[chunk_id] = dict(result)

        fused_results = []

        for chunk_id, score in scores.items():

            fused_result = documents[chunk_id].copy()

            fused_result["rrf_score"] = score
            fused_result["retrieval_ranks"] = ranks[chunk_id]

            fused_results.append(fused_result)

        fused_results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return fused_results[:top_k]
