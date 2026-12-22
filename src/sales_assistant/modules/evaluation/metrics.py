import math

from sales_assistant.modules.evaluation.schemas import RetrievalMetrics


# Controlled aliases for known terminology differences.
# Add aliases only when they are genuinely equivalent.
KEYWORD_ALIASES: dict[str, list[str]] = {
    "business license": [
        "business licence",
        "trade license",
        "trade licence",
    ],
    "rental agreement": [
        "tenancy contract",
        "lease agreement",
    ],
    "memorandum of association": [
        "moa",
    ],
}


def normalize_text(value: str) -> str:
    """Normalize text for case-insensitive phrase matching."""
    return " ".join(value.casefold().split())


def normalize_url(url: str) -> str:
    """Normalize trailing slashes and case for URL comparison."""
    return url.strip().rstrip("/").casefold()


def unique_urls(urls: list[str]) -> list[str]:
    """Remove duplicate URLs while preserving their original order."""
    result = []
    seen = set()

    for url in urls:
        normalized = normalize_url(url)

        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(url)

    return result


def keyword_variants(keyword: str) -> list[str]:
    """Return the canonical keyword and its configured aliases."""
    variants = [keyword]
    variants.extend(KEYWORD_ALIASES.get(
        normalize_text(keyword),
        [],
    ))

    return list(dict.fromkeys(
        normalize_text(variant)
        for variant in variants
        if normalize_text(variant)
    ))


def calculate_ranking_metrics(
    expected_source_urls: list[str],
    retrieved_source_urls: list[str],
) -> tuple[float, float, float, float]:

    expected_urls = unique_urls(expected_source_urls)
    retrieved_urls = unique_urls(retrieved_source_urls)

    relevant_sources = {
        normalize_url(url)
        for url in expected_urls
    }

    ranked_sources = [
        normalize_url(url)
        for url in retrieved_urls
    ]

    if not relevant_sources:
        return 1.0, 1.0, 1.0, 1.0

    relevant_ranks = [
        rank
        for rank, source in enumerate(ranked_sources, start=1)
        if source in relevant_sources
    ]

    recall_at_5 = (
        sum(
            source in relevant_sources
            for source in ranked_sources[:5]
        )
        / len(relevant_sources)
    )

    recall_at_10 = (
        sum(
            source in relevant_sources
            for source in ranked_sources[:10]
        )
        / len(relevant_sources)
    )

    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0.0
    )

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank in relevant_ranks
        if rank <= 5
    )

    ideal_relevant_count = min(len(relevant_sources), 5)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    ndcg_at_5 = dcg / idcg if idcg else 0.0

    return (
        round(recall_at_5, 4),
        round(recall_at_10, 4),
        round(mrr, 4),
        round(ndcg_at_5, 4),
    )


def calculate_retrieval_metrics(
    expected_keywords: list[str],
    retrieved_text: str,
    expected_source_urls: list[str],
    retrieved_source_urls: list[str],
    retrieved_chunks: int,
    context_blocks: int,
) -> tuple[
    RetrievalMetrics,
    list[str],
    list[str],
    list[str],
    list[str],
]:

    normalized_text = normalize_text(retrieved_text)

    matched_keywords = []
    missing_keywords = []

    for keyword in expected_keywords:

        variants = keyword_variants(keyword)

        if any(
            variant in normalized_text
            for variant in variants
        ):
            matched_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)

    expected_urls = unique_urls(expected_source_urls)
    retrieved_urls = unique_urls(retrieved_source_urls)

    normalized_sources = {
        normalize_url(url)
        for url in retrieved_urls
    }

    matched_sources = [
        url
        for url in expected_urls
        if normalize_url(url) in normalized_sources
    ]

    missing_sources = [
        url
        for url in expected_urls
        if normalize_url(url) not in normalized_sources
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords
        else 1.0
    )

    source_coverage = (
        len(matched_sources) / len(expected_urls)
        if expected_urls
        else 1.0
    )

    (
        recall_at_5,
        recall_at_10,
        mrr,
        ndcg_at_5,
    ) = calculate_ranking_metrics(
        expected_source_urls=expected_urls,
        retrieved_source_urls=retrieved_urls,
    )

    metrics = RetrievalMetrics(
        total_expected_keywords=len(expected_keywords),
        matched_keywords=len(matched_keywords),
        keyword_coverage=round(keyword_coverage, 4),

        expected_sources=len(expected_urls),
        retrieved_sources=len(matched_sources),
        source_coverage=round(source_coverage, 4),

        retrieved_chunks=retrieved_chunks,
        context_blocks=context_blocks,

        recall_at_5=recall_at_5,
        recall_at_10=recall_at_10,
        mrr=mrr,
        ndcg_at_5=ndcg_at_5,
    )

    return (
        metrics,
        matched_keywords,
        missing_keywords,
        matched_sources,
        missing_sources,
    )