import math
from urllib.parse import urlparse

from sales_assistant.modules.evaluation.schemas import (
    FactAssessment,
    RequiredFact,
    RetrievalMetrics,
)

# ============================================================
# LEGACY KEYWORD METRICS
# ============================================================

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
    return " ".join(value.casefold().split())


def normalize_url(url: str) -> str:
    return url.strip().rstrip("/").casefold()


def unique_urls(urls: list[str]) -> list[str]:
    result = []
    seen = set()

    for url in urls:
        normalized = normalize_url(url)

        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(url)

    return result


def keyword_variants(keyword: str) -> list[str]:
    variants = [keyword]

    variants.extend(
        KEYWORD_ALIASES.get(
            normalize_text(keyword),
            [],
        )
    )

    return list(
        dict.fromkeys(
            normalize_text(variant)
            for variant in variants
            if normalize_text(variant)
        )
    )


# ============================================================
# LEGACY RANKING METRICS
# ============================================================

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

    ideal_relevant_count = min(
        len(relevant_sources),
        5,
    )

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    ndcg_at_5 = (
        dcg / idcg
        if idcg
        else 0.0
    )

    return (
        round(recall_at_5, 4),
        round(recall_at_10, 4),
        round(mrr, 4),
        round(ndcg_at_5, 4),
    )


# ============================================================
# LEGACY RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(
    expected_keywords: list[str],
    retrieved_text: str,
    expected_source_urls: list[str],
    retrieved_source_urls: list[str],
    retrieved_chunks: int,
    context_blocks: int,
):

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
        expected_urls,
        retrieved_urls,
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


# ============================================================
# FACT-CENTRIC METRICS
# ============================================================

IMPORTANCE_WEIGHTS = {
    "low": 1,
    "medium": 2,
    "high": 3,
}


def calculate_fact_coverage(
    required_facts: list[RequiredFact],
    assessments: list[FactAssessment],
) -> tuple[float, float, float]:

    if not required_facts:
        return 0.0, 0.0, 0.0

    assessment_map = {
        item.fact_id: item.supported
        for item in assessments
    }

    supported = sum(
        assessment_map.get(fact.id, False)
        for fact in required_facts
    )

    fact_coverage = supported / len(required_facts)

    total_weight = sum(
        IMPORTANCE_WEIGHTS[fact.importance]
        for fact in required_facts
    )

    supported_weight = sum(
        IMPORTANCE_WEIGHTS[fact.importance]
        for fact in required_facts
        if assessment_map.get(fact.id, False)
    )

    weighted_coverage = (
        supported_weight / total_weight
        if total_weight
        else 0.0
    )

    critical_facts = [
        fact
        for fact in required_facts
        if fact.importance == "high"
    ]

    critical_supported = sum(
        assessment_map.get(fact.id, False)
        for fact in critical_facts
    )

    critical_coverage = (
        critical_supported / len(critical_facts)
        if critical_facts
        else 1.0
    )

    return (
        round(fact_coverage, 4),
        round(weighted_coverage, 4),
        round(critical_coverage, 4),
    )


def calculate_chunk_relevance(
    relevance_scores: list[int],
) -> tuple[int, int, float]:

    if not relevance_scores:
        return 0, 0, 0.0

    relevant = sum(
        score >= 2
        for score in relevance_scores
    )

    irrelevant = len(relevance_scores) - relevant

    precision = relevant / len(relevance_scores)

    return relevant, irrelevant, round(precision, 4)


def validate_source_domains(
    source_urls: list[str],
    allowed_domains: list[str],
) -> bool:

    if not allowed_domains:
        return True

    allowed = {
        domain.casefold().strip().lstrip(".")
        for domain in allowed_domains
    }

    for url in source_urls:

        hostname = (
            urlparse(url).hostname or ""
        ).casefold()

        if not any(
            hostname == domain
            or hostname.endswith("." + domain)
            for domain in allowed
        ):
            return False

    return True