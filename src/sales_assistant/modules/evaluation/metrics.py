
from sales_assistant.modules.evaluation.schemas import RetrievalMetrics


def calculate_retrieval_metrics(
    expected_keywords: list[str],
    retrieved_text: str,
    expected_source_urls: list[str],
    retrieved_source_urls: list[str],
    retrieved_chunks: int,
    context_blocks: int,
) -> tuple[RetrievalMetrics, list[str], list[str], list[str], list[str]]:

    normalized_text = retrieved_text.casefold()

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.casefold() in normalized_text
    ]

    missing_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.casefold() not in normalized_text
    ]

    normalized_sources = {
        url.rstrip("/").casefold()
        for url in retrieved_source_urls
    }

    matched_sources = [
        url
        for url in expected_source_urls
        if url.rstrip("/").casefold() in normalized_sources
    ]

    missing_sources = [
        url
        for url in expected_source_urls
        if url.rstrip("/").casefold() not in normalized_sources
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords else 1.0
    )

    source_coverage = (
        len(matched_sources) / len(expected_source_urls)
        if expected_source_urls else 1.0
    )

    metrics = RetrievalMetrics(
        total_expected_keywords=len(expected_keywords),
        matched_keywords=len(matched_keywords),
        keyword_coverage=round(keyword_coverage, 4),
        expected_sources=len(expected_source_urls),
        retrieved_sources=len(matched_sources),
        source_coverage=round(source_coverage, 4),
        retrieved_chunks=retrieved_chunks,
        context_blocks=context_blocks,
    )

    return (
        metrics,
        matched_keywords,
        missing_keywords,
        matched_sources,
        missing_sources,
    )
