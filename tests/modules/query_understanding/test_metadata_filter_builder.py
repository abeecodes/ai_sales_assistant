
import pytest

from sales_assistant.modules.query_understanding.schemas import (
    BusinessEntities,
    QueryUnderstandingResponse,
)
from sales_assistant.modules.query_understanding.metadata_filter_builder import (
    build_metadata_filters,
)


def make_understanding(
    intent="business_setup",
    jurisdiction="unspecified",
    jurisdictions_mentioned=None,
    business_activity=None,
    license_type=None,
):
    return QueryUnderstandingResponse(
        original_query="Test query",
        intent=intent,
        entities=BusinessEntities(
            jurisdiction=jurisdiction,
            jurisdictions_mentioned=jurisdictions_mentioned or [],
            business_activity=business_activity,
            license_type=license_type,
        ),
        keywords=["Dubai", "business"],
        expanded_queries=["Dubai business setup"],
    )


def test_mainland_jurisdiction_filter():
    understanding = make_understanding(
        jurisdiction="mainland",
        jurisdictions_mentioned=["mainland"],
    )

    filters = build_metadata_filters(understanding)

    assert filters.jurisdiction == ["mainland"]


def test_free_zone_jurisdiction_filter():
    understanding = make_understanding(
        jurisdiction="free_zone",
        jurisdictions_mentioned=["free_zone"],
    )

    filters = build_metadata_filters(understanding)

    assert filters.jurisdiction == ["free_zone"]


def test_comparison_does_not_restrict_jurisdiction():
    understanding = make_understanding(
        intent="jurisdiction_comparison",
        jurisdiction="unspecified",
        jurisdictions_mentioned=[
            "mainland",
            "free_zone",
        ],
    )

    filters = build_metadata_filters(understanding)

    assert filters.jurisdiction == []
    assert filters.topic == ["jurisdiction_comparison"]


def test_business_activity_filter():
    understanding = make_understanding(
        business_activity="consultancy",
    )

    filters = build_metadata_filters(understanding)

    assert filters.business_activity == ["consultancy"]


def test_license_type_filter():
    understanding = make_understanding(
        license_type="professional",
    )

    filters = build_metadata_filters(understanding)

    assert filters.license_type == ["professional"]


def test_unsupported_license_type_is_ignored():
    understanding = make_understanding(
        license_type="unknown_license",
    )

    filters = build_metadata_filters(understanding)

    assert filters.license_type == []


def test_intent_maps_to_topic():
    understanding = make_understanding(
        intent="document_requirements",
    )

    filters = build_metadata_filters(understanding)

    assert filters.topic == ["document_requirements"]


def test_unspecified_jurisdiction_does_not_filter():
    understanding = make_understanding()

    filters = build_metadata_filters(understanding)

    assert filters.jurisdiction == []
