
from sqlalchemy import or_

from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
)


def build_metadata_conditions(metadata_filters) -> list:
    """
    Build SQLAlchemy conditions for business metadata filtering.

    OR logic:
        Multiple values within one metadata field.

    AND logic:
        Different metadata fields.

    Empty or absent filters do not restrict retrieval.
    """

    if metadata_filters is None:
        return []

    business_metadata = (
        DocumentChunk.chunk_metadata["business_metadata"]
    )

    conditions = []

    array_fields = (
        "jurisdiction",
        "business_activity",
        "license_type",
        "topic",
    )

    for field_name in array_fields:

        values = getattr(
            metadata_filters,
            field_name,
            [],
        )

        if not values:
            continue

        field_expression = business_metadata[field_name]

        matching_values = [
            field_expression.contains([value])
            for value in values
        ]

        conditions.append(or_(*matching_values))

    content_types = metadata_filters.content_type

    if content_types:
        content_type_expression = (
            business_metadata["content_type"].astext
        )

        conditions.append(
            content_type_expression.in_(content_types)
        )

    return conditions
