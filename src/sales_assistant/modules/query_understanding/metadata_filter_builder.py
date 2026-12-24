
from sales_assistant.modules.query_understanding.schemas import (
    QueryUnderstandingResponse,
)
from sales_assistant.modules.retrieval.schemas import MetadataFilters


# Only values supported by the MetadataFilters schema.
VALID_JURISDICTIONS = {
    "mainland",
    "free_zone",
    "offshore",
}

VALID_LICENSE_TYPES = {
    "commercial",
    "professional",
    "industrial",
    "tourism",
    "freelance",
}


# Map query-understanding intents to metadata topics.
INTENT_TO_TOPIC = {
    "business_setup": "business_setup",
    "document_requirements": "document_requirements",
    "licensing": "licensing",
    "jurisdiction_comparison": "jurisdiction_comparison",
    "cost_and_fees": "cost_and_fees",
    "visa_and_immigration": "visa_and_immigration",
    "business_activity": "business_activity",
    "setup_process": "setup_process",
    "government_approvals": "government_approvals",
}


def build_metadata_filters(
    understanding: QueryUnderstandingResponse,
) -> MetadataFilters:
    """
    Convert query understanding output into retrieval metadata filters.

    Rules:
    - Apply jurisdiction only when exactly one jurisdiction is identified.
    - Never apply a single-jurisdiction filter to comparisons.
    - Apply business activity when explicitly extracted.
    - Apply license type only when it matches supported values.
    - Map query intent to the corresponding metadata topic.
    """

    entities = getattr(understanding, "entities", None)

    if entities is None:
        return MetadataFilters()

    jurisdiction_filters = []

    mentioned = set(entities.jurisdictions_mentioned)

    is_comparison = (
        understanding.intent == "jurisdiction_comparison"
        or len(mentioned) > 1
    )

    # Do not restrict retrieval for comparison questions.
    if not is_comparison:
        if entities.jurisdiction in VALID_JURISDICTIONS:
            jurisdiction_filters = [entities.jurisdiction]

        elif len(mentioned) == 1:
            jurisdiction_filters = list(mentioned)

    # Business activity.
    business_activity_filters = []

    if entities.business_activity:
        activity = entities.business_activity.strip()

        if activity:
            business_activity_filters = [activity]

    # License type.
    license_type_filters = []

    if entities.license_type:
        license_type = entities.license_type.strip().lower()

        if license_type in VALID_LICENSE_TYPES:
            license_type_filters = [license_type]

    # Topic from query intent.
    topic_filters = []

    topic = INTENT_TO_TOPIC.get(understanding.intent)

    if topic:
        topic_filters = [topic]

    return MetadataFilters(
        jurisdiction=jurisdiction_filters,
        business_activity=business_activity_filters,
        license_type=license_type_filters,
        topic=topic_filters,
        content_type=[],
    )
