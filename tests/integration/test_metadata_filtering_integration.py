
import hashlib

import pytest

from sales_assistant.infrastructure.database.models.knowledge import (
    DocumentChunk,
    DocumentChunkSet,
)
from sales_assistant.infrastructure.database.models.source import Document
from sales_assistant.infrastructure.retrieval.keyword_search import (
    KeywordSearchRepository,
)
from sales_assistant.infrastructure.retrieval.vector_search import (
    VectorSearchRepository,
)
from sales_assistant.modules.retrieval.schemas import MetadataFilters

# ---------------------------------------------------------
# TEST METADATA
# ---------------------------------------------------------

@pytest.fixture
def sample_metadata():
    return [
        {
            "jurisdiction": ["free_zone"],
            "business_activity": ["consultancy"],
            "license_type": ["professional"],
            "topic": ["licensing"],
            "content_type": "guide",
        },
        {
            "jurisdiction": ["mainland"],
            "business_activity": ["trading"],
            "license_type": ["commercial"],
            "topic": ["licensing"],
            "content_type": "faq",
        },
        {
            "jurisdiction": ["free_zone"],
            "business_activity": ["consultancy"],
            "license_type": ["commercial"],
            "topic": ["business_setup"],
            "content_type": "blog",
        },
        {
            "jurisdiction": ["offshore"],
            "business_activity": ["holding"],
            "license_type": ["professional"],
            "topic": ["business_setup"],
            "content_type": "guide",
        },
    ]


# ---------------------------------------------------------
# SEED DATABASE
# ---------------------------------------------------------

async def seed_chunks(
    integration_db,
    seed_document_version,
    metadata,
):
    """
    Create indexed PostgreSQL chunks with different
    business metadata.
    """

    document_id, version_id = await seed_document_version(
        cleaned_content=(
            "Dubai business setup requirements and company formation. "
            "Professional and commercial licensing information."
        )
    )

    async with integration_db() as session:

        document = await session.get(Document, document_id)

        assert document is not None

        chunk_set = DocumentChunkSet(
            document_version_id=version_id,
            profile_hash=hashlib.sha256(
                b"metadata-filter-integration-test"
            ).hexdigest(),
            processing_profile={"test": True},
            is_active=True,
        )

        session.add(chunk_set)
        await session.flush()

        chunks = []

        for index, business_metadata in enumerate(metadata):

            chunk = DocumentChunk(
                chunk_set_id=chunk_set.id,
                chunk_index=index,
                content=(
                    "Dubai business setup requirements. "
                    f"Chunk number {index}. "
                    "Company formation and licensing information."
                ),
                token_count=15,
                embedding=[1.0] + [0.0] * 383,
                chunk_metadata={
                    "business_metadata": business_metadata,
                    "metadata_provenance": {
                        "schema_version": "1.0.0"
                    },
                    "metadata_hash": f"test-{index}",
                },
                content_hash=hashlib.sha256(
                    f"test-chunk-{index}".encode()
                ).hexdigest(),
            )

            chunks.append(chunk)
            session.add(chunk)

        document.indexed_version_id = version_id

        await session.commit()

        return [chunk.id for chunk in chunks]


# ---------------------------------------------------------
# RUN BOTH REPOSITORIES
# ---------------------------------------------------------

async def run_both_searches(session, filters):

    vector_repository = VectorSearchRepository(session)
    keyword_repository = KeywordSearchRepository(session)

    vector_results = await vector_repository.search(
        query_embedding=[1.0] + [0.0] * 383,
        top_k=20,
        min_similarity=-1.0,
        metadata_filters=filters,
    )

    keyword_results = await keyword_repository.search(
        query="Dubai business setup",
        top_k=20,
        metadata_filters=filters,
    )

    return vector_results, keyword_results


# ---------------------------------------------------------
# PARAMETERIZED POSTGRESQL INTEGRATION TEST
# ---------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters, expected_indexes",
    [

        # Single-field filtering
        pytest.param(
            MetadataFilters(
                jurisdiction=["free_zone"],
            ),
            {0, 2},
            id="jurisdiction",
        ),

        pytest.param(
            MetadataFilters(
                business_activity=["consultancy"],
            ),
            {0, 2},
            id="business-activity",
        ),

        pytest.param(
            MetadataFilters(
                license_type=["professional"],
            ),
            {0, 3},
            id="license-type",
        ),

        pytest.param(
            MetadataFilters(
                topic=["licensing"],
            ),
            {0, 1},
            id="topic",
        ),

        pytest.param(
            MetadataFilters(
                content_type=["guide"],
            ),
            {0, 3},
            id="content-type",
        ),

        # AND logic between different metadata fields
        pytest.param(
            MetadataFilters(
                jurisdiction=["free_zone"],
                license_type=["professional"],
            ),
            {0},
            id="multiple-fields-and",
        ),

        pytest.param(
            MetadataFilters(
                jurisdiction=["free_zone"],
                business_activity=["consultancy"],
                license_type=["commercial"],
                topic=["business_setup"],
            ),
            {2},
            id="multiple-fields-combined",
        ),

        # OR logic within the same metadata field
        pytest.param(
            MetadataFilters(
                jurisdiction=[
                    "free_zone",
                    "mainland",
                ],
            ),
            {0, 1, 2},
            id="multiple-values-or",
        ),

        pytest.param(
            MetadataFilters(
                license_type=[
                    "professional",
                    "commercial",
                ],
            ),
            {0, 1, 2, 3},
            id="license-type-multiple-values-or",
        ),

        # Empty and absent filters
        pytest.param(
            None,
            {0, 1, 2, 3},
            id="no-filters-none",
        ),

        pytest.param(
            MetadataFilters(),
            {0, 1, 2, 3},
            id="no-filters-empty",
        ),
    ],
)
async def test_metadata_filters_against_postgresql(
    integration_db,
    seed_document_version,
    sample_metadata,
    filters,
    expected_indexes,
):

    # Seed isolated test chunks
    chunk_ids = await seed_chunks(
        integration_db,
        seed_document_version,
        sample_metadata,
    )

    # Convert expected indexes into actual database IDs
    expected_ids = {
        chunk_ids[index]
        for index in expected_indexes
    }

    async with integration_db() as session:

        vector_results, keyword_results = await run_both_searches(
            session,
            filters,
        )

    # Extract actual chunk IDs
    vector_ids = {
        result["chunk_id"]
        for result in vector_results
    }

    keyword_ids = {
        result["chunk_id"]
        for result in keyword_results
    }

    # Verify semantic retrieval
    assert vector_ids == expected_ids, (
        f"Vector search failed for filters={filters}. "
        f"Expected={expected_ids}, Got={vector_ids}"
    )

    # Verify keyword retrieval
    assert keyword_ids == expected_ids, (
        f"Keyword search failed for filters={filters}. "
        f"Expected={expected_ids}, Got={keyword_ids}"
    )
