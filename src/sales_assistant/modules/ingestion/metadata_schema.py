
from typing import Literal

from pydantic import BaseModel, Field


Jurisdiction = Literal["mainland", "free_zone", "offshore"]

LicenseType = Literal[
    "commercial",
    "professional",
    "industrial",
    "tourism",
    "freelance",
]

ContentType = Literal[
    "service",
    "guide",
    "faq",
    "regulation",
    "blog",
    "other",
]

Topic = Literal[
    "business_setup",
    "licensing",
    "jurisdiction_comparison",
    "cost_and_fees",
    "document_requirements",
    "visa_and_immigration",
    "business_activity",
    "setup_process",
    "government_approvals",
    "taxation",
    "banking",
]


class BusinessMetadata(BaseModel):
    """
    Structured business-related metadata assigned to a page
    and inherited by its document chunks.
    """

    jurisdiction: list[Jurisdiction] = Field(default_factory=list)

    # Jurisdictions mentioned, but not necessarily applicable.
    jurisdictions_mentioned: list[Jurisdiction] = Field(
        default_factory=list
    )

    business_activity: list[str] = Field(default_factory=list)

    license_type: list[LicenseType] = Field(default_factory=list)

    topic: list[Topic] = Field(default_factory=list)

    content_type: ContentType = "other"


class MetadataProvenance(BaseModel):
    schema_version: str = "1.0.0"
    extractor_version: str = "1.0.0"
    classification_method: Literal["rules"] = "rules"


class PageMetadata(BaseModel):
    business_metadata: BusinessMetadata
    provenance: MetadataProvenance = Field(
        default_factory=MetadataProvenance
    )
