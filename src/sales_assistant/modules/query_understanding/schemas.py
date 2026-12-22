
from typing import Literal

from pydantic import BaseModel, Field, model_validator


Jurisdiction = Literal[
    "mainland",
    "free_zone",
    "offshore",
    "unspecified",
]


QueryIntent = Literal[
    "business_setup",
    "document_requirements",
    "licensing",
    "jurisdiction_comparison",
    "cost_and_fees",
    "visa_and_immigration",
    "business_activity",
    "setup_process",
    "government_approvals",
    "other",
]


class BusinessEntities(BaseModel):
    jurisdiction: Jurisdiction = "unspecified"

    jurisdictions_mentioned: list[
        Literal["mainland", "free_zone", "offshore"]
    ] = Field(default_factory=list)
    
    location: str | None = None

    business_activity: str | None = None

    license_type: str | None = None

    other_entities: list[str] = Field(default_factory=list)


class QueryUnderstandingRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


class QueryUnderstandingResponse(BaseModel):
    original_query: str

    intent: QueryIntent

    entities: BusinessEntities

    keywords: list[str] = Field(
        min_length=1,
        max_length=15,
    )

    expanded_queries: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    needs_clarification: bool = False

    clarification_question: str | None = None

    @model_validator(mode="after")
    def validate_clarification(self):
        if (
            self.needs_clarification
            and not self.clarification_question
        ):
            raise ValueError(
                "A clarification question is required "
                "when needs_clarification is True."
            )

        if (
            not self.needs_clarification
            and self.clarification_question
        ):
            raise ValueError(
                "Clarification question must be None "
                "when clarification is not required."
            )

        return self
