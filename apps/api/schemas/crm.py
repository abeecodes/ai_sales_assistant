
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CRMBaseSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CustomerContactResponse(CRMBaseSchema):
    id: UUID
    contact_type: str
    contact_value: str
    is_primary: bool
    is_verified: bool


class LeadSummaryResponse(CRMBaseSchema):
    id: UUID
    status: str
    business_activity: str | None = None
    license_type: str | None = None
    jurisdiction: str | None = None
    budget_amount: Decimal | None = None
    budget_currency: str | None = None
    expected_start_timeline: str | None = None


class CustomerResponse(CRMBaseSchema):
    id: UUID
    full_name: str | None = None
    company_name: str | None = None
    preferred_contact_method: str | None = None
    contacts: list[CustomerContactResponse] = Field(default_factory=list)
    leads: list[LeadSummaryResponse] = Field(default_factory=list)


class LeadQualificationResponse(CRMBaseSchema):
    topic: str
    value: Any
    status: str
    confidence_score: float | None = None
    is_correction: bool = False


class LeadResponse(CRMBaseSchema):
    id: UUID
    customer_id: UUID
    opportunity_name: str | None = None
    status: str
    business_activity: str | None = None
    license_type: str | None = None
    jurisdiction: str | None = None
    budget_amount: Decimal | None = None
    budget_currency: str | None = None
    expected_start_date: date | None = None
    expected_start_timeline: str | None = None
    qualifications: list[LeadQualificationResponse] = Field(
        default_factory=list
    )
