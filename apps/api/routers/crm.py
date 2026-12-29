
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.schemas.crm import CustomerResponse, LeadResponse
from sales_assistant.infrastructure.database.repositories import (
    CustomerContactRepository,
    CustomerRepository,
    LeadQualificationRepository,
    LeadRepository,
)
from sales_assistant.infrastructure.database.session import get_db_session

router = APIRouter(
    prefix="/api/crm",
    tags=["CRM"],
)


@router.get(
    "/customers/{customer_id}",
    response_model=CustomerResponse,
)
async def get_customer(
    customer_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> CustomerResponse:
    customer_repository = CustomerRepository(session)
    contact_repository = CustomerContactRepository(session)
    lead_repository = LeadRepository(session)

    customer = await customer_repository.get_by_id(customer_id)

    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )

    contacts = await contact_repository.get_by_customer(customer_id)
    leads = await lead_repository.get_by_customer(customer_id)

    return CustomerResponse(
        id=customer.id,
        full_name=customer.full_name,
        company_name=customer.company_name,
        preferred_contact_method=customer.preferred_contact_method,
        contacts=[
            {
                "id": contact.id,
                "contact_type": contact.contact_type,
                "contact_value": contact.contact_value,
                "is_primary": contact.is_primary,
                "is_verified": contact.is_verified,
            }
            for contact in contacts
        ],
        leads=[
            {
                "id": lead.id,
                "status": lead.status,
                "business_activity": lead.business_activity,
                "license_type": lead.license_type,
                "jurisdiction": lead.jurisdiction,
                "budget_amount": lead.budget_amount,
                "budget_currency": lead.budget_currency,
                "expected_start_timeline": lead.expected_start_timeline,
            }
            for lead in leads
        ],
    )


@router.get(
    "/leads/{lead_id}",
    response_model=LeadResponse,
)
async def get_lead(
    lead_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> LeadResponse:
    lead_repository = LeadRepository(session)
    qualification_repository = LeadQualificationRepository(session)

    lead = await lead_repository.get_by_id(lead_id)

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Lead not found.",
        )

    qualifications = await qualification_repository.get_all(lead_id)

    return LeadResponse(
        id=lead.id,
        customer_id=lead.customer_id,
        opportunity_name=lead.opportunity_name,
        status=lead.status,
        business_activity=lead.business_activity,
        license_type=lead.license_type,
        jurisdiction=lead.jurisdiction,
        budget_amount=lead.budget_amount,
        budget_currency=lead.budget_currency,
        expected_start_date=lead.expected_start_date,
        expected_start_timeline=lead.expected_start_timeline,
        qualifications=[
            {
                "topic": item.topic,
                "value": item.value,
                "status": item.status,
                "confidence_score": (
                    float(item.confidence_score)
                    if item.confidence_score is not None
                    else None
                ),
                "is_correction": item.is_correction,
            }
            for item in qualifications
        ],
    )
