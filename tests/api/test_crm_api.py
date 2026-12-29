
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from apps.api.routers import crm
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sales_assistant.infrastructure.database.session import get_db_session


@pytest.fixture
def repositories():
    return {
        "customer": MagicMock(),
        "contact": MagicMock(),
        "lead": MagicMock(),
        "qualification": MagicMock(),
    }


@pytest.fixture
def client(monkeypatch, repositories):
    app = FastAPI()
    app.include_router(crm.router)

    async def override_db_session():
        yield MagicMock()

    app.dependency_overrides[get_db_session] = override_db_session

    monkeypatch.setattr(
        crm,
        "CustomerRepository",
        lambda session: repositories["customer"],
    )
    monkeypatch.setattr(
        crm,
        "CustomerContactRepository",
        lambda session: repositories["contact"],
    )
    monkeypatch.setattr(
        crm,
        "LeadRepository",
        lambda session: repositories["lead"],
    )
    monkeypatch.setattr(
        crm,
        "LeadQualificationRepository",
        lambda session: repositories["qualification"],
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def make_customer():
    return SimpleNamespace(
        id=uuid4(),
        full_name="John Smith",
        company_name="ABC Trading LLC",
        preferred_contact_method="email",
    )


def make_contact(customer_id):
    return SimpleNamespace(
        id=uuid4(),
        customer_id=customer_id,
        contact_type="email",
        contact_value="john@example.com",
        is_primary=True,
        is_verified=False,
    )


def make_lead(customer_id):
    return SimpleNamespace(
        id=uuid4(),
        customer_id=customer_id,
        opportunity_name="Company Formation",
        status="qualifying",
        business_activity="Consultancy",
        license_type="Professional",
        jurisdiction="mainland",
        budget_amount=Decimal("50000.00"),
        budget_currency="AED",
        expected_start_date=None,
        expected_start_timeline="Within 1 month",
    )


def make_qualification():
    return SimpleNamespace(
        topic="budget",
        value={"amount": 50000, "currency": "AED"},
        status="provided",
        confidence_score=0.95,
        is_correction=False,
    )


# ---------------------------------------------------------
# CUSTOMER API TESTS
# ---------------------------------------------------------


def test_get_customer_success(client, repositories):
    customer = make_customer()
    contact = make_contact(customer.id)
    lead = make_lead(customer.id)

    repositories["customer"].get_by_id = AsyncMock(
        return_value=customer
    )
    repositories["contact"].get_by_customer = AsyncMock(
        return_value=[contact]
    )
    repositories["lead"].get_by_customer = AsyncMock(
        return_value=[lead]
    )

    response = client.get(
        f"/api/crm/customers/{customer.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(customer.id)
    assert data["full_name"] == "John Smith"
    assert data["company_name"] == "ABC Trading LLC"

    assert len(data["contacts"]) == 1
    assert data["contacts"][0]["contact_type"] == "email"
    assert data["contacts"][0]["is_primary"] is True

    assert len(data["leads"]) == 1
    assert data["leads"][0]["business_activity"] == "Consultancy"
    assert data["leads"][0]["budget_currency"] == "AED"


def test_get_customer_not_found(client, repositories):
    repositories["customer"].get_by_id = AsyncMock(
        return_value=None
    )

    customer_id = uuid4()

    response = client.get(
        f"/api/crm/customers/{customer_id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Customer not found."

    repositories["contact"].get_by_customer.assert_not_called()
    repositories["lead"].get_by_customer.assert_not_called()


def test_get_customer_without_contacts_or_leads(client, repositories):
    customer = make_customer()

    repositories["customer"].get_by_id = AsyncMock(
        return_value=customer
    )
    repositories["contact"].get_by_customer = AsyncMock(
        return_value=[]
    )
    repositories["lead"].get_by_customer = AsyncMock(
        return_value=[]
    )

    response = client.get(
        f"/api/crm/customers/{customer.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["contacts"] == []
    assert data["leads"] == []


# ---------------------------------------------------------
# LEAD API TESTS
# ---------------------------------------------------------


def test_get_lead_success(client, repositories):
    lead = make_lead(uuid4())
    qualification = make_qualification()

    repositories["lead"].get_by_id = AsyncMock(
        return_value=lead
    )
    repositories["qualification"].get_all = AsyncMock(
        return_value=[qualification]
    )

    response = client.get(
        f"/api/crm/leads/{lead.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(lead.id)
    assert data["customer_id"] == str(lead.customer_id)
    assert data["status"] == "qualifying"
    assert data["business_activity"] == "Consultancy"
    assert data["license_type"] == "Professional"
    assert data["jurisdiction"] == "mainland"

    assert len(data["qualifications"]) == 1
    assert data["qualifications"][0]["topic"] == "budget"
    assert data["qualifications"][0]["status"] == "provided"
    assert data["qualifications"][0]["confidence_score"] == 0.95


def test_get_lead_not_found(client, repositories):
    repositories["lead"].get_by_id = AsyncMock(
        return_value=None
    )

    lead_id = uuid4()

    response = client.get(
        f"/api/crm/leads/{lead_id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Lead not found."

    repositories["qualification"].get_all.assert_not_called()


def test_get_lead_without_qualifications(client, repositories):
    lead = make_lead(uuid4())

    repositories["lead"].get_by_id = AsyncMock(
        return_value=lead
    )
    repositories["qualification"].get_all = AsyncMock(
        return_value=[]
    )

    response = client.get(
        f"/api/crm/leads/{lead.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["qualifications"] == []


# ---------------------------------------------------------
# INPUT VALIDATION TESTS
# ---------------------------------------------------------


def test_customer_invalid_uuid(client):
    response = client.get(
        "/api/crm/customers/not-a-valid-uuid"
    )

    assert response.status_code == 422


def test_lead_invalid_uuid(client):
    response = client.get(
        "/api/crm/leads/not-a-valid-uuid"
    )

    assert response.status_code == 422
