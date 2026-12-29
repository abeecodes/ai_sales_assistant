
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from apps.api.main import app
from sales_assistant.infrastructure.database.session import get_db_session
from sales_assistant.infrastructure.database.models.conversation import Conversation
from sales_assistant.infrastructure.database.models.customer import Customer
from sales_assistant.infrastructure.database.models.lead import Lead

@pytest.fixture
async def api_client(db_session):
    async def override_get_db_session():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db_session

    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        yield client

    app.dependency_overrides.pop(get_db_session, None)


@pytest.fixture
async def sales_context(db_session):
    customer = Customer(
        full_name="Test Customer",
        company_name="Test Business",
        preferred_contact_method="google_meet",
    )
    db_session.add(customer)
    await db_session.flush()

    lead = Lead(
        customer_id=customer.id,
        business_activity="Software consultancy",
        jurisdiction="mainland",
        status="qualifying",
    )
    db_session.add(lead)
    await db_session.flush()

    conversation = Conversation(
        customer_id=customer.id,
        lead_id=lead.id,
        status="active",
    )
    db_session.add(conversation)

    await db_session.commit()

    return {
        "customer": customer,
        "lead": lead,
        "conversation": conversation,
    }


def future_datetime(days: int = 3) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


@pytest.fixture
def meeting_payload(sales_context):
    return {
        "customer_id": str(sales_context["customer"].id),
        "lead_id": str(sales_context["lead"].id),
        "conversation_id": str(sales_context["conversation"].id),
        "meeting_method": "google_meet",
        "preferred_datetime": future_datetime(),
        "timezone": "Asia/Dubai",
        "duration_minutes": 30,
        "customer_notes": "Discuss business setup requirements.",
    }


@pytest.mark.asyncio
async def test_create_meeting(api_client, meeting_payload):
    response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["customer_id"] == meeting_payload["customer_id"]
    assert data["lead_id"] == meeting_payload["lead_id"]
    assert data["conversation_id"] == meeting_payload["conversation_id"]
    assert data["meeting_method"] == "google_meet"
    assert data["status"] == "requested"
    assert data["duration_minutes"] == 30
    assert data["timezone"] == "Asia/Dubai"


@pytest.mark.asyncio
async def test_get_meeting(api_client, meeting_payload):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )

    meeting_id = create_response.json()["id"]

    response = await api_client.get(
        f"/api/v1/meetings/{meeting_id}",
    )

    assert response.status_code == 200
    assert response.json()["id"] == meeting_id


@pytest.mark.asyncio
async def test_get_customer_meetings(
    api_client,
    meeting_payload,
    sales_context,
):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )
    assert create_response.status_code == 201

    customer_id = sales_context["customer"].id

    response = await api_client.get(
        f"/api/v1/meetings/customer/{customer_id}",
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["customer_id"] == str(customer_id)


@pytest.mark.asyncio
async def test_confirm_meeting(api_client, meeting_payload):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )
    meeting_id = create_response.json()["id"]

    confirm_payload = {
        "scheduled_datetime": future_datetime(4),
        "executive_name": "Sales Executive",
        "executive_email": "sales@example.com",
        "meeting_link": "https://meet.google.com/example-meeting",
    }

    response = await api_client.patch(
        f"/api/v1/meetings/{meeting_id}/confirm",
        json=confirm_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "confirmed"
    assert data["executive_name"] == "Sales Executive"
    assert data["meeting_link"] == confirm_payload["meeting_link"]


@pytest.mark.asyncio
async def test_reschedule_meeting(api_client, meeting_payload):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )
    meeting_id = create_response.json()["id"]

    new_datetime = future_datetime(5)

    response = await api_client.patch(
        f"/api/v1/meetings/{meeting_id}/reschedule",
        json={
            "new_datetime": new_datetime,
            "meeting_link": "https://meet.google.com/new-meeting",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "rescheduled"
    assert data["scheduled_datetime"] is None
    assert data["meeting_link"] == "https://meet.google.com/new-meeting"


@pytest.mark.asyncio
async def test_cancel_meeting(api_client, meeting_payload):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )
    meeting_id = create_response.json()["id"]

    response = await api_client.patch(
        f"/api/v1/meetings/{meeting_id}/cancel",
        json={
            "internal_notes": "Customer requested cancellation.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cancelled"
    assert data["internal_notes"] == "Customer requested cancellation."


@pytest.mark.asyncio
async def test_complete_meeting(api_client, meeting_payload):
    create_response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )
    meeting_id = create_response.json()["id"]

    confirm_response = await api_client.patch(
        f"/api/v1/meetings/{meeting_id}/confirm",
        json={
            "scheduled_datetime": future_datetime(4),
        },
    )
    assert confirm_response.status_code == 200

    response = await api_client.patch(
        f"/api/v1/meetings/{meeting_id}/complete",
        json={
            "internal_notes": "Consultation completed.",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"


@pytest.mark.asyncio
async def test_get_nonexistent_meeting_returns_404(api_client):
    from uuid import uuid4

    response = await api_client.get(
        f"/api/v1/meetings/{uuid4()}",
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_invalid_meeting_duration_returns_422(
    api_client,
    meeting_payload,
):
    meeting_payload["duration_minutes"] = 10

    response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_invalid_meeting_method_returns_422(
    api_client,
    meeting_payload,
):
    meeting_payload["meeting_method"] = "whatsapp"

    response = await api_client.post(
        "/api/v1/meetings",
        json=meeting_payload,
    )

    assert response.status_code == 422
