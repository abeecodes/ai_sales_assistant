from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from apps.api.routers.meeting import (
    get_meeting_service,
    router,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sales_assistant.infrastructure.database.session import get_db_session


@pytest.fixture
def mock_service():
    service = MagicMock()

    service.request_meeting = AsyncMock()
    service.get_meeting = AsyncMock()
    service.get_customer_meetings = AsyncMock()
    service.confirm_meeting = AsyncMock()
    service.reschedule_meeting = AsyncMock()
    service.cancel_meeting = AsyncMock()
    service.complete_meeting = AsyncMock()

    return service


@pytest.fixture
def app(mock_service):
    application = FastAPI()
    application.include_router(router)

    async def override_service():
        return mock_service

    async def override_session():
        yield AsyncMock()

    application.dependency_overrides[get_meeting_service] = override_service
    application.dependency_overrides[get_db_session] = override_session

    yield application

    application.dependency_overrides.clear()


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def sample_meeting():
    meeting = MagicMock()

    meeting.id = uuid4()
    meeting.customer_id = uuid4()
    meeting.lead_id = None
    meeting.conversation_id = None

    meeting.meeting_method = "google_meet"

    meeting.preferred_datetime = datetime.now(UTC) + timedelta(days=5)

    meeting.scheduled_datetime = None
    meeting.timezone = "Asia/Dubai"
    meeting.duration_minutes = 30

    meeting.status = "requested"

    meeting.executive_name = None
    meeting.executive_email = None
    meeting.meeting_link = None

    meeting.customer_notes = None
    meeting.internal_notes = None
    meeting.metadata_json = {}

    meeting.created_at = datetime.now(UTC)
    meeting.updated_at = datetime.now(UTC)

    return meeting


def meeting_payload(meeting):
    return {
        "id": str(meeting.id),
        "customer_id": str(meeting.customer_id),
        "lead_id": None,
        "conversation_id": None,
        "meeting_method": meeting.meeting_method,
        "preferred_datetime": meeting.preferred_datetime.isoformat(),
        "scheduled_datetime": None,
        "timezone": meeting.timezone,
        "duration_minutes": meeting.duration_minutes,
        "status": meeting.status,
        "executive_name": None,
        "executive_email": None,
        "meeting_link": None,
        "customer_notes": None,
        "internal_notes": None,
        "metadata_json": {},
        "created_at": meeting.created_at.isoformat(),
        "updated_at": meeting.updated_at.isoformat(),
    }


# --------------------------------------------------
# REQUEST MEETING
# --------------------------------------------------


def test_request_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.request_meeting.return_value = sample_meeting

    response = client.post(
        "/api/v1/meetings",
        json={
            "customer_id": str(sample_meeting.customer_id),
            "meeting_method": "google_meet",
            "preferred_datetime": (sample_meeting.preferred_datetime.isoformat()),
            "timezone": "Asia/Dubai",
            "duration_minutes": 30,
        },
    )

    assert response.status_code == 201
    assert response.json()["status"] == "requested"

    mock_service.request_meeting.assert_awaited_once()


def test_request_meeting_invalid_method(
    client,
    sample_meeting,
):
    response = client.post(
        "/api/v1/meetings",
        json={
            "customer_id": str(sample_meeting.customer_id),
            "meeting_method": "zoom",
            "preferred_datetime": (sample_meeting.preferred_datetime.isoformat()),
        },
    )

    assert response.status_code == 422


def test_request_meeting_invalid_duration(
    client,
    sample_meeting,
):
    response = client.post(
        "/api/v1/meetings",
        json={
            "customer_id": str(sample_meeting.customer_id),
            "meeting_method": "phone",
            "preferred_datetime": (sample_meeting.preferred_datetime.isoformat()),
            "duration_minutes": 10,
        },
    )

    assert response.status_code == 422


def test_request_meeting_invalid_customer_id(client):
    response = client.post(
        "/api/v1/meetings",
        json={
            "customer_id": "invalid-uuid",
            "meeting_method": "phone",
            "preferred_datetime": (datetime.now(UTC) + timedelta(days=5)).isoformat(),
        },
    )

    assert response.status_code == 422


def test_request_meeting_customer_not_found(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.request_meeting.side_effect = ValueError("Customer not found.")

    response = client.post(
        "/api/v1/meetings",
        json={
            "customer_id": str(sample_meeting.customer_id),
            "meeting_method": "phone",
            "preferred_datetime": (sample_meeting.preferred_datetime.isoformat()),
        },
    )

    assert response.status_code == 404
    assert "Customer not found" in response.json()["detail"]


# --------------------------------------------------
# GET MEETING
# --------------------------------------------------


def test_get_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.get_meeting.return_value = sample_meeting

    response = client.get(f"/api/v1/meetings/{sample_meeting.id}")

    assert response.status_code == 200
    assert response.json()["id"] == str(sample_meeting.id)


def test_get_meeting_not_found(
    client,
    mock_service,
):
    mock_service.get_meeting.side_effect = ValueError("Meeting not found.")

    response = client.get(f"/api/v1/meetings/{uuid4()}")

    assert response.status_code == 404


def test_get_meeting_invalid_uuid(client):
    response = client.get("/api/v1/meetings/not-a-uuid")

    assert response.status_code == 422


# --------------------------------------------------
# GET CUSTOMER MEETINGS
# --------------------------------------------------


def test_get_customer_meetings_success(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.get_customer_meetings.return_value = [sample_meeting]

    response = client.get(f"/api/v1/meetings/customer/{sample_meeting.customer_id}")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_customer_meetings_not_found(
    client,
    mock_service,
):
    mock_service.get_customer_meetings.side_effect = ValueError("Customer not found.")

    response = client.get(f"/api/v1/meetings/customer/{uuid4()}")

    assert response.status_code == 404


# --------------------------------------------------
# CONFIRM MEETING
# --------------------------------------------------


def test_confirm_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    sample_meeting.status = "confirmed"
    mock_service.confirm_meeting.return_value = sample_meeting

    scheduled_datetime = datetime.now(UTC) + timedelta(days=6)

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/confirm",
        json={
            "scheduled_datetime": scheduled_datetime.isoformat(),
            "executive_name": "Sales Executive",
            "executive_email": "sales@example.com",
            "meeting_link": "https://meet.google.com/abc-defg-hij",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "confirmed"


def test_confirm_meeting_invalid_status(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.confirm_meeting.side_effect = ValueError(
        "Only requested or rescheduled meetings can be confirmed."
    )

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/confirm",
        json={
            "scheduled_datetime": (datetime.now(UTC) + timedelta(days=5)).isoformat(),
        },
    )

    assert response.status_code == 400


# --------------------------------------------------
# RESCHEDULE MEETING
# --------------------------------------------------


def test_reschedule_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    sample_meeting.status = "rescheduled"
    mock_service.reschedule_meeting.return_value = sample_meeting

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/reschedule",
        json={
            "new_datetime": (datetime.now(UTC) + timedelta(days=8)).isoformat(),
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "rescheduled"


def test_reschedule_meeting_invalid_datetime(
    client,
    sample_meeting,
):
    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/reschedule",
        json={
            "new_datetime": "not-a-datetime",
        },
    )

    assert response.status_code == 422


# --------------------------------------------------
# CANCEL MEETING
# --------------------------------------------------


def test_cancel_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    sample_meeting.status = "cancelled"
    mock_service.cancel_meeting.return_value = sample_meeting

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/cancel",
        json={
            "internal_notes": "Customer requested cancellation.",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"


def test_cancel_meeting_invalid_status(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.cancel_meeting.side_effect = ValueError(
        "This meeting cannot be cancelled in its current status."
    )

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/cancel",
        json={},
    )

    assert response.status_code == 400


# --------------------------------------------------
# COMPLETE MEETING
# --------------------------------------------------


def test_complete_meeting_success(
    client,
    mock_service,
    sample_meeting,
):
    sample_meeting.status = "completed"
    mock_service.complete_meeting.return_value = sample_meeting

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/complete",
        json={
            "internal_notes": "Meeting completed successfully.",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"


def test_complete_meeting_invalid_status(
    client,
    mock_service,
    sample_meeting,
):
    mock_service.complete_meeting.side_effect = ValueError(
        "Only confirmed or rescheduled meetings can be completed."
    )

    response = client.patch(
        f"/api/v1/meetings/{sample_meeting.id}/complete",
        json={},
    )

    assert response.status_code == 400
