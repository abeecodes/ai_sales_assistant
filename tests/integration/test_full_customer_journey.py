from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from sales_assistant.infrastructure.database.models.conversation import (
    Conversation,
    ConversationQualification,
)
from sales_assistant.infrastructure.database.models.customer import (
    Customer,
    CustomerContact,
)
from sales_assistant.infrastructure.database.models.lead import Lead
from sales_assistant.infrastructure.database.models.meeting import Meeting
from sales_assistant.modules.conversation.customer_information_service import (
    CustomerInformationService,
)
from sales_assistant.modules.conversation.lead_management_service import (
    LeadManagementService,
)
from sales_assistant.modules.conversation.meeting_handoff_service import (
    MeetingHandoffService,
)
from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)
from sales_assistant.modules.conversation.schemas import CustomerInformationData


@pytest.mark.asyncio
async def test_complete_customer_to_meeting_journey(db_session):
    # --------------------------------------------------
    # 1. Create an unidentified conversation
    # --------------------------------------------------

    conversation = Conversation(
        status="active",
        channel="web",
        current_stage="initial",
    )

    db_session.add(conversation)
    await db_session.flush()

    conversation_id = conversation.id

    # --------------------------------------------------
    # 2. Persist customer information
    # --------------------------------------------------

    customer_information_service = CustomerInformationService(db_session)

    information = [
        CustomerInformationData(
            field_name="full_name",
            value="Rahul Sharma",
            confidence_score=0.98,
        ),
        CustomerInformationData(
            field_name="company_name",
            value="Rahul Technologies",
            confidence_score=0.96,
        ),
        CustomerInformationData(
            field_name="email",
            value="rahul@example.com",
            confidence_score=0.99,
        ),
        CustomerInformationData(
            field_name="phone",
            value="+971501234567",
            confidence_score=0.98,
        ),
        CustomerInformationData(
            field_name="preferred_contact_method",
            value="google_meet",
            confidence_score=0.95,
        ),
    ]

    customer = await customer_information_service.process_information(
        conversation_id=conversation_id,
        information=information,
        source="customer_message",
    )

    assert customer is not None
    assert customer.full_name == "Rahul Sharma"
    assert customer.company_name == "Rahul Technologies"

    await db_session.flush()

    # --------------------------------------------------
    # 3. Verify customer contacts
    # --------------------------------------------------

    contacts_result = await db_session.execute(
        select(CustomerContact).where(CustomerContact.customer_id == customer.id)
    )

    contacts = contacts_result.scalars().all()

    assert len(contacts) == 2
    assert {contact.contact_type for contact in contacts} == {
        "email",
        "phone",
    }

    # --------------------------------------------------
    # 4. Create and link lead
    # --------------------------------------------------

    lead_service = LeadManagementService(db_session)

    lead = await lead_service.ensure_lead(conversation_id)

    assert lead is not None
    assert lead.customer_id == customer.id

    # --------------------------------------------------
    # 5. Add conversation qualifications
    # --------------------------------------------------

    qualification_data = [
        ("business_activity", "Software consultancy"),
        ("license_requirement", "Professional license"),
        ("jurisdiction", "mainland"),
        ("incorporation_location", "Dubai"),
        ("expected_start_timeline", "Within 30 days"),
        ("budget", "AED 50000"),
    ]

    for topic, value in qualification_data:
        qualification = ConversationQualification(
            conversation_id=conversation_id,
            topic=topic,
            value=value,
            status="confirmed",
            confidence_score=0.98,
        )

        db_session.add(qualification)

    await db_session.flush()

    # --------------------------------------------------
    # 6. Synchronise qualifications to lead
    # --------------------------------------------------

    await lead_service.sync_conversation_qualifications(conversation_id)

    await db_session.flush()

    assert lead.business_activity == "Software consultancy"
    assert lead.jurisdiction == "mainland"

    # --------------------------------------------------
    # 7. Request customer consultation
    # --------------------------------------------------
    meeting_management_service = MeetingManagementService(db_session)

    handoff_service = MeetingHandoffService(db_session)

    preferred_datetime = datetime.now(UTC) + timedelta(days=3)

    meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=preferred_datetime,
        meeting_method="google_meet",
        timezone_name="Asia/Dubai",
        duration_minutes=30,
        customer_notes="Discuss mainland professional licence.",
    )

    assert meeting is not None
    assert meeting.customer_id == customer.id
    assert meeting.lead_id == lead.id
    assert meeting.conversation_id == conversation_id
    assert meeting.status == "requested"

    # --------------------------------------------------
    # 8. Confirm meeting
    # --------------------------------------------------

    scheduled_datetime = datetime.now(UTC) + timedelta(days=4)

    confirmed_meeting = await meeting_management_service.confirm_meeting(
        meeting_id=meeting.id,
        scheduled_datetime=scheduled_datetime,
        executive_name="Dubai Business Consultant",
        executive_email="consultant@example.com",
        meeting_link="https://meet.google.com/example",
    )

    assert confirmed_meeting.status == "confirmed"
    assert confirmed_meeting.executive_name == ("Dubai Business Consultant")

    # --------------------------------------------------
    # 9. Verify persisted database relationships
    # --------------------------------------------------

    await db_session.commit()

    stored_conversation = await db_session.get(
        Conversation,
        conversation_id,
    )

    stored_customer = await db_session.get(
        Customer,
        customer.id,
    )

    stored_lead = await db_session.get(
        Lead,
        lead.id,
    )

    stored_meeting = await db_session.get(
        Meeting,
        meeting.id,
    )

    assert stored_conversation.customer_id == stored_customer.id
    assert stored_conversation.lead_id == stored_lead.id

    assert stored_lead.customer_id == stored_customer.id

    assert stored_meeting.customer_id == stored_customer.id
    assert stored_meeting.lead_id == stored_lead.id
    assert stored_meeting.conversation_id == conversation_id
    assert stored_meeting.status == "confirmed"

    assert stored_conversation.metadata_json["sales_handoff"]["meeting_requested"] is True

    # --------------------------------------------------
    # 10. Cancel the confirmed meeting
    # --------------------------------------------------

    cancelled_meeting = await meeting_management_service.cancel_meeting(
        meeting_id=meeting.id,
        internal_notes="Customer requested cancellation.",
    )

    assert cancelled_meeting.status == "cancelled"

    await db_session.refresh(lead)
    await db_session.refresh(stored_conversation)

    # All six qualifications were synchronised earlier.
    assert lead.status == "qualified"

    handoff_metadata = stored_conversation.metadata_json["sales_handoff"]

    assert handoff_metadata["meeting_requested"] is False
    assert handoff_metadata["meeting_status"] == "cancelled"

    # --------------------------------------------------
    # 11. Rebook a new meeting
    # --------------------------------------------------

    new_preferred_datetime = datetime.now(UTC) + timedelta(days=6)

    rebooked_meeting = await handoff_service.request_sales_consultation(
        conversation_id=conversation_id,
        customer_id=customer.id,
        lead_id=lead.id,
        preferred_datetime=new_preferred_datetime,
        meeting_method="google_meet",
        timezone_name="Asia/Dubai",
        duration_minutes=30,
        customer_notes="Follow-up consultation after cancellation.",
    )

    assert rebooked_meeting.id != meeting.id
    assert rebooked_meeting.status == "requested"

    # --------------------------------------------------
    # 12. Confirm the rebooked meeting
    # --------------------------------------------------

    final_scheduled_datetime = datetime.now(UTC) + timedelta(days=7)

    final_meeting = await meeting_management_service.confirm_meeting(
        meeting_id=rebooked_meeting.id,
        scheduled_datetime=final_scheduled_datetime,
        executive_name="Dubai Business Consultant",
        executive_email="consultant@example.com",
        meeting_link="https://meet.google.com/rebooked-example",
    )

    assert final_meeting.status == "confirmed"

    # --------------------------------------------------
    # 13. Verify final persisted state
    # --------------------------------------------------

    await db_session.commit()

    await db_session.refresh(lead)
    await db_session.refresh(stored_conversation)

    persisted_rebooked_meeting = await db_session.get(
        Meeting,
        rebooked_meeting.id,
    )

    assert persisted_rebooked_meeting is not None
    assert persisted_rebooked_meeting.status == "confirmed"
    assert persisted_rebooked_meeting.customer_id == customer.id
    assert persisted_rebooked_meeting.lead_id == lead.id
    assert persisted_rebooked_meeting.conversation_id == conversation_id

    assert lead.status == "meeting_scheduled"

    final_handoff = stored_conversation.metadata_json["sales_handoff"]

    assert final_handoff["meeting_requested"] is True
    assert final_handoff["meeting_status"] == "requested"
    assert final_handoff["meeting_id"] == str(rebooked_meeting.id)
