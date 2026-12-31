
from __future__ import annotations

import os
from typing import Any
from uuid import UUID

import httpx
import streamlit as st
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv(
    "DUBAI_ASSISTANT_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

CONVERSATION_ENDPOINT = f"{API_URL}/api/v1/conversations"
MESSAGE_ENDPOINT = f"{CONVERSATION_ENDPOINT}/message"

TIMEOUT = 120.0


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="InZone | Business Setup Assistant",
    page_icon="💼",
    layout="centered",
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = st.query_params.get(
        "conversation_id"
    )

if "loaded_conversation_id" not in st.session_state:
    st.session_state.loaded_conversation_id = None

if "conversation_state" not in st.session_state:
    st.session_state.conversation_state = None

if "customer_id" not in st.session_state:
    st.session_state.customer_id = None

if "lead_id" not in st.session_state:
    st.session_state.lead_id = None

if "booking_calendar_visible" not in st.session_state:
    st.session_state.booking_calendar_visible = False


# --------------------------------------------------
# API communication
# --------------------------------------------------

def api_request(
    method: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:

    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.request(
            method=method,
            url=endpoint,
            json=payload,
        )

        response.raise_for_status()
        return response.json()


def create_conversation() -> str:

    result = api_request(
        "POST",
        CONVERSATION_ENDPOINT,
        {
            "channel": "web",
            "metadata": {
                "source": "streamlit",
            },
        },
    )

    conversation_id = result["conversation_id"]

    st.session_state.conversation_id = conversation_id
    st.session_state.messages = []
    st.session_state.conversation_state = result
    st.session_state.loaded_conversation_id = conversation_id

    st.query_params["conversation_id"] = conversation_id

    return conversation_id


def load_conversation(conversation_id: str) -> None:

    result = api_request(
        "GET",
        f"{CONVERSATION_ENDPOINT}/{conversation_id}/history",
    )

    messages = []

    for item in result.get("messages", []):

        role = item["role"]

        if role == "customer":
            role = "user"

        if role not in {"user", "assistant"}:
            continue

        metadata = item.get("message_metadata") or {}

        messages.append({
            "role": role,
            "content": item["content"],
            "sources": metadata.get(
                "sources",
                metadata.get("retrieval_sources", []),
            ),
        })

    st.session_state.messages = messages

    st.session_state.customer_id = result.get("customer_id")
    st.session_state.lead_id = result.get("lead_id")

    # Fetch the actual conversation state separately.
    state = api_request(
        "GET",
        f"{CONVERSATION_ENDPOINT}/{conversation_id}",
    )

    st.session_state.conversation_state = state
    st.session_state.customer_id = state.get("customer_id")
    st.session_state.lead_id = state.get("lead_id")

    st.session_state.loaded_conversation_id = conversation_id

def send_message(
    conversation_id: str,
    message: str,
) -> dict[str, Any]:

    return api_request(
        "POST",
        MESSAGE_ENDPOINT,
        {
            "conversation_id": conversation_id,
            "message": message,
            "channel": "web",
        },
    )

def assistant_requests_booking_slot(message: str) -> bool:
    text = message.lower()

    return (
        ("date" in text and "time" in text)
        or "preferred slot" in text
        or "schedule the call" in text
        or "when would you like" in text
    )

# --------------------------------------------------
# Source display
# --------------------------------------------------

def display_sources(sources: list[dict[str, Any]]) -> None:

    if not sources:
        return

    with st.expander("Sources used"):

        for source in sources:

            title = source.get(
                "document_title",
                "InZone source",
            )

            url = source.get("source_url")

            if url:
                st.markdown(f"**[{title}]({url})**")
            else:
                st.markdown(f"**{title}**")


# --------------------------------------------------
# Load conversation from URL
# --------------------------------------------------

conversation_id = st.session_state.conversation_id

if conversation_id:

    if (
        st.session_state.loaded_conversation_id
        != conversation_id
    ):

        try:
            UUID(str(conversation_id))
            load_conversation(str(conversation_id))

        except ValueError:
            st.error("Invalid conversation ID.")
            st.session_state.conversation_id = None
            st.session_state.messages = []

        except httpx.HTTPStatusError as exc:

            if exc.response.status_code == 404:
                st.error("Conversation not found or unavailable.")
            else:
                st.error(
                    f"Unable to load conversation: "
                    f"HTTP {exc.response.status_code}"
                )

            st.session_state.conversation_id = None
            st.session_state.messages = []

        except httpx.RequestError:
            st.error("Unable to connect to the backend API.")


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("💼 InZone Business Setup Assistant")

st.caption(
    "Your AI assistant for understanding business "
    "setup options and services in the UAE."
)

st.divider()

st.markdown(
    """
    Welcome! I can help you explore:

    - Dubai mainland company formation
    - Free zone business setup
    - Business activities and licensing
    - Company formation requirements
    - InZone business setup services

    Ask me anything to get started.
    """
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("InZone Assistant")
    st.caption("Dubai Business Setup")

    st.divider()

    st.markdown("**How I can help**")

    st.markdown(
        """
        - Understand setup options
        - Explore licensing requirements
        - Learn about company formation
        - Connect with the InZone team
        """
    )

    st.divider()

    if st.button(
        "➕ New conversation",
        use_container_width=True,
    ):

        st.session_state.conversation_id = None
        st.session_state.loaded_conversation_id = None
        st.session_state.messages = []
        st.session_state.conversation_state = None
        st.session_state.customer_id = None
        st.session_state.lead_id = None

        if "conversation_id" in st.query_params:
            del st.query_params["conversation_id"]

        st.rerun()

    if st.session_state.conversation_id:

        st.caption("Current conversation")

        st.code(
            str(st.session_state.conversation_id),
            language=None,
        )

    state = st.session_state.conversation_state

    if state:

        st.divider()
        st.markdown("**Qualification progress**")

        percentage = state.get(
            "completion_percentage",
            0,
        )

        st.progress(
            int(percentage),
            text=f"{percentage:.0f}% completed",
        )

        st.caption(
            f"Stage: {state.get('current_stage', 'initial')}"
        )

        for topic in state.get("missing_topics", []):
            st.caption(f"Pending: {topic.replace('_', ' ').title()}")

    st.divider()

    st.caption(
        "Knowledge is currently limited to indexed "
        "InZone website content."
    )


# --------------------------------------------------
# Display conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":
            display_sources(message.get("sources", []))


# --------------------------------------------------
# Customer input
# --------------------------------------------------

question = st.chat_input(
    "Ask about setting up a business in Dubai..."
)


if question:

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Finding relevant InZone information..."):

            try:

                conversation_id = st.session_state.conversation_id

                # Create a conversation if one doesn't exist.
                if not conversation_id:
                    conversation_id = create_conversation()

                # Process through ConversationService.
                result = send_message(
                    conversation_id=conversation_id,
                    message=question,
                )

                customer_message = result["customer_message"]
                assistant_message = result["assistant_message"]

                answer = assistant_message["content"]

                sources = (
                    assistant_message.get("message_metadata") or {}
                ).get(
                    "sources",
                    [],
                )

                # Use the actual persisted messages returned by API.
                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": customer_message["content"],
                    }
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

                st.session_state.conversation_state = result["state"]
                st.session_state.booking_calendar_visible = (
                    assistant_requests_booking_slot(answer)
                )
                st.markdown(answer)
                display_sources(sources)

            except httpx.HTTPStatusError as exc:

                st.error(
                    f"API returned HTTP {exc.response.status_code}. "
                    f"Details: {exc.response.text}"
                )

            except httpx.RequestError:

                st.error(
                    "Unable to connect to the AI assistant. "
                    "Make sure FastAPI is running."
                )

            except Exception as exc:

                st.error(f"Unexpected error: {exc}")
# --------------------------------------------------
# Calendar-based preferred meeting slot
# --------------------------------------------------

if st.session_state.booking_calendar_visible:

    st.divider()
    st.subheader("Choose your preferred consultation slot")

    dubai_tz = ZoneInfo("Asia/Dubai")
    today = datetime.now(dubai_tz).date()
    last_date = today + timedelta(days=9)

    time_slots = []

    for minutes in range(9 * 60, 21 * 60 + 1, 30):
        hour = minutes // 60
        minute = minutes % 60

        slot = time(hour, minute)
        time_slots.append(slot.strftime("%I:%M %p"))

    with st.form("consultation_booking_form"):
        selected_method = st.selectbox(
            "Preferred consultation method",
            options=["google_meet", "phone"],
            format_func=lambda value: (
                "Google Meet" if value == "google_meet" else "Phone Call"
            ),
        )

        selected_date = st.date_input(
            "Select preferred date",
            value=today,
            min_value=today,
            max_value=last_date,
            format="DD/MM/YYYY",
        )

        selected_time = st.selectbox(
            "Select preferred time (Dubai time)",
            time_slots,
        )

        submitted = st.form_submit_button(
            "Confirm preferred slot",
            use_container_width=True,
        )

        if submitted:
            parsed_time = datetime.strptime(
                selected_time,
                "%I:%M %p",
            ).time()

            preferred_datetime = datetime.combine(
                selected_date,
                parsed_time,
            ).replace(tzinfo=dubai_tz)

            customer_id = st.session_state.get("customer_id")
            lead_id = st.session_state.get("lead_id")

            if not customer_id:
                st.warning(
                    "Please share your name and phone number or email "
                    "in the chat before submitting your consultation request."
                )
                st.stop()

            payload = {
                "customer_id": customer_id,
                "lead_id": lead_id,
                "conversation_id": st.session_state.conversation_id,
                "meeting_method": selected_method,
                "preferred_datetime": preferred_datetime.isoformat(),
                "timezone": "Asia/Dubai",
                "duration_minutes": 30,
                "customer_notes": "Preferred consultation slot selected through the calendar.",
            }

            with st.spinner("Submitting your consultation request..."):
                try:
                    result = api_request(
                        "POST",
                        f"{API_URL}/api/v1/meetings",
                        payload,
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": (
                            f"Your consultation request has been submitted. "
                            f"Preferred slot: "
                            f"{preferred_datetime.strftime('%d %B %Y at %I:%M %p')} "
                            f"(Dubai time)."
                        ),
                    })

                    st.session_state.booking_calendar_visible = False
                    st.rerun()

                except httpx.HTTPStatusError as exc:
                    st.error(
                        f"Booking API error: HTTP {exc.response.status_code}"
                    )
                    st.code(exc.response.text)

                except httpx.RequestError:
                    st.error("Unable to connect to the booking service.")