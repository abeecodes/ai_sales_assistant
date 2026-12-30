
from __future__ import annotations

import os
from typing import Any
from uuid import UUID

import httpx
import streamlit as st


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
    st.session_state.customer_id = result.get("customer_id")
    st.session_state.lead_id = result.get("lead_id")
    messages = []

    for item in result.get("messages", []):

        role = item["role"]

        if role == "customer":
            role = "user"

        if role not in {"user", "assistant"}:
            continue

        metadata = item.get("message_metadata") or {}

        messages.append(
            {
                "role": role,
                "content": item["content"],
                "sources": metadata.get(
                    "sources",
                    metadata.get("retrieval_sources", []),
                ),
            }
        )

    st.session_state.messages = messages
    st.session_state.conversation_state = result
    state = result["state"]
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
