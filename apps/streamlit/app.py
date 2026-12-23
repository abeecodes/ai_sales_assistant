
import os

import httpx
import streamlit as st


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv(
    "DUBAI_ASSISTANT_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

CHAT_ENDPOINT = f"{API_URL}/api/chat"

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


# --------------------------------------------------
# API communication
# --------------------------------------------------

def ask_assistant(question: str) -> dict:
    payload = {
        "query": question,
        "top_k": 5,
        "min_similarity": 0.0,
        "temperature": 0.2,
        "max_tokens": 1024,
    }

    with httpx.Client(timeout=120.0) as client:
        response = client.post(
            CHAT_ENDPOINT,
            json=payload,
        )

        response.raise_for_status()
        return response.json()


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

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Knowledge is currently limited to indexed InZone website content.")


# --------------------------------------------------
# Display previous messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = message.get("sources", [])

            if sources:
                with st.expander("Sources used"):
                    for source in sources:
                        title = (
                            source.get("document_title")
                            or "InZone source"
                        )

                        st.markdown(
                            f"**[{title}]({source['source_url']})**"
                        )


# --------------------------------------------------
# Customer input
# --------------------------------------------------

question = st.chat_input(
    "Ask about setting up a business in Dubai..."
)


if question:

    # Display customer question
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Finding relevant InZone information..."):

            try:
                result = ask_assistant(question)

                answer = result.get(
                    "answer",
                    "I couldn't generate a response.",
                )

                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander("Sources used"):
                        for source in sources:
                            title = (
                                source.get("document_title")
                                or "InZone source"
                            )

                            st.markdown(
                                f"**[{title}]({source['source_url']})**"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

            except httpx.HTTPStatusError as exc:

                error_message = (
                    f"API returned HTTP {exc.response.status_code}. "
                    "Please check the backend logs."
                )

                st.error(error_message)

            except httpx.RequestError:

                st.error(
                    "Unable to connect to the AI assistant. "
                    "Make sure the FastAPI backend is running."
                )

            except Exception as exc:

                st.error(f"Unexpected error: {exc}")
