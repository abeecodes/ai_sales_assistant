import pytest

from sales_assistant.modules.conversation.handoff_intent_detector import (
    is_explicit_handoff_request,
    normalize_message,
)


@pytest.mark.parametrize(
    "message",
    [
        "I want to talk to a human.",
        "I want to speak to an agent.",
        "I want to talk to a salesperson.",
        "I want to speak to sales.",
        "Connect me to your team.",
        "Please connect me with an agent.",
        "Can someone call me?",
        "Can your team contact me?",
        "I need a real person.",
        "I need an agent.",
        "I would like to speak to someone.",
        "I'd like to talk to a representative.",
        "Transfer me to an agent.",
        "Put me through to sales.",
        "Get me in touch with your team.",
        "Human please.",
        "Sales representative please.",
    ],
)
def test_detects_explicit_handoff_requests(message):
    assert is_explicit_handoff_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "Hello",
        "I want to start a business in Dubai.",
        "What are your business setup services?",
        "How much does a free zone licence cost?",
        "What does your sales team do?",
        "Can you explain the difference between mainland and free zone?",
        "I am exploring business opportunities.",
        "Do you have a sales team?",
    ],
)
def test_does_not_detect_normal_messages(message):
    assert is_explicit_handoff_request(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "I don't want to talk to an agent.",
        "I do not want to speak to a human.",
        "I dont need an agent.",
        "No agent needed.",
        "I'm not interested in a meeting.",
    ],
)
def test_does_not_detect_negated_handoff_requests(message):
    assert is_explicit_handoff_request(message) is False


def test_normalize_message():
    assert normalize_message("  HELLO   TEAM  ") == "hello team"
