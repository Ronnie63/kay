
import pytest

from backend.services.agent_router import (
    AgentDecision,
    IntentDecision,
    detect_intent,
    get_latest_user_message,
    normalize_text,
    route_agent,
)


@pytest.mark.parametrize(
    ("prompt", "expected_agent"),
    [
        ("Fix this Python function", "coding"),
        ("Find the error in this Python code", "coding"),
        ("Compare Qwen and Llama", "analysis"),
        ("Explain how this function works", "coding"),
        ("Find the latest information about Qwen", "research"),
        ("Write a short fantasy story", "creative"),
        ("Hello Kay", "chat"),
    ],
)

@pytest.mark.parametrize(
    ("prompt", "expected_intent"),
    [
        ("Fix this Python function", "coding"),
        ("Find the error in this Python code", "coding"),
        ("Compare Qwen and Llama", "analysis"),
        ("Explain how this function works", "coding"),
        ("Find the latest information about Qwen", "research"),
        ("Find academic papers about AI", "research"),
        ("Write a fantasy story", "creative"),
        ("Brainstorm names for my game", "creative"),
        ("Hello Kay", "conversation"),
    ],
)
def test_detect_intent(prompt, expected_intent):
    decision = detect_intent([
        {"role": "user", "content": prompt}
    ])

    assert isinstance(decision, IntentDecision)
    assert decision.intent == expected_intent
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.reason

def test_route_agent_selects_expected_agent(prompt, expected_agent):
    decision = route_agent([{"role": "user", "content": prompt}])

    assert isinstance(decision, AgentDecision)
    assert decision.name == expected_agent
    assert decision.reason


def test_route_agent_uses_latest_user_message_only():
    messages = [
        {"role": "user", "content": "Write a poem"},
        {"role": "assistant", "content": "Sure."},
        {"role": "user", "content": "Fix this Python bug"},
    ]

    decision = route_agent(messages)

    assert decision.name == "coding"


def test_route_agent_ignores_assistant_messages():
    messages = [
        {"role": "assistant", "content": "Please research this topic."},
        {"role": "user", "content": "Hello there"},
    ]

    decision = route_agent(messages)

    assert decision.name == "chat"


def test_route_agent_handles_empty_messages():
    decision = route_agent([])

    assert decision == AgentDecision(
        name="chat",
        reason="No user message found.",
    )


def test_get_latest_user_message_supports_text_parts():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Explain"},
                {"type": "text", "text": "this code"},
            ],
        }
    ]

    assert get_latest_user_message(messages) == "Explain this code"


def test_normalize_text_lowercases_and_removes_punctuation():
    assert normalize_text("Fix THIS_code!") == " fix this code "
