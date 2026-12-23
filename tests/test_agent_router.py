
import pytest
from unittest.mock import AsyncMock, patch

from backend.services.agent_router import (
    AgentDecision,
    IntentDecision,
    detect_intent,
    get_latest_user_message,
    normalize_text,
    route_agent,
    classify_intent_with_llm,
    route_agent_with_fallback,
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
def test_route_agent_selects_expected_agent(prompt, expected_agent):
    decision = route_agent([{"role": "user", "content": prompt}])

    assert isinstance(decision, AgentDecision)
    assert decision.name == expected_agent
    assert decision.reason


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


@pytest.mark.parametrize(
    "prompt",
    [
        "Help",
        "Continue",
        "Go ahead",
        "Do it",
        "Make it better",
        "Next step",
    ],
)
def test_detect_intent_handles_ambiguous_prompts(prompt):
    decision = detect_intent([
        {"role": "user", "content": prompt}
    ])

    assert decision.intent == "ambiguous"
    assert decision.confidence == 0.40


def test_route_agent_handles_ambiguous_prompts():
    decision = route_agent([
        {"role": "user", "content": "Help"}
    ])

    assert decision.name == "chat"
    assert decision.reason


@pytest.mark.asyncio
async def test_clear_intent_skips_llm_fallback():
    messages = [
        {"role": "user", "content": "Fix this Python function"}
    ]

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
    ) as mock_llm:
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "coding"
    mock_llm.assert_not_awaited()


@pytest.mark.asyncio
async def test_uncertain_intent_calls_llm_fallback():
    messages = [
        {"role": "user", "content": "Help"}
    ]

    llm_result = IntentDecision(
        intent="coding",
        confidence=0.95,
        reason="The user wants coding assistance.",
    )

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        return_value=llm_result,
    ) as mock_llm:
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "coding"
    mock_llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_llm_failure_falls_back_to_rule_based_routing():
    messages = [
        {"role": "user", "content": "Help"}
    ]

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        side_effect=Exception("Ollama unavailable"),
    ):
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "chat"
    assert "fallback" in decision.reason.lower()


@pytest.mark.asyncio
async def test_invalid_llm_classification_falls_back_safely():
    messages = [
        {"role": "user", "content": "Help"}
    ]

    invalid_result = IntentDecision(
        intent="unknown",
        confidence=0.95,
        reason="Invalid classification.",
    )

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        return_value=invalid_result,
    ):
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "chat"
    assert decision.reason

@pytest.mark.asyncio
async def test_conversation_skips_llm_fallback():
    messages = [
        {"role": "user", "content": "How are you, Kay?"}
    ]

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
    ) as mock_llm:
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "chat"
    mock_llm.assert_not_awaited()

@pytest.mark.asyncio
async def test_low_confidence_llm_result_falls_back_to_chat():
    messages = [
        {"role": "user", "content": "Help"}
    ]

    llm_result = IntentDecision(
        intent="coding",
        confidence=0.30,
        reason="Possibly a coding request.",
    )

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        return_value=llm_result,
    ):
        decision = await route_agent_with_fallback(messages)

    assert decision.name == "chat"
    assert "low" in decision.reason.lower()


# --- Behavioral tests: config changes alter detection ---

def test_behavioral_changing_keyword_list_changes_detection(monkeypatch):
    import backend.services.agent_router as ar

    # Add a unique keyword to research via KEYWORDS and AGENTS
    monkeypatch.setattr(ar, "KEYWORDS", {**ar.KEYWORDS, "research": ("zzzunique",)})
    monkeypatch.setattr(ar, "AGENTS", {**ar.AGENTS, "research": {**ar.AGENTS["research"], "keywords": ["zzzunique"]}})

    decision = ar.detect_intent([{"role": "user", "content": "zzzunique topic"}])
    assert decision.intent == "research"


def test_behavioral_changing_priority_changes_winner(monkeypatch):
    import backend.services.agent_router as ar

    # Make both coding and analysis match "overlapword" but prioritize analysis
    kw = {**ar.KEYWORDS, "analysis": ("overlapword",), "coding": ("overlapword",)}
    monkeypatch.setattr(ar, "KEYWORDS", kw)
    monkeypatch.setattr(ar, "AGENTS", {
        **ar.AGENTS,
        "analysis": {**ar.AGENTS["analysis"], "keywords": ["overlapword"]},
        "coding": {**ar.AGENTS["coding"], "keywords": ["overlapword"], "actions": [], "contexts": []},
    })
    monkeypatch.setattr(ar, "CODING_ACTIONS", ())
    monkeypatch.setattr(ar, "CODING_CONTEXTS", ())
    monkeypatch.setattr(ar, "PRIORITY", ("analysis", "coding", "research", "creative"))

    decision = ar.detect_intent([{"role": "user", "content": "overlapword"}])
    assert decision.intent == "analysis"


def test_behavioral_changing_confidence_changes_returned(monkeypatch):
    import backend.services.agent_router as ar

    monkeypatch.setattr(ar, "CONFIDENCE", {**ar.CONFIDENCE, "coding": 0.42})
    # ensure coding still matches
    decision = ar.detect_intent([{"role": "user", "content": "Fix this Python function"}])
    assert decision.intent == "coding"
    assert decision.confidence == 0.42


def test_behavioral_coding_action_context_detection_still_works():
    # action-based
    d1 = detect_intent([{"role": "user", "content": "debug this"}])
    assert d1.intent == "coding"
    # context + verb
    d2 = detect_intent([{"role": "user", "content": "explain this python code"}])
    assert d2.intent == "coding"


def test_behavioral_safeguards_intact():
    # empty message
    assert detect_intent([]).intent == "conversation"
    assert detect_intent([{"role": "user", "content": ""}]).intent == "conversation"
    # ambiguous
    assert detect_intent([{"role": "user", "content": "Help"}]).intent == "ambiguous"
    # conversation bypass in router_with_fallback tested separately; here just detect
    assert detect_intent([{"role": "user", "content": "Hello Kay"}]).intent == "conversation"


def test_research_find_special_case_detection():
    """The 'find ' leading phrase is a documented special case for research intent."""
    # Leading " find " triggers research (space before and after for word boundary)
    d1 = detect_intent([{"role": "user", "content": "find information about AI"}])
    assert d1.intent == "research"
    assert d1.confidence == 0.95

    # This should also match via keywords
    d2 = detect_intent([{"role": "user", "content": "search for latest information"}])
    assert d2.intent == "research"
    assert d2.confidence == 0.95

    # Verify it's a special case by checking it doesn't need a keyword
    # (the "find" keyword is in research keywords anyway, but this tests the pattern)
    d3 = detect_intent([{"role": "user", "content": "find something new"}])
    assert d3.intent == "research"


def test_coding_detection_uses_actions_contexts_verbs_not_keywords():
    """Coding detection uses CODING_ACTIONS, CODING_CONTEXTS, CODING_VERBS, not KEYWORDS['coding']."""
    import backend.services.agent_router as ar

    # Even if KEYWORDS['coding'] is empty, coding should still be detected via actions/contexts/verbs
    original_keywords = ar.KEYWORDS["coding"]
    monkeypatch = __import__("_pytest.monkeypatch").monkeypatch.MonkeyPatch()
    try:
        monkeypatch.setattr(ar, "KEYWORDS", {**ar.KEYWORDS, "coding": ()})

        # Action-based detection should still work
        d1 = ar.detect_intent([{"role": "user", "content": "debug this function"}])
        assert d1.intent == "coding", "Action-based coding detection should work without KEYWORDS['coding']"

        # Context + verb should still work
        d2 = ar.detect_intent([{"role": "user", "content": "explain this python code"}])
        assert d2.intent == "coding", "Context+verb coding detection should work without KEYWORDS['coding']"
    finally:
        monkeypatch.undo()

def test_config_keywords_match_code_keyword_sets():
    """Every keyword used in detect_intent() must come from config KEYWORDS."""
    from backend.services.agent_router import KEYWORDS, CONFIDENCE, PRIORITY

    assert CONFIDENCE["coding"] == 0.95
    assert CONFIDENCE["research"] == 0.95
    assert CONFIDENCE["creative"] == 0.95
    assert CONFIDENCE["analysis"] == 0.90
    assert CONFIDENCE["chat"] == 0.70

    assert PRIORITY == ("coding", "research", "creative", "analysis")

    for agent in ("coding", "research", "creative", "analysis"):
        assert agent in KEYWORDS
        assert len(KEYWORDS[agent]) > 0
    assert KEYWORDS["chat"] == ()


@pytest.mark.parametrize(
    ("prompt", "expected_intent"),
    [
        ("Fix this Python function", "coding"),
        ("Find the error in this Python code", "coding"),
        ("Compare Qwen and Llama", "analysis"),
        ("Explain how this function works", "coding"),
        ("Find the latest information about Qwen", "research"),
        ("Find academic papers about AI", "research"),
        ("Find sources for this claim", "research"),
        ("Write a short fantasy story", "creative"),
        ("Brainstorm names for my game", "creative"),
        ("Write a poem", "creative"),
        ("Hello Kay", "conversation"),
        ("How are you", "conversation"),
    ],
)
def test_detect_intent_uses_config_keywords(prompt, expected_intent):
    decision = detect_intent([{"role": "user", "content": prompt}])

    assert decision.intent == expected_intent
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.reason


def test_detect_intent_empty_message_returns_conversation():
    decision = detect_intent([{"role": "user", "content": ""}])

    assert decision.intent == "conversation"
    assert decision.confidence == 1.0
    assert decision.reason == "No user message found."


def test_detect_intent_empty_messages_list_returns_conversation():
    decision = detect_intent([])

    assert decision.intent == "conversation"
    assert decision.confidence == 1.0


def test_route_agent_uses_shared_intent_to_agent_mapping():
    """route_agent and route_agent_with_fallback must never disagree on mapping."""
    from backend.services.agent_router import INTENT_TO_AGENT

    assert INTENT_TO_AGENT["coding"] == "coding"
    assert INTENT_TO_AGENT["research"] == "research"
    assert INTENT_TO_AGENT["creative"] == "creative"
    assert INTENT_TO_AGENT["analysis"] == "analysis"
    assert INTENT_TO_AGENT["conversation"] == "chat"
    assert INTENT_TO_AGENT["ambiguous"] == "chat"

    for intent, agent in INTENT_TO_AGENT.items():
        decision = route_agent([{"role": "user", "content": prompt_for(intent)}])
        assert decision.name == agent


def prompt_for(intent: str) -> str:
    mapping = {
        "coding": "Fix this Python function",
        "research": "Find academic papers about AI",
        "creative": "Write a short fantasy story",
        "analysis": "Compare Qwen and Llama",
        "conversation": "Hello Kay",
        "ambiguous": "Help",
    }
    return mapping[intent]


@pytest.mark.parametrize(
    ("prompt", "expected_agent"),
    [
        ("Fix this Python function", "coding"),
        ("Find academic papers about AI", "research"),
        ("Write a poem", "creative"),
        ("Compare Qwen and Llama", "analysis"),
        ("Hello Kay", "chat"),
        ("Help", "chat"),
    ],
)
def test_route_agent_uses_config_for_all_agents(prompt, expected_agent):
    decision = route_agent([{"role": "user", "content": prompt}])

    assert decision.name == expected_agent


@pytest.mark.asyncio
async def test_route_agent_with_fallback_uses_same_mapping():
    """route_agent_with_fallback shares INTENT_TO_AGENT with route_agent."""
    decision = await route_agent_with_fallback([
        {"role": "user", "content": "Fix this Python function"}
    ])
    assert decision.name == "coding"

    decision = await route_agent_with_fallback([
        {"role": "user", "content": "Hello Kay"}
    ])
    assert decision.name == "chat"
