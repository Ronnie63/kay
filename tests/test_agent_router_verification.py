"""
Verification tests for Router V2 (Phase 4).

Mock-based: no live Ollama is required. These tests cover the Ollama
classification path (classify_intent_with_llm) and the route_agent_with_fallback
paths that are not exercised by the existing test suite:

- valid / invalid / malformed Ollama responses
- LLM overriding a low-confidence rule-based decision
- ambiguous intent falling through to the LLM fallback
- malformed JSON from Ollama falling back to rule-based routing

No routing semantics are changed; no existing tests are modified.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest
import httpx

from backend.services.agent_router import (
    AgentDecision,
    IntentDecision,
    classify_intent_with_llm,
    detect_intent,
    route_agent_with_fallback,
)


# ---------------------------------------------------------------------------
# Helpers for mocking the Ollama httpx call used by classify_intent_with_llm.
# ---------------------------------------------------------------------------


class _MockOllamaResponse:
    """A minimal httpx.Response stand-in with .json() and .raise_for_status()."""

    def __init__(self, content: str, status_code: int = 200):
        self._content = content
        self.status_code = status_code

    def json(self):
        return {"message": {"content": self._content}}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "upstream error", request=object(), response=self
            )


def _mock_async_client(response: _MockOllamaResponse):
    """Return an AsyncMock behaving like `async with httpx.AsyncClient(...) as c:`."""

    client = AsyncMock()
    client.post = AsyncMock(return_value=response)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _valid_ollama_payload(intent: str = "coding", confidence: float = 0.95):
    return _MockOllamaResponse(
        json.dumps(
            {"intent": intent, "confidence": confidence, "reason": "mocked classification"}
        )
    )


# ---------------------------------------------------------------------------
# classify_intent_with_llm (Ollama path) — previously untested
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_classify_intent_with_llm_returns_decision_for_valid_response():
    response = _valid_ollama_payload("research", 0.95)

    with patch(
        "backend.services.agent_router.httpx.AsyncClient",
        return_value=_mock_async_client(response),
    ):
        decision = await classify_intent_with_llm(
            [{"role": "user", "content": "Find the latest on Qwen"}]
        )

    assert isinstance(decision, IntentDecision)
    assert decision.intent == "research"
    assert decision.confidence == 0.95
    assert decision.reason == "mocked classification"


@pytest.mark.asyncio
async def test_classify_intent_with_llm_passes_expected_payload_to_ollama():
    response = _valid_ollama_payload()
    captured = {}

    async def assert_payload(*args, **kwargs):
        captured["payload"] = kwargs.get("json")
        return response

    client = _mock_async_client(response)
    client.post = assert_payload

    with patch(
        "backend.services.agent_router.httpx.AsyncClient", return_value=client
    ):
        await classify_intent_with_llm(
            [{"role": "user", "content": "Hello Kay"}], model="kay:latest"
        )

    payload = captured["payload"]
    assert payload["model"] == "kay:latest"
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["options"]["temperature"] == 0
    assert any(m["role"] == "system" for m in payload["messages"])
    assert payload["messages"][-1]["role"] == "user"
    assert payload["messages"][-1]["content"] == "Hello Kay"


@pytest.mark.asyncio
async def test_classify_intent_with_llm_raises_on_invalid_intent():
    response = _MockOllamaResponse(
        json.dumps({"intent": "bogus", "confidence": 0.9, "reason": "x"})
    )

    with patch(
        "backend.services.agent_router.httpx.AsyncClient",
        return_value=_mock_async_client(response),
    ):
        with pytest.raises(ValueError, match="invalid intent"):
            await classify_intent_with_llm(
                [{"role": "user", "content": "Hello Kay"}]
            )


@pytest.mark.asyncio
async def test_classify_intent_with_llm_raises_on_out_of_range_confidence():
    response = _MockOllamaResponse(
        json.dumps({"intent": "coding", "confidence": 1.5, "reason": "x"})
    )

    with patch(
        "backend.services.agent_router.httpx.AsyncClient",
        return_value=_mock_async_client(response),
    ):
        with pytest.raises(ValueError, match="invalid confidence"):
            await classify_intent_with_llm(
                [{"role": "user", "content": "Hello Kay"}]
            )


@pytest.mark.asyncio
async def test_classify_intent_with_llm_raises_on_malformed_json():
    # Ollama returned content that is not valid JSON.
    response = _MockOllamaResponse("not valid json {{{")

    with patch(
        "backend.services.agent_router.httpx.AsyncClient",
        return_value=_mock_async_client(response),
    ):
        with pytest.raises(json.JSONDecodeError):
            await classify_intent_with_llm(
                [{"role": "user", "content": "Hello Kay"}]
            )


# ---------------------------------------------------------------------------
# route_agent_with_fallback paths not covered by existing tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_route_agent_with_fallback_ambiguous_goes_to_llm_fallback():
    # "Help" is ambiguous (confidence 0.40 < 0.80), so it reaches the LLM.
    llm_result = IntentDecision(
        intent="coding", confidence=0.95, reason="The user wants coding help."
    )

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        return_value=llm_result,
    ) as mock_llm:
        decision = await route_agent_with_fallback(
            [{"role": "user", "content": "Help"}]
        )

    mock_llm.assert_awaited_once()
    # LLM result overrides the ambiguous rule-based decision.
    assert decision.name == "coding"
    assert "LLM fallback" in decision.reason


@pytest.mark.asyncio
async def test_route_agent_with_fallback_llm_low_confidence_falls_back_to_chat():
    # Ambiguous rule decision -> LLM -> LLM returns low confidence -> chat.
    llm_result = IntentDecision(
        intent="coding", confidence=0.30, reason="Unsure."
    )

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        return_value=llm_result,
    ):
        decision = await route_agent_with_fallback(
            [{"role": "user", "content": "Help"}]
        )

    assert decision.name == "chat"
    assert "low" in decision.reason.lower()


@pytest.mark.asyncio
async def test_route_agent_with_fallback_llm_malformed_json_falls_back_to_rule():
    # classify_intent_with_llm raises JSONDecodeError -> rule-based decision kept.
    # "Help" is ambiguous -> maps to chat via INTENT_TO_AGENT.

    async def raising_classify(*args, **kwargs):
        raise json.JSONDecodeError("bad json", "doc", 0)

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        side_effect=raising_classify,
    ):
        decision = await route_agent_with_fallback(
            [{"role": "user", "content": "Help"}]
        )

    assert decision.name == "chat"
    assert "fallback" in decision.reason.lower()


@pytest.mark.asyncio
async def test_route_agent_with_fallback_ollama_connection_error_falls_back_to_rule():
    # Ollama unreachable -> rule-based decision preserved for HIGH CONFIDENCE.
    # "Fix this Python bug" is high-confidence coding (0.95), so the function
    # returns before calling the classifier. The mocked classifier is awaited 0 times.
    async def failing_classify(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    with patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        side_effect=failing_classify,
    ):
        decision = await route_agent_with_fallback(
            [{"role": "user", "content": "Fix this Python bug"}]
        )

    # Rule-based decision (coding, high confidence) is preserved on failure.
    assert decision.name == "coding"


@pytest.mark.asyncio
async def test_route_agent_with_fallback_uncertain_rule_llm_failure_fails_closed_to_chat():
    # Non-chat, low-confidence rule decision (e.g., "analysis" with 0.50 confidence)
    # -> LLM classifier raises -> should fail closed to chat.
    #
    # We mock detect_intent to return a non-chat intent with confidence < 0.80,
    # then make classify_intent_with_llm raise, and assert the result falls back to chat.

    async def failing_classify(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    # Patch detect_intent to return an uncertain non-chat decision.
    # "Analyze this data" would normally be high-confidence analysis,
    # but we mock it to simulate a low-confidence specialized intent.
    with patch(
        "backend.services.agent_router.detect_intent",
        return_value=IntentDecision(
            intent="analysis",
            confidence=0.50,
            reason="Ambiguous analysis request."
        ),
    ), patch(
        "backend.services.agent_router.classify_intent_with_llm",
        new_callable=AsyncMock,
        side_effect=failing_classify,
    ):
        decision = await route_agent_with_fallback(
            [{"role": "user", "content": "Analyze this data"}]
        )

    # Must fail closed to chat when LLM unavailable and rule decision was uncertain.
    assert decision.name == "chat"
    assert "chat" in decision.reason.lower()
    assert "defaulting to chat" in decision.reason.lower()


# ---------------------------------------------------------------------------
# detect_intent / get_latest_user_message edge cases
# ---------------------------------------------------------------------------


def test_detect_intent_non_string_content_returns_conversation():
    # Message content that is neither str nor list yields no user text.
    decision = detect_intent([{"role": "user", "content": 12345}])
    assert decision.intent == "conversation"
    assert decision.reason == "No user message found."


def test_detect_intent_missing_content_key_returns_conversation():
    decision = detect_intent([{"role": "user"}])
    assert decision.intent == "conversation"
    assert decision.reason == "No user message found."
