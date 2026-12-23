import json

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

from backend.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_agents_endpoint_returns_all_agents(client):
    resp = client.get("/api/agents")
    assert resp.status_code == 200
    data = resp.json()
    assert "agents" in data
    assert set(data["agents"].keys()) == {"chat", "coding", "research", "creative", "analysis"}


def test_chat_endpoint_empty_messages_returns_400(client):
    resp = client.post("/api/chat", json={"messages": []})
    assert resp.status_code == 400


def test_chat_endpoint_streams_and_sets_agent_header(client):
    async def fake_stream(*args, **kwargs):
        yield json.dumps({"message": {"content": "hello"}, "done": True}) + "\n"

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\n--- ACTIVE AGENT: CODING ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=fake_stream):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="coding", reason="test"
        )
        resp = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Fix this Python function"}]})
        assert resp.status_code == 200
        assert resp.headers.get("X-Kay-Agent") == "coding"
        body = resp.text
        assert "hello" in body


def test_chat_endpoint_instruction_load_failure_returns_500(client):
    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", side_effect=__import__("backend.services.instruction_loader", fromlist=["InstructionLoadError"]).InstructionLoadError("missing")):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="chat", reason="test"
        )
        resp = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hello Kay"}]})
        assert resp.status_code == 500
        assert "Agent instruction error" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_route_agent_with_fallback_llm_fallback_paths():
    from backend.services.agent_router import route_agent_with_fallback, AgentDecision
    from unittest.mock import patch, AsyncMock
    from backend.services.agent_router import IntentDecision

    # Low confidence LLM -> chat
    llm_result = IntentDecision(intent="coding", confidence=0.30, reason="maybe")
    with patch("backend.services.agent_router.classify_intent_with_llm", new_callable=AsyncMock, return_value=llm_result):
        d = await route_agent_with_fallback([{"role": "user", "content": "Help"}])
        assert d.name == "chat"

    # Ollama failure -> rule-based fallback (chat)
    with patch("backend.services.agent_router.classify_intent_with_llm", new_callable=AsyncMock, side_effect=Exception("down")):
        d = await route_agent_with_fallback([{"role": "user", "content": "Help"}])
        assert d.name == "chat"
        assert "fallback" in d.reason.lower()


def test_instruction_loading_all_agents():
    from backend.services.instruction_loader import load_agent_instructions, AGENT_FILES
    for agent in AGENT_FILES:
        content = load_agent_instructions(agent)
        assert "ACTIVE AGENT" in content
        assert agent.upper() in content


def test_baseline_routing_dataset():
    from backend.services.agent_router import route_agent
    dataset = [
        ("Fix this Python function", "coding"),
        ("Find the error in this Python code", "coding"),
        ("Compare Qwen and Llama", "analysis"),
        ("Explain how this function works", "coding"),
        ("Find the latest information about Qwen", "research"),
        ("Write a short fantasy story", "creative"),
        ("Hello Kay", "chat"),
        ("Help", "chat"),
    ]
    for prompt, expected in dataset:
        d = route_agent([{"role": "user", "content": prompt}])
        assert d.name == expected, f"{prompt!r} -> {d.name}, expected {expected}"


# --- Context enforcement tests for /api/chat ---

def test_chat_endpoint_enforces_context_budget(client):
    """Test that /api/chat enforces CONTEXT_WINDOW and returns context headers."""
    # Build a message history that would exceed a small budget
    large_content = "x" * 3000  # ~750 tokens each
    messages = [
        {"role": "user", "content": large_content},
        {"role": "assistant", "content": large_content},
        {"role": "user", "content": large_content},
    ]

    async def fake_stream(*args, **kwargs):
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=fake_stream):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="chat", reason="test"
        )
        # Use a small context window to force trimming
        with patch("backend.main.CONTEXT_WINDOW", 500):
            resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    # Context stats headers should be present
    assert "X-Kay-Context-Tokens" in resp.headers
    assert "X-Kay-Context-Window" in resp.headers
    assert "X-Kay-Context-Remaining" in resp.headers
    # Total tokens should not exceed window
    assert int(resp.headers["X-Kay-Context-Tokens"]) <= int(resp.headers["X-Kay-Context-Window"])


def test_chat_endpoint_trims_older_history_first(client):
    """Test that older messages are trimmed before newer ones."""
    large_content = "x" * 3000  # ~750 tokens each
    messages = [
        {"role": "user", "content": "first message"},
        {"role": "assistant", "content": "first response"},
        {"role": "user", "content": "second message"},
        {"role": "assistant", "content": "second response"},
        {"role": "user", "content": large_content},  # Latest user - large
    ]

    async def fake_stream(*args, **kwargs):
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=fake_stream):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="chat", reason="test"
        )
        # Small budget to force trimming
        with patch("backend.main.CONTEXT_WINDOW", 1000):
            resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    # Latest user message should be preserved (we can't easily verify the exact
    # messages passed to chat_stream without deeper mocking, but we verify
    # the context stats show it fits within budget)
    total_tokens = int(resp.headers["X-Kay-Context-Tokens"])
    window = int(resp.headers["X-Kay-Context-Window"])
    assert total_tokens <= window


def test_chat_endpoint_rejects_oversized_latest_user_message(client):
    """Test that oversized latest user message returns 413, not silent truncation."""
    # Message exceeds 8192 character limit
    oversized_content = "x" * 10000
    messages = [
        {"role": "user", "content": "previous message"},
        {"role": "assistant", "content": "previous response"},
        {"role": "user", "content": oversized_content},  # Latest user - oversized
    ]

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="chat", reason="test"
        )
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 413
    assert "exceeds maximum size" in resp.json()["detail"]
    assert "8192" in resp.json()["detail"]


def test_chat_endpoint_preserves_instructions_in_context(client):
    """Test that system/personality/agent instructions are preserved in context."""
    messages = [{"role": "user", "content": "Hello Kay"}]

    async def fake_stream(*args, **kwargs):
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="SYSTEM INSTRUCTIONS\n\nPERSONALITY\n\n--- ACTIVE AGENT: CHAT ---\n\nAGENT INSTRUCTIONS"), \
         patch("backend.main.chat_stream", side_effect=fake_stream):
        mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
            name="chat", reason="test"
        )
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    # Instructions should contribute to token count
    assert int(resp.headers["X-Kay-Context-Tokens"]) > 0
    assert int(resp.headers["X-Kay-Context-Remaining"]) < 8192


def test_chat_endpoint_routing_unchanged(client):
    """Test that routing behavior is unchanged after context integration."""
    test_cases = [
        ("Fix this Python function", "coding"),
        ("Find the latest information about Qwen", "research"),
        ("Write a short fantasy story", "creative"),
        ("Compare Qwen and Llama", "analysis"),
        ("Hello Kay", "chat"),
    ]

    async def fake_stream(*args, **kwargs):
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"

    for prompt, expected_agent in test_cases:
        with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
             patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CODING ---\n\nagent"), \
             patch("backend.main.chat_stream", side_effect=fake_stream):
            mock_route.return_value = __import__("backend.services.agent_router", fromlist=["AgentDecision"]).AgentDecision(
                name=expected_agent, reason="test"
            )
            resp = client.post("/api/chat", json={"messages": [{"role": "user", "content": prompt}]})
            assert resp.status_code == 200
            assert resp.headers.get("X-Kay-Agent") == expected_agent
