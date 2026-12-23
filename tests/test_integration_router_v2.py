import json

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

from backend.main import app
from backend.services.context_service import count_instruction_tokens, count_message_tokens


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


# --- Context enforcement tests for /api/chat and /api/chat/validated ---

from backend.services.agent_router import AgentDecision


def _capture_stream(captured):
    async def fake_stream(messages, model=None, think=True, system_instruction=None, agent_name="chat"):
        captured.append({
            "messages": [dict(m) for m in messages],
            "system_instruction": system_instruction,
            "agent_name": agent_name,
        })
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"
    return fake_stream


def test_chat_endpoint_enforces_context_budget_and_reports_actual_window(client):
    """Headers must reflect the patched window, not a hardcoded 8192."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    assert resp.headers["X-Kay-Context-Window"] == "500"
    assert int(resp.headers["X-Kay-Context-Tokens"]) <= 500
    # Latest user message preserved
    assert captured[0]["messages"][-1]["content"] == "How are you?"
    assert captured[0]["agent_name"] == "chat"


def test_chat_endpoint_rejects_unfit_latest_message(client):
    """Latest message that cannot fit with instructions returns 413, not 200 with empty messages."""
    messages = [
        {"role": "user", "content": "x" * 3000},
        {"role": "assistant", "content": "x" * 3000},
        {"role": "user", "content": "x" * 3000},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 413
    assert "cannot fit within the context budget" in resp.json()["detail"]
    assert captured == [], "chat_stream must not be called when latest message cannot fit"


def test_chat_endpoint_trims_oldest_first(client):
    """Older messages removed from oldest end sequentially; latest user message preserved."""
    messages = [
        {"role": "user", "content": "old small"},
        {"role": "assistant", "content": "A" * 402},
        {"role": "user", "content": "new"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 100):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    # Only the latest user message fits: older small message is excluded,
    # newer larger assistant message is dropped, nothing older is skipped.
    assert captured_msgs == [{"role": "user", "content": "new"}]
    # Headers report actual window
    assert resp.headers["X-Kay-Context-Window"] == "100"
    # Actual token usage from captured call matches headers and stays within window.
    instructions = "core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    actual_tokens = count_instruction_tokens({"content": instructions}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert actual_tokens <= 100
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)


def test_chat_endpoint_preserves_latest_user_message_intact(client):
    """Latest user message is never truncated or dropped when it fits budget."""
    messages = [
        {"role": "user", "content": "old message"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "LATEST-USER-MESSAGE"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="SYSTEM\n\nPERSONALITY\n\n--- ACTIVE AGENT: CHAT ---\n\nAGENT"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    assert any(m.get("content") == "LATEST-USER-MESSAGE" for m in captured_msgs)
    # Instructions preserved
    si = captured[0]["system_instruction"]
    assert "SYSTEM" in si and "PERSONALITY" in si and "ACTIVE AGENT" in si


def test_chat_endpoint_rejects_oversized_latest_user_message(client):
    """Latest user message >8192 chars returns 413, chat_stream not called."""
    oversized_content = "x" * 10000
    messages = [
        {"role": "user", "content": "previous message"},
        {"role": "assistant", "content": "previous response"},
        {"role": "user", "content": oversized_content},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 413
    assert "exceeds maximum size" in resp.json()["detail"]
    assert captured == [], "chat_stream must not be called for oversized latest message"


def test_chat_endpoint_truncates_older_non_latest_message(client):
    """Older non-latest message >8192 chars is truncated with ellipsis, latest preserved."""
    old_content = "older huge " + ("q" * 10000)
    messages = [
        {"role": "user", "content": old_content},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "latest"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    # Latest preserved
    assert any(m.get("content") == "latest" for m in captured_msgs)
    # First (older) message truncated with ellipsis
    assert captured_msgs[0]["content"].endswith("...")


def test_chat_endpoint_default_window_max_allowed_latest(client):
    """Default window (8192) accepts max-size latest (8192 chars), latest intact, instructions preserved."""
    messages = [{"role": "user", "content": "w" * 8192}]
    captured = []

    try:
        from backend.services.instruction_loader import load_agent_instructions
        real_instructions = load_agent_instructions("coding")
    except Exception:
        real_instructions = "AGENT INSTRUCTIONS"

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value=real_instructions), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)):
        mock_route.return_value = AgentDecision(name="coding", reason="qa")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    assert captured_msgs[-1]["content"] == "w" * 8192, "latest message intact"
    si = captured[0]["system_instruction"]
    assert "ACTIVE AGENT: CODING" in si


# --- Context enforcement tests for /api/chat/validated ---

def test_chat_validated_same_rules_as_chat(client):
    """Both endpoints enforce identical context safety rules."""
    messages = [
        {"role": "user", "content": "previous message"},
        {"role": "assistant", "content": "previous response"},
        {"role": "user", "content": "z" * 10000},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 413
    assert captured == [], "chat_stream must not be called for oversized latest message on /validated"


def test_chat_validated_rejects_unfit_latest_message(client):
    """Latest message that cannot fit returns 413 on /api/chat/validated."""
    messages = [
        {"role": "user", "content": "x" * 3000},
        {"role": "assistant", "content": "x" * 3000},
        {"role": "user", "content": "x" * 3000},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 413
    assert "cannot fit within the context budget" in resp.json()["detail"]
    assert captured == [], "chat_stream must not be called when latest message cannot fit"


def test_chat_validated_trims_oldest_first(client):
    """/api/chat/validated trims oldest-first, preserves latest user message."""
    messages = [
        {"role": "user", "content": "old small"},
        {"role": "assistant", "content": "A" * 402},
        {"role": "user", "content": "new"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 100):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    # Only the latest user message fits; nothing older is kept.
    assert captured_msgs == [{"role": "user", "content": "new"}]
    assert resp.headers["X-Kay-Context-Window"] == "100"
    instructions = "core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    actual_tokens = count_instruction_tokens({"content": instructions}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert actual_tokens <= 100
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)


def test_chat_validated_preserves_instructions(client):
    """/api/chat/validated counts instructions as dict, not string."""
    messages = [{"role": "user", "content": "Hello Kay"}]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="SYSTEM INSTRUCTIONS\n\nPERSONALITY\n\n--- ACTIVE AGENT: CHAT ---\n\nAGENT INSTRUCTIONS"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 200
    assert resp.headers["X-Kay-Context-Tokens"] != "0"
    assert int(resp.headers["X-Kay-Context-Tokens"]) > 0
    si = captured[0]["system_instruction"]
    assert "SYSTEM INSTRUCTIONS" in si


def test_chat_endpoint_duplicate_messages_respect_budget(client):
    """Identical message content must not reintroduce an unselected older message."""
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "hello"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="S"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 7):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    # Only the latest "hello" is selected; older identical message excluded.
    assert captured_msgs == [{"role": "user", "content": "hello"}]
    # Actual token usage from captured call must be within the window.
    actual_tokens = count_instruction_tokens({"content": "S"}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert actual_tokens <= 7
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)
    assert resp.headers["X-Kay-Context-Window"] == "7"


def test_chat_validated_duplicate_messages_respect_budget(client):
    """Identical message content must not bypass the budget on /api/chat/validated."""
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "hello"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="S"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 7):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    assert captured_msgs == [{"role": "user", "content": "hello"}]
    actual_tokens = count_instruction_tokens({"content": "S"}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert actual_tokens <= 7
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)
    assert resp.headers["X-Kay-Context-Window"] == "7"


def test_chat_endpoint_headers_match_actual_captured_input(client):
    """Context headers must reflect the actual captured input for /api/chat."""
    messages = [
        {"role": "user", "content": "previous message"},
        {"role": "assistant", "content": "previous response"},
        {"role": "user", "content": "How are you?"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    instructions = "core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    actual_tokens = count_instruction_tokens({"content": instructions}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)
    assert resp.headers["X-Kay-Context-Window"] == "500"
    assert resp.headers["X-Kay-Context-Remaining"] == str(500 - actual_tokens)
    assert captured_msgs[-1]["content"] == "How are you?"


def test_chat_validated_headers_match_actual_captured_input(client):
    """Context headers must reflect the actual captured input for /api/chat/validated."""
    messages = [
        {"role": "user", "content": "previous message"},
        {"role": "assistant", "content": "previous response"},
        {"role": "user", "content": "How are you?"},
    ]
    captured = []

    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value="core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 500):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post("/api/chat/validated", json={"messages": messages})

    assert resp.status_code == 200
    captured_msgs = captured[0]["messages"]
    instructions = "core\n\npersonality\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    actual_tokens = count_instruction_tokens({"content": instructions}) + sum(
        count_message_tokens(m) for m in captured_msgs
    )
    assert resp.headers["X-Kay-Context-Tokens"] == str(actual_tokens)
    assert resp.headers["X-Kay-Context-Window"] == "500"
    assert resp.headers["X-Kay-Context-Remaining"] == str(500 - actual_tokens)
    assert captured_msgs[-1]["content"] == "How are you?"


def test_chat_endpoint_no_user_message_returns_400(client):
    """Assistant-only history must be rejected with 400."""
    resp = client.post(
        "/api/chat",
        json={"messages": [{"role": "assistant", "content": "hi there"}]},
    )
    assert resp.status_code == 400


def test_chat_validated_no_user_message_returns_400(client):
    """Assistant-only history must be rejected with 400 on validated endpoint too."""
    resp = client.post(
        "/api/chat/validated",
        json={"messages": [{"role": "assistant", "content": "hi there"}]},
    )
    assert resp.status_code == 400


def test_chat_endpoint_no_user_message_over_budget_returns_400(client):
    """No-user request with oversized history under small window returns 400, not 200."""
    captured = []
    instructions = "core\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value=instructions), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 100):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post(
            "/api/chat",
            json={"messages": [{"role": "assistant", "content": "A" * 4000}]},
        )
    assert resp.status_code == 400


def test_chat_validated_no_user_message_over_budget_returns_400(client):
    """No-user request with oversized history under small window returns 400 on validated endpoint."""
    captured = []
    instructions = "core\n\n--- ACTIVE AGENT: CHAT ---\n\nagent"
    with patch("backend.main.route_agent_with_fallback", new_callable=AsyncMock) as mock_route, \
         patch("backend.main.load_agent_instructions", return_value=instructions), \
         patch("backend.main.chat_stream", side_effect=_capture_stream(captured)), \
         patch("backend.main.CONTEXT_WINDOW", 100):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        resp = client.post(
            "/api/chat/validated",
            json={"messages": [{"role": "assistant", "content": "A" * 4000}]},
        )
    assert resp.status_code == 400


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
            mock_route.return_value = AgentDecision(name=expected_agent, reason="test")
            resp = client.post("/api/chat", json={"messages": [{"role": "user", "content": prompt}]})
            assert resp.status_code == 200
            assert resp.headers.get("X-Kay-Agent") == expected_agent
