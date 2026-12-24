"""Regression tests for Kay chat message validation and normalization.

Contract exercised for both ``/api/chat`` and ``/api/chat/validated``:
- Accepted messages have a valid role (system/user/assistant/tool) and string content.
- Shape errors return 422: non-object messages, missing/invalid role, or
  missing/null/numeric/boolean/list/object content.
- Semantic errors return 400: empty list, no user message, or empty/whitespace-only
  latest user message.
- Oversized latest user content (>8192 chars) returns 413; exactly 8192 passes.
- Oversized older content is truncated with an ellipsis and the request proceeds.
- Shape validation runs before routing/instruction loading/streaming.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.agent_router import AgentDecision


ENDPOINTS = ["/api/chat", "/api/chat/validated"]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _post(client, endpoint, payload):
    """POST a chat request with routing, instructions, and streaming mocked.

    Returns (response, route_mock, instruction_mock, captured_message_lists).
    """
    captured = []

    async def fake_stream(messages, *args, **kwargs):
        captured.append(messages)
        yield json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"

    with patch(
        "backend.main.route_agent_with_fallback", new_callable=AsyncMock
    ) as mock_route, patch(
        "backend.main.load_agent_instructions", return_value="core"
    ) as mock_instructions, patch(
        "backend.main.chat_stream", side_effect=fake_stream
    ):
        mock_route.return_value = AgentDecision(name="chat", reason="test")
        response = client.post(endpoint, json=payload)

    return response, mock_route, mock_instructions, captured


INVALID_MESSAGE_CASES = [
    ("missing_content", {"role": "user"}),
    ("null_content", {"role": "user", "content": None}),
    ("integer_content", {"role": "user", "content": 42}),
    ("float_content", {"role": "user", "content": 1.5}),
    ("boolean_content", {"role": "user", "content": True}),
    ("list_content", {"role": "user", "content": ["hello"]}),
    ("oversized_list_content", {"role": "user", "content": ["x" * 100000]}),
    ("object_content", {"role": "user", "content": {"text": "hello"}}),
    ("missing_role", {"content": "Hello Kay"}),
    ("null_role", {"role": None, "content": "Hello Kay"}),
    ("integer_role", {"role": 7, "content": "Hello Kay"}),
    ("unknown_role", {"role": "developer", "content": "Hello Kay"}),
    ("non_object_string_message", "Hello Kay"),
    ("non_object_number_message", 42),
    ("non_object_null_message", None),
    ("non_object_list_message", ["user", "Hello Kay"]),
]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    "case_name,message",
    INVALID_MESSAGE_CASES,
    ids=[case[0] for case in INVALID_MESSAGE_CASES],
)
def test_invalid_message_shape_returns_422_before_routing(
    client, endpoint, case_name, message
):
    payload = {"messages": [message]}

    response, mock_route, mock_instructions, captured = _post(client, endpoint, payload)

    assert response.status_code == 422, (case_name, response.text)
    assert response.status_code != 500
    assert not mock_route.called, f"{case_name} triggered routing before validation"
    assert not mock_instructions.called, (
        f"{case_name} loaded instructions before validation"
    )
    assert captured == [], f"{case_name} reached the streaming layer"


INVALID_REQUEST_SHAPES = [
    ("messages_null", {"messages": None}),
    ("messages_string", {"messages": "Hello Kay"}),
    ("messages_object", {"messages": {"role": "user", "content": "Hello Kay"}}),
    ("messages_missing", {}),
]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    "case_name,payload",
    INVALID_REQUEST_SHAPES,
    ids=[case[0] for case in INVALID_REQUEST_SHAPES],
)
def test_malformed_request_shape_returns_422(client, endpoint, case_name, payload):
    response, mock_route, mock_instructions, captured = _post(client, endpoint, payload)

    assert response.status_code == 422, (case_name, response.text)
    assert not mock_route.called
    assert not mock_instructions.called
    assert captured == []


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_malformed_json_returns_422(client, endpoint):
    with patch(
        "backend.main.route_agent_with_fallback", new_callable=AsyncMock
    ) as mock_route, patch("backend.main.load_agent_instructions") as mock_instructions:
        response = client.post(
            endpoint,
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 422
    assert not mock_route.called
    assert not mock_instructions.called


SEMANTIC_400_CASES = [
    ("empty_messages_list", {"messages": []}),
    (
        "assistant_only_history",
        {"messages": [{"role": "assistant", "content": "hi there"}]},
    ),
    ("latest_user_empty_string", {"messages": [{"role": "user", "content": ""}]}),
    (
        "latest_user_whitespace_only",
        {"messages": [{"role": "user", "content": "  \n\t  "}]},
    ),
    (
        "latest_user_empty_after_valid_turns",
        {
            "messages": [
                {"role": "user", "content": "Hello Kay"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "   "},
            ]
        },
    ),
]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    "case_name,payload",
    SEMANTIC_400_CASES,
    ids=[case[0] for case in SEMANTIC_400_CASES],
)
def test_semantic_rejections_return_400(client, endpoint, case_name, payload):
    response, mock_route, mock_instructions, captured = _post(client, endpoint, payload)

    assert response.status_code == 400, (case_name, response.text)
    assert captured == [], f"{case_name} reached the streaming layer"


VALID_CONVERSATIONS = [
    (
        "single_user_message",
        {"messages": [{"role": "user", "content": "Hello Kay"}]},
    ),
    (
        "full_conversation_with_extra_keys",
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello Kay", "name": "Kay"},
                {
                    "role": "assistant",
                    "content": "Hi there",
                    "tool_calls": [{"id": "call-1"}],
                },
                {"role": "tool", "content": "tool result", "tool_call_id": "call-1"},
                {"role": "user", "content": "How are you?"},
            ]
        },
    ),
    (
        "content_is_not_stripped",
        {"messages": [{"role": "user", "content": "  Keep my spacing: zażółć  "}]},
    ),
    (
        "empty_older_message_allowed",
        {
            "messages": [
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "Continue"},
            ]
        },
    ),
]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    "case_name,payload",
    VALID_CONVERSATIONS,
    ids=[case[0] for case in VALID_CONVERSATIONS],
)
def test_valid_messages_still_succeed_and_pass_through_unchanged(
    client, endpoint, case_name, payload
):
    response, mock_route, mock_instructions, captured = _post(client, endpoint, payload)

    assert response.status_code == 200, (case_name, response.text)
    assert mock_route.called
    assert mock_instructions.called
    assert len(captured) == 1
    assert captured[0] == payload["messages"]
    assert response.headers["X-Kay-Agent"] == "chat"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_latest_user_exactly_8192_chars_is_accepted(client, endpoint):
    content = "x" * 8192
    payload = {"messages": [{"role": "user", "content": content}]}

    response, _, _, captured = _post(client, endpoint, payload)

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert captured[0][-1]["content"] == content
    assert len(captured[0][-1]["content"]) == 8192


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_latest_user_over_8192_chars_returns_413(client, endpoint):
    payload = {"messages": [{"role": "user", "content": "x" * 8193}]}

    response, _, _, captured = _post(client, endpoint, payload)

    assert response.status_code == 413, response.text
    assert captured == []
    assert "8192" in response.text


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_oversized_older_message_is_truncated_with_ellipsis(client, endpoint):
    oversized = "A" * 9000
    payload = {
        "messages": [
            {"role": "assistant", "content": oversized},
            {"role": "user", "content": "Latest question"},
        ]
    }

    response, _, _, captured = _post(client, endpoint, payload)

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    older, latest = captured[0]
    assert older["role"] == "assistant"
    assert len(older["content"]) == 8192
    assert older["content"].endswith("...")
    assert latest == {"role": "user", "content": "Latest question"}


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_oversized_older_message_is_truncated_before_context_budget(client, endpoint):
    payload = {
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "B" * 10000},
            {"role": "user", "content": "  Final prompt preserved exactly  "},
        ]
    }

    response, _, _, captured = _post(client, endpoint, payload)

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert captured[0][-1]["content"] == "  Final prompt preserved exactly  "
    for message in captured[0]:
        assert len(message["content"]) <= 8192
