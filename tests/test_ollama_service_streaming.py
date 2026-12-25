import json
import httpx
import pytest

import backend.services.ollama_service as ollama_service


class _FakeStreamResponse:
    def __init__(self, lines):
        self.lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        for line in self.lines:
            if isinstance(line, Exception):
                raise line
            yield line


class _FakeAsyncClient:
    def __init__(self, response):
        self.response = response
        self.stream_calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    def stream(self, *args, **kwargs):
        self.stream_calls.append((args, kwargs))
        return self.response


def _encoded(chunk):
    return json.dumps(chunk)


@pytest.mark.asyncio
async def test_chat_stream_emits_chunks_and_completion_stats_without_mutating_messages(monkeypatch):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "tool", "content": "résultat"},
    ]
    original_messages = [message.copy() for message in messages]
    chunks = [
        {"message": {"thinking": "hmm", "content": "café", "tool_calls": [{}, {}]}},
        "not-json",
        "",
        {"message": {"thinking": "!", "content": " ✅"}},
        {
            "done": True,
            "prompt_eval_count": 17,
            "eval_count": 9,
            "total_duration": 100,
            "load_duration": 10,
            "prompt_eval_duration": 20,
            "eval_duration": 30,
        },
    ]
    response = _FakeStreamResponse(
        [line if isinstance(line, str) else _encoded(line) for line in chunks]
    )
    client = _FakeAsyncClient(response)
    saved_stats = []
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(ollama_service, "estimate_breakdown", lambda msgs: {"total": 3})
    monkeypatch.setattr(ollama_service, "estimate_tokens", len)

    def fake_save_generation(stats):
        saved_stats.append(stats.copy())
        return 42

    monkeypatch.setattr(ollama_service, "save_generation", fake_save_generation)

    output = [
        line
        async for line in ollama_service.chat_stream(
            messages,
            model="test-model",
            think=False,
            system_instruction="Be concise",
            agent_name="coding",
        )
    ]

    sent_payload = client.stream_calls[0][1]["json"]
    assert client.stream_calls[0][0] == ("POST", f"{ollama_service.OLLAMA_URL}/api/chat")
    assert sent_payload == {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "Be concise"},
            *original_messages,
        ],
        "stream": True,
        "think": False,
    }
    assert messages == original_messages

    assert len(output) == 4
    assert output[1] == "not-json\n"
    emitted_chunks = [json.loads(line) for line in (output[0], output[2], output[3])]
    assert emitted_chunks[0]["message"]["content"] == "café"
    assert "café" in output[0]
    assert emitted_chunks[1]["message"]["content"] == " ✅"
    assert emitted_chunks[2]["_kay_monitor"]["record_id"] == 42
    assert len(saved_stats) == 1
    assert saved_stats[0] == {
        "model": "test-model",
        "agent": "coding",
        "prompt_tokens": 17,
        "output_tokens": 9,
        "thinking_tokens_estimated": 4,
        "tool_calls": 2,
        "tool_result_bytes": len("résultat".encode("utf-8")),
        "total_duration": 100,
        "load_duration": 10,
        "prompt_eval_duration": 20,
        "eval_duration": 30,
        "breakdown": {"total": 3},
        "cancelled": False,
    }


@pytest.mark.parametrize(
    ("upstream_error", "expected_reason"),
    [
        (httpx.ConnectError("refused"), "connection error: refused"),
        (httpx.TimeoutException("late"), "generation timeout"),
    ],
)
@pytest.mark.asyncio
async def test_chat_stream_reports_upstream_failure_and_saves_partial_stats(
    monkeypatch, upstream_error, expected_reason
):
    response = _FakeStreamResponse(
        [
            _encoded({"message": {"thinking": "hmm", "content": "partial"}}),
            upstream_error,
        ]
    )
    client = _FakeAsyncClient(response)
    saved_stats = []
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(ollama_service, "estimate_breakdown", lambda msgs: {})
    monkeypatch.setattr(ollama_service, "estimate_tokens", len)
    monkeypatch.setattr(ollama_service, "save_generation", lambda stats: saved_stats.append(stats.copy()))

    output = [line async for line in ollama_service.chat_stream([{"role": "user", "content": "Hi"}])]

    assert json.loads(output[-1]) == {
        "done": True,
        "canceled": True,
        "reason": expected_reason,
    }
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["output_tokens"] == len("partial")
    assert saved_stats[0]["thinking_tokens_estimated"] == len("hmm")


@pytest.mark.asyncio
async def test_chat_stream_saves_partial_stats_when_upstream_ends_without_done(monkeypatch):
    response = _FakeStreamResponse([_encoded({"message": {"content": "unfinished"}})])
    client = _FakeAsyncClient(response)
    saved_stats = []
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(ollama_service, "estimate_breakdown", lambda msgs: {})
    monkeypatch.setattr(ollama_service, "estimate_tokens", len)
    monkeypatch.setattr(ollama_service, "save_generation", lambda stats: saved_stats.append(stats.copy()))

    output = [line async for line in ollama_service.chat_stream([])]

    assert len(output) == 1
    assert json.loads(output[0])["message"]["content"] == "unfinished"
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["output_tokens"] == len("unfinished")
