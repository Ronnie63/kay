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


class _FakeLoop:
    def __init__(self, times):
        self.times = list(times)

    def time(self):
        if len(self.times) > 1:
            return self.times.pop(0)
        return self.times[0]


def _encoded(chunk):
    return json.dumps(chunk)


def _patch_client(monkeypatch, lines):
    response = _FakeStreamResponse(lines)
    client = _FakeAsyncClient(response)
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(ollama_service, "estimate_breakdown", lambda msgs: {})
    monkeypatch.setattr(ollama_service, "estimate_tokens", len)
    return client


@pytest.mark.asyncio
async def test_chat_stream_timeout_emits_cancel_frame_and_saves_partial_stats(monkeypatch):
    client = _patch_client(
        monkeypatch,
        [_encoded({"message": {"thinking": "hmm", "content": "partial"}})],
    )
    saved_stats = []
    monkeypatch.setattr(
        ollama_service, "save_generation", lambda stats: saved_stats.append(stats.copy())
    )
    fake_loop = _FakeLoop([0.0, 121.0])
    monkeypatch.setattr(ollama_service.asyncio, "get_event_loop", lambda: fake_loop)

    output = [
        line
        async for line in ollama_service.chat_stream(
            [{"role": "user", "content": "Hi"}], model="test-model"
        )
    ]

    assert client.stream_calls[0][1]["json"]["model"] == "test-model"
    assert [json.loads(line) for line in output] == [
        {"done": True, "canceled": True, "reason": "streaming timeout"}
    ]
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["model"] == "test-model"
    assert saved_stats[0]["output_tokens"] == len("partial")
    assert saved_stats[0]["thinking_tokens_estimated"] == len("hmm")


@pytest.mark.asyncio
async def test_chat_stream_final_save_failure_still_emits_done_chunk(monkeypatch):
    _patch_client(
        monkeypatch,
        [
            _encoded({"message": {"content": "hello"}}),
            _encoded({"done": True}),
        ],
    )
    save_calls = []

    def failing_save(stats):
        save_calls.append(stats.copy())
        raise RuntimeError("disk full")

    monkeypatch.setattr(ollama_service, "save_generation", failing_save)

    output = [
        line
        async for line in ollama_service.chat_stream(
            [{"role": "user", "content": "Hi"}]
        )
    ]

    assert len(output) == 2
    assert len(save_calls) == 1
    done_chunk = json.loads(output[1])
    monitor = done_chunk["_kay_monitor"]
    assert "record_id" not in monitor
    assert monitor["model"] == ollama_service.DEFAULT_MODEL
    assert monitor["prompt_tokens"] == 0
    assert monitor["output_tokens"] == 0
    assert monitor["cancelled"] is False


@pytest.mark.asyncio
async def test_chat_stream_partial_save_failure_still_emits_error_frame(monkeypatch):
    _patch_client(
        monkeypatch,
        [
            _encoded({"message": {"content": "partial"}}),
            httpx.ConnectError("refused"),
        ],
    )
    save_calls = []

    def failing_save(stats):
        save_calls.append(stats.copy())
        raise RuntimeError("disk full")

    monkeypatch.setattr(ollama_service, "save_generation", failing_save)

    output = [
        line
        async for line in ollama_service.chat_stream(
            [{"role": "user", "content": "Hi"}]
        )
    ]

    assert json.loads(output[-1]) == {
        "done": True,
        "canceled": True,
        "reason": "connection error: refused",
    }
    assert len(save_calls) == 1
    assert save_calls[0]["cancelled"] is True


@pytest.mark.asyncio
async def test_chat_stream_generic_error_emits_streaming_error_and_saves_partial_stats(
    monkeypatch,
):
    _patch_client(
        monkeypatch,
        [
            _encoded({"message": {"content": "partial"}}),
            RuntimeError("boom"),
        ],
    )
    saved_stats = []
    monkeypatch.setattr(
        ollama_service, "save_generation", lambda stats: saved_stats.append(stats.copy())
    )

    output = [
        line
        async for line in ollama_service.chat_stream(
            [{"role": "user", "content": "Hi"}]
        )
    ]

    assert json.loads(output[-1]) == {
        "done": True,
        "canceled": True,
        "reason": "streaming error: boom",
    }
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["output_tokens"] == len("partial")

@pytest.mark.asyncio
async def test_chat_stream_survives_inactivity_exactly_at_limit(monkeypatch):
    # Strict inequality: 120.0s of inactivity must NOT cancel; 120.0001 must.
    _patch_client(
        monkeypatch,
        [
            _encoded({"message": {"content": "one"}}),
            _encoded({"message": {"content": " two"}}),
            _encoded({"done": True}),
        ],
    )
    saved_stats = []
    monkeypatch.setattr(
        ollama_service, "save_generation", lambda stats: saved_stats.append(stats.copy())
    )
    fake_loop = _FakeLoop([0.0, 10.0, 130.0, 130.0])
    monkeypatch.setattr(ollama_service.asyncio, "get_event_loop", lambda: fake_loop)

    output = [
        line
        async for line in ollama_service.chat_stream(
            [{"role": "user", "content": "Hi"}]
        )
    ]

    assert len(output) == 3
    assert json.loads(output[-1])["done"] is True
    assert "_kay_monitor" in json.loads(output[-1])
    assert saved_stats[0]["cancelled"] is False
