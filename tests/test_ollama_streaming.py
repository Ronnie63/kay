import asyncio
import json
from types import SimpleNamespace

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
        return None

    async def aiter_lines(self):
        for line in self.lines:
            if isinstance(line, Exception):
                raise line
            yield line


class _FakeAsyncClient:
    def __init__(self, response):
        self.response = response
        self.init_kwargs = {}
        self.stream_calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    def stream(self, *args, **kwargs):
        self.stream_calls.append((args, kwargs))
        return self.response


def _patch_stream(
    monkeypatch,
    lines,
    *,
    save_generation=None,
    estimate_breakdown=None,
    estimate_tokens=len,
):
    response = _FakeStreamResponse(lines)
    client = _FakeAsyncClient(response)

    def client_factory(**kwargs):
        client.init_kwargs = kwargs
        return client

    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", client_factory)
    monkeypatch.setattr(
        ollama_service,
        "estimate_breakdown",
        estimate_breakdown or (lambda messages: {}),
    )
    monkeypatch.setattr(ollama_service, "estimate_tokens", estimate_tokens)

    saved_stats = []

    def record_save(stats):
        saved_stats.append(stats.copy())
        return len(saved_stats)

    monkeypatch.setattr(
        ollama_service,
        "save_generation",
        save_generation or record_save,
    )
    return client, saved_stats


async def _collect(stream):
    return [line async for line in stream]


@pytest.mark.asyncio
async def test_chat_stream_success_preserves_request_and_emits_completion_telemetry(
    monkeypatch,
):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "tool", "content": "résultat"},
    ]
    original_messages = [message.copy() for message in messages]
    breakdown_inputs = []

    def fake_breakdown(received_messages):
        breakdown_inputs.append([dict(message) for message in received_messages])
        return {"system": 2, "current_prompt": 1}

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
    lines = [
        line if isinstance(line, str) else json.dumps(line)
        for line in chunks
    ]
    saved_stats = []

    def fake_save_generation(stats):
        saved_stats.append(stats.copy())
        return 42

    client, _ = _patch_stream(
        monkeypatch,
        lines,
        save_generation=fake_save_generation,
        estimate_breakdown=fake_breakdown,
    )

    output = await _collect(
        ollama_service.chat_stream(
            messages,
            model="test-model",
            think=False,
            system_instruction="Be concise",
            agent_name="coding",
        )
    )

    sent_method, sent_url = client.stream_calls[0][0]
    sent_payload = client.stream_calls[0][1]["json"]
    assert sent_method == "POST"
    assert sent_url == f"{ollama_service.OLLAMA_URL}/api/chat"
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
    assert breakdown_inputs == [
        [{"role": "system", "content": "Be concise"}, *original_messages]
    ]
    assert client.init_kwargs["timeout"].connect == 10.0
    assert client.init_kwargs["timeout"].read == 120.0

    assert len(output) == 4
    assert output[1] == "not-json\n"
    first_chunk = json.loads(output[0])
    second_chunk = json.loads(output[2])
    done_chunk = json.loads(output[3])
    assert first_chunk["message"]["content"] == "café"
    assert "_kay_monitor" not in first_chunk
    assert "café" in output[0]
    assert second_chunk["message"]["content"] == " ✅"
    assert " ✅" in output[2]
    assert "_kay_monitor" not in second_chunk

    assert saved_stats == [
        {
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
            "breakdown": {"system": 2, "current_prompt": 1},
            "cancelled": False,
        }
    ]
    assert done_chunk["_kay_monitor"] == {
        **saved_stats[0],
        "record_id": 42,
    }


@pytest.mark.asyncio
async def test_chat_stream_cancels_when_stream_goes_inactive_past_limit(monkeypatch):
    line = json.dumps(
        {
            "message": {
                "thinking": "hm",
                "content": "partial",
                "tool_calls": [{}],
            }
        }
    )
    client, saved_stats = _patch_stream(
        monkeypatch,
        [line],
        estimate_breakdown=lambda messages: {"conversation": 1},
    )
    times = iter([100.0, 221.0])
    fake_loop = SimpleNamespace(time=lambda: next(times))
    monkeypatch.setattr(
        ollama_service,
        "asyncio",
        SimpleNamespace(
            get_event_loop=lambda: fake_loop,
            to_thread=asyncio.to_thread,
            shield=asyncio.shield,
        ),
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert [json.loads(line) for line in output] == [
        {
            "done": True,
            "canceled": True,
            "reason": "streaming timeout",
        }
    ]
    assert saved_stats == [
        {
            "model": ollama_service.DEFAULT_MODEL,
            "agent": "chat",
            "prompt_tokens": 0,
            "output_tokens": len("partial"),
            "thinking_tokens_estimated": len("hm"),
            "tool_calls": 1,
            "tool_result_bytes": 0,
            "total_duration": 0,
            "load_duration": 0,
            "prompt_eval_duration": 0,
            "eval_duration": 0,
            "breakdown": {"conversation": 1},
            "cancelled": True,
        }
    ]


@pytest.mark.asyncio
async def test_chat_stream_continues_while_lines_keep_arriving_beyond_total_limit(
    monkeypatch,
):
    lines = [
        json.dumps({"message": {"content": "one"}}),
        json.dumps({"message": {"content": " two"}}),
        json.dumps({"done": True, "prompt_eval_count": 3, "eval_count": 4}),
    ]
    client, saved_stats = _patch_stream(
        monkeypatch,
        lines,
        estimate_breakdown=lambda messages: {"conversation": 3},
    )
    times = iter([0.0, 100.0, 200.0, 300.0])
    fake_loop = SimpleNamespace(time=lambda: next(times))
    monkeypatch.setattr(
        ollama_service,
        "asyncio",
        SimpleNamespace(
            get_event_loop=lambda: fake_loop,
            to_thread=asyncio.to_thread,
            shield=asyncio.shield,
        ),
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert len(output) == 3
    assert json.loads(output[0])["message"]["content"] == "one"
    assert json.loads(output[1])["message"]["content"] == " two"
    done_chunk = json.loads(output[2])
    assert done_chunk["done"] is True
    assert done_chunk["_kay_monitor"]["cancelled"] is False
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is False


@pytest.mark.asyncio
async def test_chat_stream_cancels_when_gap_between_lines_exceeds_limit(monkeypatch):
    lines = [
        json.dumps({"message": {"content": "one"}}),
        json.dumps({"message": {"content": " two"}}),
    ]
    client, saved_stats = _patch_stream(
        monkeypatch,
        lines,
        estimate_breakdown=lambda messages: {"conversation": 2},
    )
    times = iter([0.0, 10.0, 200.0])
    fake_loop = SimpleNamespace(time=lambda: next(times))
    monkeypatch.setattr(
        ollama_service,
        "asyncio",
        SimpleNamespace(
            get_event_loop=lambda: fake_loop,
            to_thread=asyncio.to_thread,
            shield=asyncio.shield,
        ),
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert [json.loads(line) for line in output] == [
        {"message": {"content": "one"}},
        {"done": True, "canceled": True, "reason": "streaming timeout"},
    ]
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["output_tokens"] == len("one two")


@pytest.mark.asyncio
async def test_chat_stream_user_cancellation_saves_partial_stats_once_without_error_frame(
    monkeypatch,
):
    lines = [
        json.dumps({"message": {"content": "partial"}}),
        json.dumps({"done": True}),
    ]
    client, saved_stats = _patch_stream(
        monkeypatch,
        lines,
        estimate_breakdown=lambda messages: {"conversation": 1},
    )

    stream = ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    first_line = await stream.__anext__()
    await stream.aclose()

    assert json.loads(first_line)["message"]["content"] == "partial"
    assert len(saved_stats) == 1
    assert saved_stats[0]["cancelled"] is True
    assert saved_stats[0]["output_tokens"] == len("partial")
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()


@pytest.mark.asyncio
async def test_chat_stream_saves_partial_stats_when_upstream_ends_without_done(
    monkeypatch,
):
    lines = [
        json.dumps(
            {
                "message": {
                    "thinking": "hm",
                    "content": "one",
                    "tool_calls": [{}],
                }
            }
        ),
        json.dumps({"message": {"content": " two"}}),
    ]
    client, saved_stats = _patch_stream(
        monkeypatch,
        lines,
        estimate_breakdown=lambda messages: {"conversation": 2},
    )

    output = await _collect(
        ollama_service.chat_stream(
            [
                {"role": "user", "content": "Hi"},
                {"role": "tool", "content": "ok"},
            ]
        )
    )

    assert len(output) == 2
    assert json.loads(output[0])["message"]["content"] == "one"
    assert json.loads(output[1])["message"]["content"] == " two"
    assert saved_stats == [
        {
            "model": ollama_service.DEFAULT_MODEL,
            "agent": "chat",
            "prompt_tokens": 0,
            "output_tokens": len("one two"),
            "thinking_tokens_estimated": len("hm"),
            "tool_calls": 1,
            "tool_result_bytes": len(b"ok"),
            "total_duration": 0,
            "load_duration": 0,
            "prompt_eval_duration": 0,
            "eval_duration": 0,
            "breakdown": {"conversation": 2},
            "cancelled": True,
        }
    ]


@pytest.mark.parametrize(
    ("failure", "expected_reason"),
    [
        (httpx.ReadTimeout("timed out"), "generation timeout"),
        (httpx.ConnectError("refused"), "connection error: refused"),
        (RuntimeError("boom"), "streaming error: boom"),
    ],
    ids=["timeout", "connect-error", "unexpected-error"],
)
@pytest.mark.asyncio
async def test_chat_stream_maps_upstream_failures_to_cancel_frame_and_partial_telemetry(
    monkeypatch,
    failure,
    expected_reason,
):
    first_chunk = json.dumps(
        {
            "message": {
                "thinking": "hm",
                "content": "part",
                "tool_calls": [{}],
            }
        }
    )
    client, saved_stats = _patch_stream(
        monkeypatch,
        [first_chunk, failure],
        estimate_breakdown=lambda messages: {"conversation": 2},
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert len(output) == 2
    assert json.loads(output[0])["message"]["content"] == "part"
    assert json.loads(output[1]) == {
        "done": True,
        "canceled": True,
        "reason": expected_reason,
    }
    assert saved_stats == [
        {
            "model": ollama_service.DEFAULT_MODEL,
            "agent": "chat",
            "prompt_tokens": 0,
            "output_tokens": len("part"),
            "thinking_tokens_estimated": len("hm"),
            "tool_calls": 1,
            "tool_result_bytes": 0,
            "total_duration": 0,
            "load_duration": 0,
            "prompt_eval_duration": 0,
            "eval_duration": 0,
            "breakdown": {"conversation": 2},
            "cancelled": True,
        }
    ]


@pytest.mark.asyncio
async def test_chat_stream_still_emits_completed_chunk_when_final_save_fails(
    monkeypatch,
    capsys,
):
    save_attempts = []

    def failing_save(stats):
        save_attempts.append(stats.copy())
        raise RuntimeError("disk full")

    lines = [
        json.dumps({"message": {"content": "ok"}}),
        json.dumps(
            {
                "done": True,
                "prompt_eval_count": 5,
                "eval_count": 2,
            }
        ),
    ]
    _patch_stream(
        monkeypatch,
        lines,
        save_generation=failing_save,
        estimate_breakdown=lambda messages: {"conversation": 1},
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert len(output) == 2
    assert json.loads(output[0])["message"]["content"] == "ok"
    done_chunk = json.loads(output[1])
    assert done_chunk["done"] is True
    assert done_chunk["_kay_monitor"]["cancelled"] is False
    assert "record_id" not in done_chunk["_kay_monitor"]
    assert len(save_attempts) == 1
    assert save_attempts[0]["cancelled"] is False
    assert "Monitor storage error: disk full" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_chat_stream_swallows_partial_save_failure(monkeypatch, capsys):
    save_attempts = []

    def failing_save(stats):
        save_attempts.append(stats.copy())
        raise RuntimeError("disk full")

    lines = [json.dumps({"message": {"content": "partial"}})]
    _patch_stream(
        monkeypatch,
        lines,
        save_generation=failing_save,
        estimate_breakdown=lambda messages: {"conversation": 1},
    )

    output = await _collect(
        ollama_service.chat_stream([{"role": "user", "content": "Hi"}])
    )

    assert len(output) == 1
    assert json.loads(output[0])["message"]["content"] == "partial"
    assert len(save_attempts) == 1
    assert save_attempts[0]["cancelled"] is True
    assert "Partial monitor storage error: disk full" in capsys.readouterr().out
