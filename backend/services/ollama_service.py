import asyncio
import json
import httpx

from backend.config import (
    OLLAMA_URL,
    DEFAULT_MODEL,
    CONTEXT_WINDOW
)

from backend.services.monitor_service import (
    estimate_tokens,
    estimate_breakdown,
    save_generation
)


async def check_connection():
    async with httpx.AsyncClient(timeout=5.0) as client:
        response = await client.get(
            f"{OLLAMA_URL}/api/tags"
        )

        response.raise_for_status()
        return response.json()


async def get_models():
    data = await check_connection()
    return data.get("models", [])


async def chat_stream(
    messages,
    model=None,
    think=True,
    system_instruction=None,
    agent_name="chat"
):
    selected_model = model or DEFAULT_MODEL

    # Never modify the original conversation list.
    request_messages = list(messages)

    # Add the shared and selected agent instructions.
    if system_instruction:
        request_messages.insert(
            0,
            {
                "role": "system",
                "content": system_instruction
            }
        )

    payload = {
        "model": selected_model,
        "messages": request_messages,
        "stream": True,
        "think": think
    }

    thinking_text = ""
    answer_text = ""

    tool_calls = 0
    tool_result_bytes = 0

    for message in request_messages:
        if message.get("role") == "tool":
            content = message.get("content", "")
            tool_result_bytes += len(
                str(content).encode("utf-8")
            )

    prompt_estimates = estimate_breakdown(
        request_messages
    )

    completed = False

    streaming_timeout = 120.0  # seconds (inactivity)
    last_activity_time = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        try:
            last_activity_time = asyncio.get_event_loop().time()
            async with client.stream(
                "POST",
                f"{OLLAMA_URL}/api/chat",
                json=payload
            ) as response:

                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        yield line + "\n"
                        continue

                    message = chunk.get("message") or {}

                    thinking = message.get("thinking", "")
                    content = message.get("content", "")

                    if isinstance(thinking, str):
                        thinking_text += thinking

                    if isinstance(content, str):
                        answer_text += content

                    calls = message.get("tool_calls") or []
                    tool_calls += len(calls)

                    current_time = asyncio.get_event_loop().time()

                    # Check inactivity timeout: if no valid data arrived
                    # for > streaming_timeout seconds, cancel the stream.
                    if last_activity_time is not None:
                        inactive_time = current_time - last_activity_time
                        if inactive_time > streaming_timeout:
                            yield json.dumps({
                                "done": True,
                                "canceled": True,
                                "reason": "streaming timeout"
                            }) + "\n"
                            return
                    last_activity_time = current_time

                    if chunk.get("done"):
                        completed = True
                        final_stats = {
                            "model": selected_model,
                            "agent": agent_name,

                            "prompt_tokens": chunk.get(
                                "prompt_eval_count", 0
                            ),

                            "output_tokens": chunk.get(
                                "eval_count", 0
                            ),

                            "thinking_tokens_estimated": estimate_tokens(
                                thinking_text
                            ),

                            "tool_calls": tool_calls,
                            "tool_result_bytes": tool_result_bytes,

                            "total_duration": chunk.get(
                                "total_duration", 0
                            ),

                            "load_duration": chunk.get(
                                "load_duration", 0
                            ),

                            "prompt_eval_duration": chunk.get(
                                "prompt_eval_duration", 0
                            ),

                            "eval_duration": chunk.get(
                                "eval_duration", 0
                            ),

                            "breakdown": prompt_estimates,
                            "cancelled": False
                        }

                        try:
                            final_stats["record_id"] = (
                                await asyncio.to_thread(
                                    save_generation,
                                    final_stats
                                )
                            )
                        except Exception as error:
                            print(
                                "Monitor storage error:", error
                            )

                        chunk["_kay_monitor"] = final_stats

                    yield json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"

        except httpx.TimeoutException:
            # Graceful timeout handling
            yield json.dumps({
                "done": True,
                "canceled": True,
                "reason": "generation timeout"
            }) + "\n"
        except httpx.ConnectError as error:
            # Graceful connection error
            yield json.dumps({
                "done": True,
                "canceled": True,
                "reason": f"connection error: {error}"
            }) + "\n"
        except Exception as error:
            # Graceful handling of any other streaming error
            yield json.dumps({
                "done": True,
                "canceled": True,
                "reason": f"streaming error: {error}"
            }) + "\n"
        finally:
            # Preserve partial measurements if generation stops.
            if not completed:
                partial_stats = {
                    "model": selected_model,
                    "agent": agent_name,

                    "prompt_tokens": 0,
                    "output_tokens": estimate_tokens(answer_text),

                    "thinking_tokens_estimated": estimate_tokens(
                        thinking_text
                    ),

                    "tool_calls": tool_calls,
                    "tool_result_bytes": tool_result_bytes,

                    "total_duration": 0,
                    "load_duration": 0,
                    "prompt_eval_duration": 0,
                    "eval_duration": 0,

                    "breakdown": prompt_estimates,
                    "cancelled": True
                }

                try:
                    await asyncio.shield(
                        asyncio.to_thread(
                            save_generation,
                            partial_stats
                        )
                    )
                except Exception as error:
                    print(
                        "Partial monitor storage error:", error
                    )
