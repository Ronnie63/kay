from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictStr

from backend.config import (
    APP_NAME,
    APP_VERSION,
    ROOT_DIR,
    CONTEXT_WINDOW
)

from backend.services.ollama_service import (
    check_connection,
    get_models,
    chat_stream
)

from backend.services.monitor_service import (
    initialize_database,
    get_summary,
    get_history
)

from backend.services.agent_router import (
    AGENTS,
    route_agent_with_fallback
)

from backend.services.instruction_loader import (
    load_agent_instructions,
    InstructionLoadError
)

from backend.services.context_service import (
    build_context,
    validate_message_size,
    log_context_stats,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    lifespan=lifespan
)

app.mount(
    "/assets",
    StaticFiles(directory=ROOT_DIR / "frontend" / "assets"),
    name="assets"
)


MESSAGE_MAX_CHARS = 8192


def _validate_message_content(message: dict) -> dict:
    """
    Validate that a message has appropriate content type.

    Rejects messages where content is required to be a string but is
    null, numeric, a list, or otherwise not a string.

    Returns the message unchanged if valid.
    Raises HTTPException if content is invalid.
    """
    content = message.get("content")

    if content is None:
        raise HTTPException(
            status_code=422,
            detail="Message content cannot be null.",
        )

    if isinstance(content, (int, float)):
        raise HTTPException(
            status_code=422,
            detail="Message content must be a string, not a number.",
        )

    if isinstance(content, list):
        raise HTTPException(
            status_code=422,
            detail="Message content must be a string, not a list.",
        )

    if not isinstance(content, str):
        raise HTTPException(
            status_code=422,
            detail=f"Message content must be a string, got {type(content).__name__}.",
        )

    # Ensure string content is not empty after stripping
    if content.strip() == "":
        raise HTTPException(
            status_code=422,
            detail="Message content cannot be empty.",
        )

    return message


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: StrictStr


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: Optional[str] = None
    think: bool = True


def _prepare_messages(request: ChatRequest) -> list[dict]:
    """Validate request semantics and normalize history sizes.

    Shape validation (roles and string content) is enforced by ChatMessage.
    This step rejects an empty history, requires a non-empty latest user
    message, rejects an oversized latest user message, and truncates older
    oversized messages before they reach routing or the context builder.
    """
    messages = [message.model_dump() for message in request.messages]
    if not messages:
        raise HTTPException(
            status_code=400,
            detail="Messages cannot be empty."
        )

    latest_user_idx = None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["role"] == "user":
            latest_user_idx = index
            break

    if latest_user_idx is None:
        raise HTTPException(
            status_code=400,
            detail="At least one user message is required. Assistant-only history cannot call the model.",
        )

    if not messages[latest_user_idx]["content"].strip():
        raise HTTPException(
            status_code=400,
            detail="Latest user message content cannot be empty.",
        )

    validated_messages = []
    for index, message in enumerate(messages):
        if index == latest_user_idx:
            if len(message["content"]) > MESSAGE_MAX_CHARS:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Latest user message exceeds maximum size "
                        f"({MESSAGE_MAX_CHARS} characters). Please shorten your message."
                    ),
                )
            validated_messages.append(message)
        else:
            validated_messages.append(
                validate_message_size(message, max_size=MESSAGE_MAX_CHARS)
            )

    return validated_messages


@app.get("/")
async def home():
    return FileResponse(
        ROOT_DIR / "frontend" / "index.html"
    )


@app.get("/api/health")
async def health():
    try:
        await check_connection()

        return {
            "status": "online",
            "ollama": "connected"
        }

    except Exception as error:
        return {
            "status": "degraded",
            "ollama": "disconnected",
            "error": str(error)
        }


@app.get("/api/models")
async def models():
    try:
        return {
            "models": await get_models()
        }

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.get("/api/agents")
async def agents():
    return {
        "agents": AGENTS
    }


@app.get("/api/monitor/summary")
async def monitor_summary():
    return get_summary()


@app.get("/api/monitor/history")
async def monitor_history():
    return {
        "history": get_history()
    }


async def _create_chat_response(request: ChatRequest) -> StreamingResponse:
    """Shared validation, context enforcement, and streaming for chat routes."""
    validated_messages = _prepare_messages(request)

    # Select an agent using rule-based detection with LLM fallback.
    decision = await route_agent_with_fallback(validated_messages, request.model)

    # Load only the selected agent's instructions.
    try:
        instructions = load_agent_instructions(decision.name)
    except InstructionLoadError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent instruction error: {error}"
        )

    # Enforce context window: trim older history only when necessary.
    # Instructions and latest user message are preserved.
    instructions_dict = {"content": instructions}
    context_messages, context_instructions = build_context(
        validated_messages,
        instructions_dict,
        context_window=CONTEXT_WINDOW,
    )

    # If build_context returned no messages, the latest user message
    # could not fit within the budget even with empty history.
    if not context_messages and validated_messages:
        raise HTTPException(
            status_code=413,
            detail="Latest user message cannot fit within the context budget. Please shorten your message.",
        )

    # Log context stats for debugging / observability
    stats = log_context_stats(context_messages, context_instructions, CONTEXT_WINDOW)

    return StreamingResponse(
        chat_stream(
            context_messages,
            request.model,
            request.think,
            system_instruction=instructions,  # Pass original string to chat_stream
            agent_name=decision.name
        ),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Kay-Agent": decision.name,
            "X-Kay-Context-Tokens": str(stats["total_tokens"]),
            "X-Kay-Context-Window": str(stats["context_window"]),
            "X-Kay-Context-Remaining": str(stats["remaining_tokens"]),
        }
    )


@app.post("/api/chat")
async def chat(request: ChatRequest):
    return await _create_chat_response(request)


@app.post("/api/chat/validated")
async def chat_validated(request: ChatRequest):
    """
    Chat endpoint with explicit context window enforcement.

    - Validates message sizes (no silent truncation of latest user message).
    - Enforces CONTEXT_WINDOW=8192 by trimming older history only.
    - Preserves system/agent instructions and latest user message.
    - Returns context stats in response headers for observability.
    """
    return await _create_chat_response(request)
