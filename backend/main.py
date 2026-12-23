from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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


class ChatRequest(BaseModel):
    messages: list[dict]
    model: Optional[str] = None
    think: bool = True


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


@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(
            status_code=400,
            detail="Messages cannot be empty."
        )

    # Select an agent using rule-based detection with LLM fallback.
    decision = await route_agent_with_fallback(request.messages, request.model)

    # Load only the selected agent's instructions.
    try:
        instructions = load_agent_instructions(
            decision.name
        )

    except InstructionLoadError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent instruction error: {error}"
        )

    # Require at least one user message: assistant-only history cannot call the model.
    latest_user_msg = None
    for msg in reversed(request.messages):
        if msg.get("role") == "user":
            latest_user_msg = msg
            break
    if latest_user_msg is None:
        raise HTTPException(
            status_code=400,
            detail="At least one user message is required. Assistant-only history cannot call the model.",
        )

    # Validate message sizes: explicitly handle oversized messages.
    # For the latest user message, reject if too large (no silent truncation).
    # For other messages, truncate with ellipsis indicator.
    validated_messages = []
    for i, message in enumerate(request.messages):
        is_latest_user = (message is latest_user_msg)
        if is_latest_user:
            # Latest user message: reject if exceeds character limit
            content = message.get("content", "")
            if len(content) > 8192:
                raise HTTPException(
                    status_code=413,
                    detail="Latest user message exceeds maximum size (8192 characters). Please shorten your message."
                )
            validated_messages.append(message)
        else:
            # Other messages: truncate with ellipsis if needed
            validated_messages.append(validate_message_size(message))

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


@app.post("/api/chat/validated")
async def chat_validated(request: ChatRequest):
    """
    Chat endpoint with explicit context window enforcement.

    - Validates message sizes (no silent truncation of latest user message).
    - Enforces CONTEXT_WINDOW=8192 by trimming older history only.
    - Preserves system/agent instructions and latest user message.
    - Returns context stats in response headers for observability.
    """
    if not request.messages:
        raise HTTPException(
            status_code=400,
            detail="Messages cannot be empty."
        )

    # Select an agent using rule-based detection with LLM fallback.
    decision = await route_agent_with_fallback(request.messages, request.model)

    # Load only the selected agent's instructions.
    try:
        instructions = load_agent_instructions(decision.name)
    except InstructionLoadError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent instruction error: {error}"
        )

    # Require at least one user message: assistant-only history cannot call the model.
    latest_user_msg = None
    for msg in reversed(request.messages):
        if msg.get("role") == "user":
            latest_user_msg = msg
            break
    if latest_user_msg is None:
        raise HTTPException(
            status_code=400,
            detail="At least one user message is required. Assistant-only history cannot call the model.",
        )

    # Validate message sizes: explicitly handle oversized messages.
    # Never silently truncate the latest user message — reject if it exceeds
    # the character limit; truncate other messages with an ellipsis indicator.
    validated_messages = []
    for message in request.messages:
        if message is latest_user_msg:
            content = message.get("content", "")
            if len(content) > 8192:
                raise HTTPException(
                    status_code=413,
                    detail="Latest user message exceeds maximum size (8192 characters). Please shorten your message.",
                )
            validated_messages.append(message)
        else:
            validated_messages.append(validate_message_size(message))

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
            system_instruction=instructions,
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