
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from backend.config import (
    APP_NAME,
    APP_VERSION,
    ROOT_DIR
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
    return FileResponse(ROOT_DIR / "frontend" / "index.html")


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

    return StreamingResponse(
        chat_stream(
            request.messages,
            request.model,
            request.think
        ),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
