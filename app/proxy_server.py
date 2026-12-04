"""Local VS Code OpenAI-compatible proxy server (Continue / Cline) on 127.0.0.1:8081."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from wintermute.client import LLMServerUnavailableError
from wintermute.config import get_settings
from wintermute.core import WintermuteCore
from wintermute.router import ForceMode

app = FastAPI(
    title="Wintermute VS Code Proxy",
    version="1.0.0",
    telemetry={"tracing": False, "metrics": False, "logging": False},
)

_MODEL_ALIAS_MAP: dict[str, ForceMode] = {
    "wintermute-auto": "auto",
    "wintermute-fast": "fast",
    "wintermute-think": "think",
}


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions payload."""

    model: str = "wintermute-auto"
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    use_rag: bool = Field(default=False)
    use_web: bool = Field(default=False)


def _resolve_force_mode(model_name: str) -> ForceMode:
    return _MODEL_ALIAS_MAP.get(model_name.strip().lower(), "auto")


@app.get("/health")
async def health() -> dict[str, Any]:
    core = WintermuteCore()
    return await core.health_status()


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": alias, "object": "model", "created": now, "owned_by": "wintermute"}
            for alias in _MODEL_ALIAS_MAP
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    x_wintermute_rag: str | None = Header(default=None),
) -> Any:
    core = WintermuteCore()
    force_mode = _resolve_force_mode(body.model)
    use_rag = body.use_rag or (
        x_wintermute_rag is not None and x_wintermute_rag.lower() in ("1", "true", "yes")
    )

    if not body.stream:
        try:
            prepared, content, _, stats = await core.chat(
                messages=body.messages,
                force_mode=force_mode,
                use_rag=use_rag,
                use_web=body.use_web,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
            )
        except LLMServerUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.completion_tokens,
                },
                "wintermute_route": {
                    "mode": prepared.decision.mode,
                    "reason": prepared.decision.reason,
                },
            }
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    async def _sse_generator() -> AsyncIterator[str]:
        try:
            _, stream = await core.stream_chat(
                messages=body.messages,
                force_mode=force_mode,
                use_rag=use_rag,
                use_web=body.use_web,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
            )
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                if chunk.content or chunk.finish_reason:
                    event = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": (
                                    {"content": chunk.content} if chunk.content else {}
                                ),
                                "finish_reason": chunk.finish_reason,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(event)}\n\n"
            yield "data: [DONE]\n\n"
        except LLMServerUnavailableError as exc:
            err_payload = {"error": {"message": str(exc), "type": "server_unavailable"}}
            yield f"data: {json.dumps(err_payload)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_sse_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "proxy_server:app",
        host=settings.proxy_host,
        port=settings.proxy_port,
        log_level=settings.log_level.lower(),
    )
