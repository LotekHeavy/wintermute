"""Remote REST API + Streamable-HTTP MCP server on Port 8082 (Bearer-protected)."""

from __future__ import annotations

import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from wintermute.client import LLMServerUnavailableError
from wintermute.config import get_settings
from wintermute.core import WintermuteCore
from wintermute.router import ForceMode

_DEFAULT_TOKEN = "CHANGE_ME_GENERATE_A_LONG_RANDOM_SECRET"

mcp = MCPServer("Wintermute")


@mcp.tool()
async def search_local_rag(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search Wintermute's local Hybrid RAG (sqlite-vec + FTS5) knowledge base."""
    core = WintermuteCore()
    chunks = core.query_rag(query=query, top_k=top_k)
    return [
        {
            "chunk_id": ch.chunk_id,
            "title": ch.title,
            "source": ch.url or ch.source_path,
            "score": round(ch.score, 4),
            "content": ch.content,
        }
        for ch in chunks
    ]


@mcp.tool()
async def chat_local_llm(
    prompt: str,
    mode: ForceMode = "auto",
    use_rag: bool = False,
) -> dict[str, Any]:
    """Send a prompt to the local Gemma 4 12B LLM via WintermuteCore."""
    core = WintermuteCore()
    prepared, content, _, stats = await core.chat(
        messages=[{"role": "user", "content": prompt}],
        force_mode=mode,
        use_rag=use_rag,
    )
    return {
        "reply": content,
        "mode": prepared.decision.mode,
        "reason": prepared.decision.reason,
        "ttft_ms": stats.ttft_ms,
        "tokens_per_second": round(stats.tokens_per_second, 2),
    }


@mcp.tool()
async def store_web_to_rag(
    url: str, title: str | None = None, content: str | None = None
) -> dict[str, Any]:
    """Fetch a public URL (or store provided text) into Wintermute's local RAG."""
    core = WintermuteCore()
    res = await core.store_web(url=url, title=title, content=content)
    return {
        "url": res.url,
        "title": res.title,
        "archive_path": res.archive_path,
        "chunks_added": res.chunks_added,
        "deduplicated": res.deduplicated,
    }


def _verify_bearer(authorization: str | None = Header(default=None)) -> None:
    settings = get_settings()
    expected = settings.api_bearer_token
    if not expected or expected == _DEFAULT_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API_BEARER_TOKEN is not configured in .env",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
        )
    provided = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Bearer token",
        )


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Wintermute Remote API & MCP",
    version="1.0.0",
    lifespan=_lifespan,
    telemetry={"tracing": False, "metrics": False, "logging": False},
)


@app.middleware("http")
async def _mcp_auth_middleware(request: Request, call_next: Any) -> Any:
    if request.url.path.startswith("/mcp"):
        settings = get_settings()
        expected = settings.api_bearer_token
        auth_header = request.headers.get("authorization", "")
        if not expected or expected == _DEFAULT_TOKEN:
            return StreamingResponse(
                iter([b'{"detail":"API_BEARER_TOKEN not configured"}']),
                status_code=503,
                media_type="application/json",
            )
        if not auth_header.startswith("Bearer ") or not secrets.compare_digest(
            auth_header.removeprefix("Bearer ").strip(), expected
        ):
            return StreamingResponse(
                iter([b'{"detail":"Unauthorized"}']),
                status_code=401,
                media_type="application/json",
            )
    return await call_next(request)


app.mount("/mcp", mcp.streamable_http_app(streamable_http_path="/"))


class RemoteChatRequest(BaseModel):
    messages: list[dict[str, Any]]
    mode: ForceMode = "auto"
    use_rag: bool = False
    use_web: bool = False
    stream: bool = True
    max_tokens: int | None = None


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class RAGIngestRequest(BaseModel):
    gpu_embed: bool = False


class StoreWebRequest(BaseModel):
    url: str
    title: str | None = None
    content: str | None = None


@app.get("/health", dependencies=[Depends(_verify_bearer)])
async def health() -> dict[str, Any]:
    core = WintermuteCore()
    return await core.health_status()


@app.post("/api/chat", dependencies=[Depends(_verify_bearer)])
async def api_chat(body: RemoteChatRequest, request: Request) -> Any:
    core = WintermuteCore()
    if not body.stream:
        try:
            prepared, content, _, stats = await core.chat(
                messages=body.messages,
                force_mode=body.mode,
                use_rag=body.use_rag,
                use_web=body.use_web,
                max_tokens=body.max_tokens,
            )
            return {
                "reply": content,
                "mode": prepared.decision.mode,
                "reason": prepared.decision.reason,
                "ttft_ms": stats.ttft_ms,
                "tokens_per_second": round(stats.tokens_per_second, 2),
            }
        except LLMServerUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def _sse() -> AsyncIterator[str]:
        try:
            prepared, stream = await core.stream_chat(
                messages=body.messages,
                force_mode=body.mode,
                use_rag=body.use_rag,
                use_web=body.use_web,
                max_tokens=body.max_tokens,
            )
            yield f"data: {json.dumps({'type': 'meta', 'mode': prepared.decision.mode, 'reason': prepared.decision.reason})}\n\n"
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                if chunk.content:
                    yield f"data: {json.dumps({'type': 'delta', 'content': chunk.content})}\n\n"
                if chunk.stats is not None:
                    yield f"data: {json.dumps({'type': 'stats', 'ttft_ms': chunk.stats.ttft_ms, 'tps': round(chunk.stats.tokens_per_second, 2)})}\n\n"
            yield "data: [DONE]\n\n"
        except LLMServerUnavailableError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


@app.post("/api/rag/query", dependencies=[Depends(_verify_bearer)])
async def api_rag_query(body: RAGQueryRequest) -> dict[str, Any]:
    core = WintermuteCore()
    chunks = core.query_rag(query=body.query, top_k=body.top_k)
    return {
        "query": body.query,
        "results": [
            {
                "chunk_id": ch.chunk_id,
                "title": ch.title,
                "source": ch.url or ch.source_path,
                "score": round(ch.score, 4),
                "content": ch.content,
            }
            for ch in chunks
        ],
    }


@app.post("/api/rag/ingest", dependencies=[Depends(_verify_bearer)])
async def api_rag_ingest(body: RAGIngestRequest) -> dict[str, Any]:
    core = WintermuteCore()
    report = core.ingest_docs(use_gpu=body.gpu_embed)
    return {
        "mode": report.mode,
        "indexed": report.indexed,
        "updated": report.updated,
        "skipped": report.skipped,
        "deleted": report.deleted,
        "chunks_added": report.chunks_added,
        "errors": report.errors,
        "duration_seconds": report.duration_seconds,
    }


@app.post("/api/rag/store-web", dependencies=[Depends(_verify_bearer)])
async def api_rag_store_web(body: StoreWebRequest) -> dict[str, Any]:
    core = WintermuteCore()
    res = await core.store_web(url=body.url, title=body.title, content=body.content)
    return {
        "url": res.url,
        "title": res.title,
        "archive_path": res.archive_path,
        "chunks_added": res.chunks_added,
        "deduplicated": res.deduplicated,
    }


if __name__ == "__main__":
    settings = get_settings()
    is_loopback = settings.api_host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and (
        not settings.api_bearer_token or settings.api_bearer_token == _DEFAULT_TOKEN
    ):
        raise SystemExit(
            "REFUSING TO START: API_HOST is non-loopback while API_BEARER_TOKEN is unset or default."
        )
    uvicorn.run(
        "api_mcp_server:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )
