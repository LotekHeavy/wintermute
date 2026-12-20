"""Remote REST API + Streamable-HTTP MCP server on Port 8082 (Bearer-protected)."""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from wintermute.client import LLMServerUnavailableError
from wintermute.config import get_settings
from wintermute.core import AgentTurnResult, ToolEvent, WintermuteCore
from wintermute.location import UserLocation
from wintermute.models import ModelSwitchInProgressError
from wintermute.rag.memory import DEFAULT_MEMORY_OWNER, normalize_owner
from wintermute.router import ForceMode, WebMode
from wintermute.sessions import SessionManager
from wintermute.tools.local_tools import ToolRegistry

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


async def _run_rss_sync_once(core: WintermuteCore) -> dict[str, Any]:
    """Run one incremental RSS-to-RAG sync + optional retention prune."""
    if not core.rss.list_feeds():
        return {"skipped": True}
    rss_cfg = core.settings.yaml_config.rss
    rep = await core.sync_rss_to_rag(limit_per_feed=rss_cfg.limit_per_feed)
    pruned = core.prune_rss_rag(rss_cfg.keep_days) if rss_cfg.keep_days > 0 else []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"[{ts}] [RSS Auto-Sync] feeds={rep.feeds_checked}, added={rep.items_added}, "
        f"skipped={rep.items_skipped}, pruned={len(pruned)}",
        flush=True,
    )
    if rep.errors:
        print(f"[{ts}] [RSS Auto-Sync] warnings={rep.errors}", flush=True)
    return {
        "skipped": False,
        "feeds": rep.feeds_checked,
        "added": rep.items_added,
        "skipped_items": rep.items_skipped,
        "pruned": len(pruned),
        "errors": rep.errors,
    }


async def _rss_auto_sync_loop(initial_delay_seconds: float = 15.0) -> None:
    """Periodically sync saved RSS feeds into local RAG on CPU."""
    await asyncio.sleep(initial_delay_seconds)
    while True:
        interval_min = 60
        try:
            core = WintermuteCore()
            interval_min = max(1, core.settings.yaml_config.rss.sync_interval_minutes)
            await _run_rss_sync_once(core)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] [RSS Auto-Sync] error={type(exc).__name__}: {exc}", flush=True)
        await asyncio.sleep(interval_min * 60)


async def _memory_prune_loop(initial_delay_seconds: float = 30.0) -> None:
    """Periodically prune stale or excess per-user memories."""
    await asyncio.sleep(initial_delay_seconds)
    while True:
        interval_hours = 24
        try:
            core = WintermuteCore()
            interval_hours = max(1, core.settings.yaml_config.memory.prune_interval_hours)
            rep = await asyncio.to_thread(core.prune_memories)
            if rep.ttl_deleted or rep.cap_deleted:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(
                    f"[{ts}] [Memory Prune] ttl_deleted={rep.ttl_deleted}, "
                    f"cap_deleted={rep.cap_deleted}, remaining={rep.remaining}",
                    flush=True,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] [Memory Prune] error={type(exc).__name__}: {exc}", flush=True)
        await asyncio.sleep(interval_hours * 3600)


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    sync_task: asyncio.Task[None] | None = None
    prune_task: asyncio.Task[None] | None = None
    async with mcp.session_manager.run():
        if settings.yaml_config.rss.auto_sync_enabled:
            sync_task = asyncio.create_task(_rss_auto_sync_loop())
        prune_task = asyncio.create_task(_memory_prune_loop())
        try:
            yield
        finally:
            for bg_task in (sync_task, prune_task):
                if bg_task is not None:
                    bg_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await bg_task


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
    use_memory: bool | None = None
    use_web: bool = False
    web_mode: WebMode | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=16384)
    enable_tools: bool | None = None
    session_id: str | None = None
    save_session: bool = False
    user_prompt: str | None = Field(default=None, max_length=4000)
    user_location: UserLocation | None = None
    stream: bool = True


class SaveSessionRequest(BaseModel):
    messages: list[dict[str, Any]]
    session_id: str | None = None
    title: str | None = None


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class RAGIngestRequest(BaseModel):
    gpu_embed: bool = False


class StoreWebRequest(BaseModel):
    url: str
    title: str | None = None
    content: str | None = None


class ModelSwitchRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=255)


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=600)
    category: str = Field(default="fact", max_length=32)
    importance: int = Field(default=3, ge=1, le=5)
    pinned: bool = False


class MemoryUpdateRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=600)
    category: str | None = Field(default=None, max_length=32)
    importance: int | None = Field(default=None, ge=1, le=5)
    pinned: bool | None = None


@app.get("/health", dependencies=[Depends(_verify_bearer)])
async def health() -> dict[str, Any]:
    core = WintermuteCore()
    return await core.health_status()


def _serialize_sources(result: AgentTurnResult) -> dict[str, list[dict[str, Any]]]:
    rag_sources: list[dict[str, Any]] = []
    seen_rag: set[str] = set()
    for ch in result.prepared.rag_chunks:
        src = ch.url or ch.source_path
        if src and src in seen_rag:
            continue
        if src:
            seen_rag.add(src)
        rag_sources.append(
            {
                "title": ch.title,
                "source": src,
                "score": round(ch.score, 4),
            }
        )
        if len(rag_sources) >= 8:
            break

    web_sources: list[dict[str, Any]] = []
    seen_web: set[str] = set()
    for w in result.web_results:
        if not w.url or w.url in seen_web:
            continue
        seen_web.add(w.url)
        web_sources.append({"title": w.title or w.url, "url": w.url})
        if len(web_sources) >= 8:
            break

    return {"rag": rag_sources, "web": web_sources}


def _resolve_user_context(
    core: WintermuteCore,
    x_wintermute_user: str | None,
    x_wintermute_role: str | None,
) -> tuple[SessionManager, bool]:
    role = (x_wintermute_role or "admin").strip().lower()
    is_admin = role == "admin"
    user = (x_wintermute_user or "").strip()
    if is_admin or not user:
        return core.sessions, is_admin
    try:
        return core.sessions.for_user(user), False
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_memory_owner(
    x_wintermute_user: str | None,
    x_wintermute_role: str | None,
) -> str:
    role = (x_wintermute_role or "admin").strip().lower()
    is_admin = role == "admin"
    user = (x_wintermute_user or "").strip()
    if is_admin or not user:
        return DEFAULT_MEMORY_OWNER
    try:
        return normalize_owner(user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat", dependencies=[Depends(_verify_bearer)])
async def api_chat(
    body: RemoteChatRequest,
    request: Request,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> Any:
    core = WintermuteCore()
    sess_mgr, is_admin = _resolve_user_context(
        core, x_wintermute_user, x_wintermute_role
    )
    memory_owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    resolved_web_mode: WebMode = (
        body.web_mode if body.web_mode is not None else ("on" if body.use_web else "off")
    )
    compacted_messages, _ = await core.compact_history_if_needed(body.messages)

    if not body.stream:
        try:
            result = await core.run_agent_turn(
                messages=compacted_messages,
                force_mode=body.mode,
                use_rag=body.use_rag,
                use_web=body.use_web,
                web_mode=resolved_web_mode,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                enable_tools=body.enable_tools,
                user_prompt=body.user_prompt,
                is_admin=is_admin,
                use_memory=body.use_memory,
                memory_owner=memory_owner,
                session_id=body.session_id,
                user_location=body.user_location,
            )
            effective_temp = (
                body.temperature
                if body.temperature is not None
                else result.prepared.decision.temperature
            )
            payload: dict[str, Any] = {
                "reply": result.content,
                "reasoning": result.reasoning,
                "mode": result.prepared.decision.mode,
                "reason": result.prepared.decision.reason,
                "temperature": effective_temp,
                "tool_events": [
                    {
                        "name": evt.name,
                        "arguments": evt.arguments,
                        "result_preview": evt.result_preview,
                    }
                    for evt in result.tool_events
                ],
                "sources": _serialize_sources(result),
                "ttft_ms": result.stats.ttft_ms,
                "tokens_per_second": round(result.stats.tokens_per_second, 2),
                "completion_tokens": result.stats.completion_tokens,
            }
            if body.save_session:
                updated_history = [
                    *body.messages,
                    {"role": "assistant", "content": result.content},
                ]
                saved = await core.save_chat_session(
                    messages=updated_history,
                    session_id=body.session_id,
                    session_manager=sess_mgr,
                )
                payload["session"] = {
                    "id": saved.id,
                    "title": saved.title,
                    "updated_at": saved.updated_at,
                }
            return payload
        except LLMServerUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def _sse() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        loop_thread_id = threading.get_ident()

        def _push(event: dict[str, Any]) -> None:
            if threading.get_ident() == loop_thread_id:
                queue.put_nowait(event)
            else:
                loop.call_soon_threadsafe(queue.put_nowait, event)

        def _on_status(msg: str) -> None:
            _push({"type": "status", "message": msg})

        def _on_tool_event(evt: ToolEvent) -> None:
            _push(
                {
                    "type": "tool_call",
                    "name": evt.name,
                    "arguments": evt.arguments,
                    "result_preview": evt.result_preview,
                }
            )

        def _on_reasoning_delta(chunk: str) -> None:
            _push({"type": "reasoning", "content": chunk})

        def _on_content_delta(chunk: str) -> None:
            _push({"type": "delta", "content": chunk})

        async def _worker() -> None:
            try:
                result = await core.run_agent_turn(
                    messages=compacted_messages,
                    force_mode=body.mode,
                    use_rag=body.use_rag,
                    use_web=body.use_web,
                    web_mode=resolved_web_mode,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    enable_tools=body.enable_tools,
                    on_tool_event=_on_tool_event,
                    on_status=_on_status,
                    on_content_delta=_on_content_delta,
                    on_reasoning_delta=_on_reasoning_delta,
                    user_prompt=body.user_prompt,
                    is_admin=is_admin,
                    use_memory=body.use_memory,
                    memory_owner=memory_owner,
                    session_id=body.session_id,
                    user_location=body.user_location,
                )
                effective_temp = (
                    body.temperature
                    if body.temperature is not None
                    else result.prepared.decision.temperature
                )
                await queue.put(
                    {
                        "type": "meta",
                        "mode": result.prepared.decision.mode,
                        "reason": result.prepared.decision.reason,
                        "temperature": effective_temp,
                    }
                )
                sources = _serialize_sources(result)
                if sources["rag"] or sources["web"]:
                    await queue.put({"type": "sources", **sources})
                await queue.put(
                    {
                        "type": "stats",
                        "ttft_ms": result.stats.ttft_ms,
                        "tps": round(result.stats.tokens_per_second, 2),
                        "completion_tokens": result.stats.completion_tokens,
                    }
                )
                if body.save_session:
                    updated_history = [
                        *body.messages,
                        {"role": "assistant", "content": result.content},
                    ]
                    saved = await core.save_chat_session(
                        messages=updated_history,
                        session_id=body.session_id,
                        session_manager=sess_mgr,
                    )
                    await queue.put(
                        {
                            "type": "session",
                            "id": saved.id,
                            "title": saved.title,
                            "updated_at": saved.updated_at,
                        }
                    )
            except asyncio.CancelledError:
                raise
            except LLMServerUnavailableError as exc:
                await queue.put({"type": "error", "detail": str(exc)})
            except Exception as exc:
                await queue.put(
                    {"type": "error", "detail": f"{type(exc).__name__}: {exc}"}
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                if await request.is_disconnected():
                    task.cancel()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/capabilities", dependencies=[Depends(_verify_bearer)])
async def api_capabilities() -> dict[str, Any]:
    core = WintermuteCore()
    cfg = core.settings.yaml_config
    tools_raw = ToolRegistry(core).openai_tools()
    tools = [
        {
            "name": str(t["function"]["name"]),
            "description": str(t["function"].get("description", "")),
        }
        for t in tools_raw
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    ]
    return {
        "model": core.get_active_model_name(),
        "active_model_id": core.models.get_active_filename(),
        "models": [m.to_dict() for m in core.list_models()],
        "model_switch": core.models.get_switch_state(),
        "ctx_size": core.settings.llama_ctx_size,
        "defaults": {
            "fast_temperature": cfg.router.fast_temperature,
            "think_temperature": cfg.router.think_temperature,
            "max_tokens": cfg.llm.max_tokens,
            "enable_tools": cfg.agent.enable_tools,
            "use_memory": cfg.memory.enabled,
        },
        "modes": ["auto", "fast", "think"],
        "web_modes": ["off", "auto", "on"],
        "tools": tools,
        "mcp_servers": [
            {"name": s.name, "enabled": s.enabled} for s in cfg.mcp_servers
        ],
    }


@app.get("/api/models", dependencies=[Depends(_verify_bearer)])
async def api_list_models() -> dict[str, Any]:
    core = WintermuteCore()
    return {
        "active_model": core.get_active_model_name(),
        "active_model_id": core.models.get_active_filename(),
        "models": [m.to_dict() for m in core.list_models()],
        "model_switch": core.models.get_switch_state(),
    }


@app.post("/api/model/switch", dependencies=[Depends(_verify_bearer)])
async def api_switch_model(
    body: ModelSwitchRequest,
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    if x_wintermute_role is not None and x_wintermute_role.strip().lower() != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin-Berechtigung erforderlich",
        )
    core = WintermuteCore()
    try:
        switched = await core.switch_model(body.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelSwitchInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "ok": True,
        "active_model": switched.name,
        "active_model_id": switched.id,
        "model": switched.to_dict(),
        "models": [m.to_dict() for m in core.list_models()],
    }


@app.get("/api/sessions", dependencies=[Depends(_verify_bearer)])
async def api_list_sessions(
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    sess_mgr, _ = _resolve_user_context(core, x_wintermute_user, x_wintermute_role)
    summaries = sess_mgr.list_sessions()
    return {
        "sessions": [
            {
                "id": s.id,
                "title": s.title,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "message_count": s.message_count,
            }
            for s in summaries
        ]
    }


@app.get("/api/sessions/{session_id}", dependencies=[Depends(_verify_bearer)])
async def api_get_session(
    session_id: str,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    sess_mgr, _ = _resolve_user_context(core, x_wintermute_user, x_wintermute_role)
    try:
        sess = sess_mgr.load_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "id": sess.id,
        "title": sess.title,
        "created_at": sess.created_at,
        "updated_at": sess.updated_at,
        "messages": sess.messages,
    }


@app.post("/api/sessions", dependencies=[Depends(_verify_bearer)])
async def api_save_session(
    body: SaveSessionRequest,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    sess_mgr, _ = _resolve_user_context(core, x_wintermute_user, x_wintermute_role)
    try:
        sess = await core.save_chat_session(
            messages=body.messages,
            session_id=body.session_id,
            title=body.title,
            session_manager=sess_mgr,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": sess.id,
        "title": sess.title,
        "created_at": sess.created_at,
        "updated_at": sess.updated_at,
        "messages": sess.messages,
    }


@app.patch("/api/sessions/{session_id}", dependencies=[Depends(_verify_bearer)])
async def api_rename_session(
    session_id: str,
    body: RenameSessionRequest,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    sess_mgr, _ = _resolve_user_context(core, x_wintermute_user, x_wintermute_role)
    try:
        existing = sess_mgr.load_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    updated = sess_mgr.save_session(
        messages=existing.messages,
        session_id=existing.id,
        title=body.title.strip(),
    )
    return {
        "id": updated.id,
        "title": updated.title,
        "created_at": updated.created_at,
        "updated_at": updated.updated_at,
        "message_count": len(updated.messages),
    }


@app.delete("/api/sessions/{session_id}", dependencies=[Depends(_verify_bearer)])
async def api_delete_session(
    session_id: str,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    sess_mgr, _ = _resolve_user_context(core, x_wintermute_user, x_wintermute_role)
    try:
        deleted = sess_mgr.delete_sessions([session_id])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Chat session not found: {session_id}"
        )
    return {"deleted": deleted[0]}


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


@app.get("/api/memory", dependencies=[Depends(_verify_bearer)])
async def api_list_memories(
    q: str | None = None,
    limit: int = 200,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    items = core.list_memories(owner=owner, limit=limit, query=q)
    return {
        "memories": [m.to_dict() for m in items],
        "stats": core.memory_stats(owner=owner),
    }


@app.post("/api/memory", dependencies=[Depends(_verify_bearer)])
async def api_add_memory(
    body: MemoryCreateRequest,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    try:
        item, dedup = core.add_memory(
            owner=owner,
            content=body.content,
            category=body.category,
            importance=body.importance,
            pinned=body.pinned,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"memory": item.to_dict(), "deduplicated": dedup}


@app.patch("/api/memory/{memory_id}", dependencies=[Depends(_verify_bearer)])
async def api_update_memory(
    memory_id: int,
    body: MemoryUpdateRequest,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    try:
        item = core.update_memory(
            owner=owner,
            memory_id=memory_id,
            content=body.content,
            category=body.category,
            importance=body.importance,
            pinned=body.pinned,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"memory": item.to_dict()}


@app.delete("/api/memory/{memory_id}", dependencies=[Depends(_verify_bearer)])
async def api_delete_memory(
    memory_id: int,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    if not core.delete_memory(owner=owner, memory_id=memory_id):
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found")
    return {"deleted": memory_id}


@app.delete("/api/memory", dependencies=[Depends(_verify_bearer)])
async def api_clear_memories(
    include_pinned: bool = False,
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    deleted_count = core.clear_memories(owner=owner, include_pinned=include_pinned)
    return {"deleted_count": deleted_count}


@app.post("/api/memory/prune", dependencies=[Depends(_verify_bearer)])
async def api_prune_memories(
    x_wintermute_user: str | None = Header(default=None),
    x_wintermute_role: str | None = Header(default=None),
) -> dict[str, Any]:
    core = WintermuteCore()
    owner = _resolve_memory_owner(x_wintermute_user, x_wintermute_role)
    return core.prune_memories(owner=owner).to_dict()


if __name__ == "__main__":
    settings = get_settings()
    is_loopback = settings.api_host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and (
        not settings.api_bearer_token or settings.api_bearer_token == _DEFAULT_TOKEN
    ):
        raise SystemExit(
            "REFUSING TO START: API_HOST is non-loopback while API_BEARER_TOKEN is unset or default."
        )
    uvicorn_kwargs: dict[str, Any] = {
        "host": settings.api_host,
        "port": settings.api_port,
        "log_level": settings.log_level.lower(),
    }
    if settings.api_ssl_certfile.strip() and settings.api_ssl_keyfile.strip():
        uvicorn_kwargs["ssl_certfile"] = settings.api_ssl_certfile.strip()
        uvicorn_kwargs["ssl_keyfile"] = settings.api_ssl_keyfile.strip()
    uvicorn.run("api_mcp_server:app", **uvicorn_kwargs)
