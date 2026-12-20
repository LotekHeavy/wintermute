"""Shared Wintermute core orchestrator used by CLI, VS Code Proxy, and API/MCP server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from wintermute.client import (
    ChatChunk,
    LLMServerUnavailableError,
    StreamStats,
    WintermuteLLMClient,
)
from wintermute.config import Settings, get_settings
from wintermute.location import (
    UserLocation,
    enrich_user_location,
    format_location_context,
)
from wintermute.mcp_ext_client import ExternalMCPManager
from wintermute.models import ModelInfo, ModelManager, ModelSwitchInProgressError
from wintermute.rag.db import (
    add_tags_to_documents,
    delete_documents_by_ids,
    delete_documents_by_tag,
    get_db_stats,
    list_documents,
    list_tags,
    prune_rss_documents,
)
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.indexer import DocumentIndexer, IngestReport, retag_existing_documents
from wintermute.rag.memory import (
    DEFAULT_MEMORY_OWNER,
    MemoryItem,
    MemoryPruneReport,
    MemoryStore,
    format_memory_context,
    schedule_memory_extraction,
)
from wintermute.rag.resource_ingest import ResourceIngestReport, WebResourceIngestor
from wintermute.rag.retriever import HybridRetriever, RetrievedChunk, format_rag_context
from wintermute.rag.rss_ingest import RSSIngestor, RSSSyncReport
from wintermute.rag.web_ingest import WebIngestor, WebIngestResult
from wintermute.router import ForceMode, HeuristicRouter, RouteDecision, WebMode, should_use_web
from wintermute.sanitizer import sanitize_messages
from wintermute.sessions import ChatSession, SessionManager
from wintermute.skills import SkillManager
from wintermute.tool_router import ToolRouter
from wintermute.tools.local_tools import ToolRegistry
from wintermute.tools.rss import RSSFeedManager
from wintermute.tools.web_search import WebSearchResult, search_web


@dataclass(slots=True)
class PreparedTurn:
    """Prepared messages, routing decision, and retrieved context for a turn."""

    messages: list[dict[str, Any]]
    decision: RouteDecision
    rag_chunks: list[RetrievedChunk]
    web_results: list[WebSearchResult]
    memory_items: list[MemoryItem] = field(default_factory=list)


@dataclass(slots=True)
class ToolEvent:
    """Record of a single autonomous tool invocation."""

    name: str
    arguments: dict[str, Any]
    result_preview: str


@dataclass(slots=True)
class AgentTurnResult:
    """Complete result of an autonomous agent turn."""

    prepared: PreparedTurn
    content: str
    reasoning: str
    stats: StreamStats
    tool_events: list[ToolEvent] = field(default_factory=list)
    web_results: list[WebSearchResult] = field(default_factory=list)


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
    return ""


def _extract_previous_user_text(messages: list[dict[str, Any]]) -> str:
    seen_last = False
    for msg in reversed(messages):
        if msg.get("role") == "user":
            if not seen_last:
                seen_last = True
                continue
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
    return ""


def _format_web_context(results: list[WebSearchResult]) -> str:
    if not results:
        return ""
    lines = ["[Web Search Results]"]
    for idx, res in enumerate(results, start=1):
        lines.append(f"({idx}) {res.title} ({res.url}):\n{res.snippet}")
    return "\n\n".join(lines)


def _extract_tool_sources(
    fn_name: str, result_str: str
) -> tuple[list[WebSearchResult], list[RetrievedChunk]]:
    """Extract normalized web URLs and RAG chunks from any tool JSON result."""
    try:
        data = json.loads(result_str)
    except Exception:
        return [], []

    web_out: list[WebSearchResult] = []
    rag_out: list[RetrievedChunk] = []

    if fn_name == "web_search" and isinstance(data, list):
        for h in data:
            if isinstance(h, dict) and h.get("url"):
                web_out.append(
                    WebSearchResult(
                        title=str(h.get("title") or h.get("url")),
                        url=str(h["url"]),
                        snippet=str(h.get("snippet") or ""),
                    )
                )
    elif fn_name == "search_local_rag" and isinstance(data, list):
        for idx, ch in enumerate(data, start=1):
            if isinstance(ch, dict) and (ch.get("source") or ch.get("title")):
                src = str(ch.get("source") or ch.get("title") or "")
                rag_out.append(
                    RetrievedChunk(
                        chunk_id=idx,
                        source_type="web" if src.startswith(("http://", "https://")) else "file",
                        title=str(ch.get("title") or src),
                        source_path=src,
                        url=src if src.startswith(("http://", "https://")) else "",
                        section="",
                        content=str(ch.get("content") or ""),
                        score=float(ch.get("score") or 0.0),
                    )
                )
    elif fn_name == "fetch_webpage" and isinstance(data, dict) and data.get("url"):
        web_out.append(
            WebSearchResult(
                title=str(data.get("title") or data["url"]),
                url=str(data["url"]),
                snippet="",
            )
        )
    elif fn_name == "wikipedia" and isinstance(data, dict) and data.get("found") and data.get("url"):
        web_out.append(
            WebSearchResult(
                title=f"Wikipedia: {data.get('title') or data['url']}",
                url=str(data["url"]),
                snippet="",
            )
        )
    elif fn_name == "swiss_gov_news" and isinstance(data, dict):
        for item in (data.get("items") or [])[:4]:
            if isinstance(item, dict) and item.get("url"):
                web_out.append(
                    WebSearchResult(
                        title=str(item.get("title") or "Bund Medienmitteilung"),
                        url=str(item["url"]),
                        snippet="",
                    )
                )
    elif fn_name == "swiss_geo" and isinstance(data, dict):
        results = data.get("results") or []
        if results and isinstance(results[0], dict) and results[0].get("map_url"):
            web_out.append(
                WebSearchResult(
                    title=f"swisstopo: {results[0].get('label') or 'Karte'}",
                    url=str(results[0]["map_url"]),
                    snippet="",
                )
            )
        elif data.get("map_url"):
            web_out.append(
                WebSearchResult(
                    title="swisstopo Karte",
                    url=str(data["map_url"]),
                    snippet="",
                )
            )
    elif fn_name == "swiss_directory" and isinstance(data, dict):
        for item in (data.get("results") or [])[:3]:
            if isinstance(item, dict) and item.get("url"):
                web_out.append(
                    WebSearchResult(
                        title=f"search.ch: {item.get('title') or item['url']}",
                        url=str(item["url"]),
                        snippet="",
                    )
                )
    elif fn_name == "swiss_company" and isinstance(data, dict):
        for comp in (data.get("companies") or [])[:3]:
            if isinstance(comp, dict) and comp.get("zefix_url"):
                web_out.append(
                    WebSearchResult(
                        title=f"Zefix: {comp.get('name') or comp.get('uid') or 'Eintrag'}",
                        url=str(comp["zefix_url"]),
                        snippet="",
                    )
                )
    elif fn_name == "fetch_rss_feeds" and isinstance(data, dict):
        for fd in data.get("feeds") or []:
            if not isinstance(fd, dict):
                continue
            for it in (fd.get("items") or [])[:2]:
                if isinstance(it, dict) and it.get("link"):
                    web_out.append(
                        WebSearchResult(
                            title=str(it.get("title") or fd.get("name") or "RSS"),
                            url=str(it["link"]),
                            snippet="",
                        )
                    )
                    if len(web_out) >= 3:
                        break
            if len(web_out) >= 3:
                break
    elif fn_name == "swiss_transport" and isinstance(data, dict) and data.get("ok"):
        web_out.append(
            WebSearchResult(
                title="SBB / transport.opendata.ch",
                url="https://transport.opendata.ch",
                snippet="",
            )
        )
    elif fn_name == "get_weather" and isinstance(data, dict) and data.get("ok"):
        loc = str(data.get("location") or "Wetter")
        web_out.append(
            WebSearchResult(
                title=f"Open-Meteo ({loc})",
                url="https://open-meteo.com",
                snippet="",
            )
        )

    return web_out, rag_out


class WintermuteCore:
    """Single shared core for all Wintermute interfaces."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.router = HeuristicRouter(self.settings.yaml_config.router)
        self.llm = WintermuteLLMClient(
            base_url=self.settings.llama_base_url,
            llm_config=self.settings.yaml_config.llm,
        )
        self.embedder = EmbeddingEngine(
            model_name=self.settings.yaml_config.rag.embedding_model,
            cache_dir=self.settings.rag_cache_dir,
        )
        self.retriever = HybridRetriever(self.settings, self.embedder)
        self.memory = MemoryStore(self.settings, self.embedder)
        self.indexer = DocumentIndexer(self.settings, self.embedder)
        self.web_ingestor = WebIngestor(self.settings, self.embedder)
        self.resource_ingestor = WebResourceIngestor(
            self.settings, self.indexer, self.web_ingestor
        )
        self.mcp_manager = ExternalMCPManager(self.settings.yaml_config.mcp_servers)
        self.sessions = SessionManager(self.settings.chats_dir)
        self.rss = RSSFeedManager(self.settings.data_dir / "rss_feeds.json")
        self.rss_ingestor = RSSIngestor(self.settings, self.embedder, self.rss)
        self.skills = SkillManager(
            builtin_dir=self.settings.builtin_skills_dir,
            local_dir=self.settings.local_skills_dir,
            state_file=self.settings.skills_state_path,
        )
        self.models = ModelManager(self.settings)
        self.tool_router = ToolRouter(
            embedder=self.embedder,
            semantic_enabled=self.settings.yaml_config.agent.semantic_tool_routing,
        )

    def list_models(self) -> list[ModelInfo]:
        """Return all discovered GGUF models with default and active status."""
        return self.models.list_models()

    def get_active_model_name(self) -> str:
        """Return the display name of the active GGUF model."""
        return self.models.get_active_display_name()

    async def switch_model(self, model_id: str) -> ModelInfo:
        """Switch the active LLM model by restarting llama-server.exe."""
        return await self.models.switch_model(model_id)

    async def prepare_turn(
        self,
        messages: list[dict[str, Any]],
        force_mode: ForceMode = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: WebMode | None = None,
        rag_top_k: int | None = None,
        on_status: Callable[[str], None] | None = None,
        extra_skills: list[str] | None = None,
        user_prompt: str | None = None,
        is_admin: bool = True,
        tools_enabled: bool = False,
        use_memory: bool | None = None,
        memory_owner: str = DEFAULT_MEMORY_OWNER,
        user_location: UserLocation | None = None,
    ) -> PreparedTurn:
        """Sanitize history, route fast/think, and optionally inject RAG/Web/Memory context."""
        sanitized = sanitize_messages(messages)
        user_query = _extract_last_user_text(sanitized)
        decision = self.router.route(
            prompt=user_query, messages=sanitized, force_mode=force_mode
        )

        rag_chunks: list[RetrievedChunk] = []
        web_results: list[WebSearchResult] = []
        memory_items: list[MemoryItem] = []
        context_blocks: list[str] = []

        mem_cfg = self.settings.yaml_config.memory
        memory_on = mem_cfg.enabled if use_memory is None else use_memory
        memory_block = ""
        if memory_on and user_query:
            memory_items = await asyncio.to_thread(
                self.memory.search, memory_owner, user_query
            )
            memory_block = format_memory_context(
                memory_items, max_chars=mem_cfg.max_context_chars
            )

        if use_rag and user_query:
            if on_status is not None:
                on_status("RAG MATRIX :: querying local index...")
            rag_chunks = await asyncio.to_thread(
                self.retriever.search, user_query, rag_top_k
            )
            rag_block = format_rag_context(rag_chunks)
            if rag_block:
                context_blocks.append(rag_block)

        resolved_web_mode: WebMode = web_mode if web_mode is not None else ("on" if use_web else "off")
        do_web = resolved_web_mode == "on" or (
            resolved_web_mode == "auto" and not tools_enabled and should_use_web(user_query)
        )
        if do_web and user_query:
            if on_status is not None:
                on_status("NET UPLINK :: scanning public sources...")
            web_results = await search_web(
                user_query, config=self.settings.yaml_config.web
            )
            web_block = _format_web_context(web_results)
            if web_block:
                context_blocks.append(web_block)

        resolved_location = await enrich_user_location(
            user_location,
            user_agent=self.settings.yaml_config.web.user_agent,
        )
        location_line = format_location_context(resolved_location)

        now_local = datetime.now().astimezone()
        tz_label = now_local.tzname() or "CET"
        runtime_line = (
            f"[Runtime Context] Local date/time: {now_local.strftime('%A, %d.%m.%Y %H:%M')} ({tz_label}). "
            f"{location_line}\n"
            "[Tool Routing] Choose and combine relevant tools automatically without waiting for the user to name them. "
            "You may call multiple tools in parallel in a single turn when a question spans multiple domains (e.g. weather + SBB transport). "
            "Prefer specialized tools over generic web_search: swiss_transport (SBB/ÖV), "
            "swiss_geo (swisstopo/coordinates/elevation), swiss_directory (search.ch phone/address), "
            "swiss_company (Zefix register), swiss_gov_news (Bundesrat/Bund press releases), "
            "wikipedia (encyclopedia), get_weather (forecast), "
            "fetch_rss_feeds (news), search_local_rag (local docs), or mcp__* tools (e.g. Swiss law). "
            "Fall back to web_search if a specialized tool fails, returns empty, or is rate-limited.\n"
            "[Citations] Whenever you use tool results, RAG documents, or web search results, cite the source briefly (e.g. document title or Markdown link). Never invent URLs when answering from general knowledge.\n"
            "[Formatting] Use plain Unicode symbols (→, ≈, ≤, ≥, °C, ×) in normal prose instead of LaTeX $...$ math delimiters; reserve LaTeX only for complex equations."
        )
        saved_feeds = self.rss.list_feeds()
        if saved_feeds:
            feed_names = ", ".join(f["name"] for f in saved_feeds)
            runtime_line += (
                f"\nSaved RSS feeds: {feed_names}. "
                "Prefer fetch_rss_feeds for breaking/live items or search_local_rag(tag='rss') for synced feed history."
            )
        try:
            rag_tags = list_tags(self.settings.rag_db_path)
        except Exception:
            rag_tags = []
        if rag_tags:
            top_tags = ", ".join(
                f"{t['tag']} ({t['count']})" for t in rag_tags[:15] if t.get("tag")
            )
            if top_tags:
                runtime_line += (
                    f"\nLocal RAG tags: {top_tags}. Use search_local_rag when relevant."
                )
        sys_parts: list[str] = []
        base_prompt = (
            self.settings.effective_system_prompt
            if is_admin
            else self.settings.yaml_config.llm.system_prompt.strip()
        )
        if base_prompt:
            sys_parts.append(base_prompt)
        if user_prompt and user_prompt.strip():
            sys_parts.append(f"[User Instructions]\n{user_prompt.strip()}")
        if memory_block:
            sys_parts.append(
                "Known user context from previous chats (use naturally when relevant; "
                "do not fabricate or mention this block unless asked):\n\n"
                f"{memory_block}"
            )
        sys_parts.append(runtime_line)
        skills_block = self.skills.render_skills_prompt(extra_names=extra_skills)
        if skills_block:
            sys_parts.append(skills_block)
        if context_blocks:
            joined = "\n\n".join(context_blocks)
            sys_parts.append(
                "Use the following verified context when relevant and cite sources:\n\n"
                f"{joined}"
            )

        if sys_parts:
            combined_sys = "\n\n".join(sys_parts)
            if sanitized and sanitized[0].get("role") == "system":
                existing_sys = str(sanitized[0].get("content", "")).strip()
                if base_prompt and base_prompt in existing_sys:
                    if context_blocks:
                        sanitized[0] = {
                            **sanitized[0],
                            "content": f"{existing_sys}\n\n{sys_parts[-1]}",
                        }
                elif existing_sys:
                    sanitized[0] = {
                        **sanitized[0],
                        "content": f"{combined_sys}\n\n{existing_sys}",
                    }
                else:
                    sanitized[0] = {**sanitized[0], "content": combined_sys}
            else:
                sanitized = [
                    {"role": "system", "content": combined_sys},
                    *sanitized,
                ]

        return PreparedTurn(
            messages=sanitized,
            decision=decision,
            rag_chunks=rag_chunks,
            web_results=web_results,
            memory_items=memory_items,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        force_mode: ForceMode = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: WebMode | None = None,
        rag_top_k: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_skills: list[str] | None = None,
        use_memory: bool | None = None,
        memory_owner: str = DEFAULT_MEMORY_OWNER,
        user_location: UserLocation | None = None,
    ) -> tuple[PreparedTurn, AsyncIterator[ChatChunk]]:
        """Prepare turn and return (PreparedTurn, async chunk stream)."""
        prepared = await self.prepare_turn(
            messages=messages,
            force_mode=force_mode,
            use_rag=use_rag,
            use_web=use_web,
            web_mode=web_mode,
            rag_top_k=rag_top_k,
            extra_skills=extra_skills,
            use_memory=use_memory,
            memory_owner=memory_owner,
            user_location=user_location,
        )
        stream = self.llm.stream_chat(
            messages=prepared.messages,
            decision=prepared.decision,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return prepared, stream

    async def chat(
        self,
        messages: list[dict[str, Any]],
        force_mode: ForceMode = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: WebMode | None = None,
        rag_top_k: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        use_memory: bool | None = None,
        memory_owner: str = DEFAULT_MEMORY_OWNER,
        session_id: str | None = None,
        auto_extract_memory: bool = True,
    ) -> tuple[PreparedTurn, str, str, StreamStats]:
        """Run a complete non-streaming chat turn."""
        prepared = await self.prepare_turn(
            messages=messages,
            force_mode=force_mode,
            use_rag=use_rag,
            use_web=use_web,
            web_mode=web_mode,
            rag_top_k=rag_top_k,
            use_memory=use_memory,
            memory_owner=memory_owner,
            user_location=user_location,
        )
        content, reasoning, stats = await self.llm.chat(
            messages=prepared.messages,
            decision=prepared.decision,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        mem_cfg = self.settings.yaml_config.memory
        memory_on = mem_cfg.enabled if use_memory is None else use_memory
        if memory_on and auto_extract_memory and mem_cfg.auto_extract and content.strip():
            self.schedule_memory_extraction(
                owner=memory_owner,
                user_text=_extract_last_user_text(messages),
                assistant_text=content,
                session_id=session_id or "",
            )
        return prepared, content, reasoning, stats

    def query_rag(
        self, query: str, top_k: int | None = None, tag: str | None = None
    ) -> list[RetrievedChunk]:
        """Query the local Hybrid RAG database, optionally filtered by tag."""
        return self.retriever.search(query=query, top_k=top_k, tag=tag)

    def ingest_docs(
        self, use_gpu: bool = False, docs_dir: Path | None = None
    ) -> IngestReport:
        """Index documents from D:\\Wintermute\\docs."""
        return self.indexer.ingest(use_gpu=use_gpu, docs_dir=docs_dir)

    async def store_web(
        self,
        url: str,
        title: str | None = None,
        content: str | None = None,
        use_browser: bool = False,
    ) -> WebIngestResult:
        """Fetch/store a web page into local RAG."""
        return await self.web_ingestor.store_url(
            url=url, title=title, content=content, use_browser=use_browser
        )

    async def store_web_crawl(
        self,
        url: str,
        depth: int = 0,
        max_pages: int = 15,
        use_browser: bool = False,
    ) -> tuple[list[WebIngestResult], list[str]]:
        """Fetch/store a URL and optional internal links up to depth 1."""
        return await self.web_ingestor.store_url_crawl(
            url=url, depth=depth, max_pages=max_pages, use_browser=use_browser
        )

    def list_rag_documents(self, tag: str | None = None) -> list[dict[str, Any]]:
        """List documents and web pages stored in local RAG, optionally filtered by tag."""
        return list_documents(self.settings.rag_db_path, tag=tag)

    def list_rag_tags(self) -> list[dict[str, Any]]:
        """List all RAG tags with document counts."""
        return list_tags(self.settings.rag_db_path)

    def add_rag_tags(self, doc_ids: list[int], tags: list[str]) -> list[dict[str, Any]]:
        """Add manual tags to existing RAG documents by ID."""
        return add_tags_to_documents(self.settings.rag_db_path, doc_ids, tags)

    def delete_rag_documents(self, doc_ids: list[int]) -> list[int]:
        """Delete one or more documents from local RAG by ID."""
        return delete_documents_by_ids(self.settings.rag_db_path, doc_ids)

    def delete_rag_by_tag(self, tag: str) -> list[int]:
        """Delete all documents in local RAG matching the given tag."""
        return delete_documents_by_tag(self.settings.rag_db_path, tag)

    def retag_rag_documents(self) -> dict[str, int]:
        """Re-apply automatic tagging rules to all existing RAG documents."""
        return retag_existing_documents(self.settings)

    async def sync_rss_to_rag(
        self, feed_name: str | None = None, limit_per_feed: int = 30
    ) -> RSSSyncReport:
        """Fetch saved RSS/Atom feeds and index new items into local RAG."""
        return await self.rss_ingestor.sync_feeds(
            feed_name=feed_name, limit_per_feed=limit_per_feed
        )

    def prune_rss_rag(self, keep_days: int) -> list[int]:
        """Delete synced RSS items older than keep_days from local RAG."""
        return prune_rss_documents(self.settings.rag_db_path, keep_days)

    def list_memories(
        self,
        owner: str = DEFAULT_MEMORY_OWNER,
        limit: int = 200,
        query: str | None = None,
    ) -> list[MemoryItem]:
        """List or search stored memories for an owner."""
        return self.memory.list_memories(owner=owner, limit=limit, query=query)

    def add_memory(
        self,
        owner: str = DEFAULT_MEMORY_OWNER,
        content: str = "",
        category: str = "fact",
        importance: int = 3,
        pinned: bool = False,
        source_session_id: str = "",
    ) -> tuple[MemoryItem, bool]:
        """Add or deduplicate a memory item for an owner."""
        return self.memory.add_memory(
            owner=owner,
            content=content,
            category=category,
            importance=importance,
            pinned=pinned,
            source_session_id=source_session_id,
        )

    def update_memory(
        self,
        owner: str,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        pinned: bool | None = None,
    ) -> MemoryItem:
        """Update an existing memory item owned by owner."""
        return self.memory.update_memory(
            owner=owner,
            memory_id=memory_id,
            content=content,
            category=category,
            importance=importance,
            pinned=pinned,
        )

    def delete_memory(self, owner: str, memory_id: int) -> bool:
        """Delete a single memory item owned by owner."""
        return self.memory.delete_memory(owner=owner, memory_id=memory_id)

    def clear_memories(
        self, owner: str = DEFAULT_MEMORY_OWNER, include_pinned: bool = False
    ) -> int:
        """Delete all (or only unpinned) memories for owner."""
        return self.memory.clear_memories(owner=owner, include_pinned=include_pinned)

    def prune_memories(
        self,
        owner: str | None = None,
        ttl_days: int | None = None,
        max_per_user: int | None = None,
    ) -> MemoryPruneReport:
        """Run TTL + hard-cap pruning on stored memories."""
        return self.memory.prune(
            owner=owner, ttl_days=ttl_days, max_per_user=max_per_user
        )

    def memory_stats(self, owner: str | None = None) -> dict[str, Any]:
        """Return memory DB statistics."""
        return self.memory.get_stats(owner=owner)

    def schedule_memory_extraction(
        self,
        owner: str,
        user_text: str,
        assistant_text: str,
        session_id: str = "",
    ) -> asyncio.Task[Any] | None:
        """Schedule asynchronous post-turn memory extraction."""
        return schedule_memory_extraction(
            store=self.memory,
            llm=self.llm,
            router=self.router,
            owner=owner,
            user_text=user_text,
            assistant_text=assistant_text,
            session_id=session_id,
            cfg=self.settings.yaml_config.memory,
        )

    async def refresh_web_rag(
        self, doc_ids: list[int] | None = None, use_browser: bool = False
    ) -> dict[str, Any]:
        """Manually refresh stored web URLs in local RAG."""
        return await self.web_ingestor.refresh_web_documents(
            doc_ids=doc_ids, use_browser=use_browser
        )

    async def ingest_web_resources(
        self,
        url: str,
        extensions: list[str] | None = None,
        max_files: int | None = None,
        use_gpu: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> ResourceIngestReport:
        """Download files/archives from URL, extract archives safely, and index into RAG."""
        return await self.resource_ingestor.ingest_url(
            url=url,
            extensions=extensions,
            max_files=max_files,
            use_gpu=use_gpu,
            on_progress=on_progress,
        )

    async def generate_chat_title(self, messages: list[dict[str, Any]]) -> str:
        """Generate a concise 3-6 word chat title via LLM, with 0-ms fallback."""
        fallback = SessionManager.generate_fallback_title(messages)
        snippet_parts: list[str] = []
        for msg in sanitize_messages(messages)[:4]:
            role = msg.get("role", "")
            if role in ("user", "assistant"):
                text = str(msg.get("content", "")).strip()
                if text:
                    snippet_parts.append(f"{role}: {text[:300]}")
        if not snippet_parts:
            return fallback

        title_prompt = [
            {
                "role": "system",
                "content": (
                    "Generate a concise 3 to 6 word title for this conversation in the same language. "
                    "Output ONLY the plain title, without quotes or punctuation."
                ),
            },
            {"role": "user", "content": "\n".join(snippet_parts)},
        ]
        decision = self.router.route("", force_mode="fast")
        try:
            raw_title, _, _ = await self.llm.chat(
                messages=title_prompt, decision=decision, max_tokens=24
            )
            cleaned = raw_title.strip().strip('"\'.,:;!?')
            cleaned = " ".join(cleaned.splitlines()[0].split()) if cleaned else ""
            if 2 <= len(cleaned) <= 64:
                return cleaned
        except Exception:
            pass
        return fallback

    async def save_chat_session(
        self,
        messages: list[dict[str, Any]],
        session_id: str | None = None,
        title: str | None = None,
        session_manager: SessionManager | None = None,
    ) -> ChatSession:
        """Save or update a chat session, auto-generating a title when omitted."""
        target_sessions = session_manager or self.sessions
        resolved_title = title.strip() if title and title.strip() else None
        if resolved_title is None:
            if session_id:
                try:
                    existing = target_sessions.load_session(session_id)
                    resolved_title = existing.title
                except FileNotFoundError:
                    resolved_title = await self.generate_chat_title(messages)
            else:
                resolved_title = await self.generate_chat_title(messages)
        return target_sessions.save_session(
            messages=messages, session_id=session_id, title=resolved_title
        )

    async def health_status(self) -> dict[str, Any]:
        """Return aggregated health status for llama-server, RAG DB, and external MCP."""
        llm_health, mcp_health = await asyncio.gather(
            self.llm.health(),
            self.mcp_manager.check_health(),
        )
        rag_stats = get_db_stats(self.settings.rag_db_path)
        memory_stats = self.memory_stats()
        return {
            "llm": llm_health,
            "rag": rag_stats,
            "memory": memory_stats,
            "mcp": mcp_health,
            "active_model": self.models.get_active_display_name(),
            "active_model_id": self.models.get_active_filename(),
            "model_switch": self.models.get_switch_state(),
        }

    async def compact_history_if_needed(
        self, history: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Summarize older turns when estimated tokens exceed auto_compact_threshold."""
        if len(history) <= 6:
            return history, False
        slot_ctx = max(
            1, self.settings.llama_ctx_size // max(1, self.settings.llama_parallel)
        )
        threshold = int(
            slot_ctx * self.settings.yaml_config.agent.auto_compact_threshold
        )
        est_tokens = sum(len(str(m.get("content", ""))) for m in history) // 4
        if est_tokens < threshold:
            return history, False

        older = sanitize_messages(history[:-4])
        recent = list(history[-4:])
        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "Summarize the following earlier conversation turns concisely "
                    "(key facts, decisions, file paths, and open tasks) in bullet points."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(older, ensure_ascii=False)[:12000],
            },
        ]
        decision = self.router.route("", force_mode="fast")
        try:
            summary, _, _ = await self.llm.chat(
                messages=summary_prompt, decision=decision, max_tokens=512
            )
        except Exception:
            return history, False

        compacted = [
            {
                "role": "system",
                "content": f"[Conversation Summary]\n{summary.strip()}",
            },
            *recent,
        ]
        return compacted, True

    async def run_agent_turn(
        self,
        messages: list[dict[str, Any]],
        force_mode: ForceMode = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: WebMode | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_tools: bool | None = None,
        on_tool_event: Callable[[ToolEvent], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_content_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        extra_skills: list[str] | None = None,
        user_prompt: str | None = None,
        is_admin: bool = True,
        use_memory: bool | None = None,
        memory_owner: str = DEFAULT_MEMORY_OWNER,
        session_id: str | None = None,
        auto_extract_memory: bool = True,
        user_location: UserLocation | None = None,
    ) -> AgentTurnResult:
        """Run a streaming, LLM-agnostic OpenAI tool-calling turn with plain-chat fallback."""
        agent_cfg = self.settings.yaml_config.agent
        mem_cfg = self.settings.yaml_config.memory
        memory_on = mem_cfg.enabled if use_memory is None else use_memory
        tools_enabled = (
            agent_cfg.enable_tools if enable_tools is None else enable_tools
        )
        prepared = await self.prepare_turn(
            messages=messages,
            force_mode=force_mode,
            use_rag=use_rag,
            use_web=use_web,
            web_mode=web_mode,
            on_status=on_status,
            extra_skills=extra_skills,
            user_prompt=user_prompt,
            is_admin=is_admin,
            tools_enabled=tools_enabled,
            use_memory=memory_on,
            memory_owner=memory_owner,
            user_location=user_location,
        )

        def _finalize(res: AgentTurnResult) -> AgentTurnResult:
            if (
                memory_on
                and auto_extract_memory
                and mem_cfg.auto_extract
                and res.content.strip()
            ):
                self.schedule_memory_extraction(
                    owner=memory_owner,
                    user_text=_extract_last_user_text(messages),
                    assistant_text=res.content,
                    session_id=session_id or "",
                )
            return res

        async def _stream_plain(msgs: list[dict[str, Any]]) -> tuple[str, str, StreamStats]:
            c_parts: list[str] = []
            r_parts: list[str] = []
            stats_out = StreamStats(
                ttft_ms=None, total_ms=0.0, completion_tokens=0, tokens_per_second=0.0
            )
            saw_r = False
            saw_c = False
            async for ch in self.llm.stream_chat(
                messages=msgs,
                decision=prepared.decision,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                if ch.reasoning:
                    if not saw_r and on_status is not None:
                        on_status("DEEP REASONING :: active...")
                        saw_r = True
                    r_parts.append(ch.reasoning)
                    if on_reasoning_delta is not None:
                        on_reasoning_delta(ch.reasoning)
                if ch.content:
                    if not saw_c and on_status is not None:
                        on_status("STREAMING OUTPUT...")
                        saw_c = True
                    c_parts.append(ch.content)
                    if on_content_delta is not None:
                        on_content_delta(ch.content)
                if ch.stats is not None:
                    stats_out = ch.stats
            return "".join(c_parts), "".join(r_parts), stats_out

        if not tools_enabled:
            if on_status is not None:
                on_status("NEURAL CORE :: processing...")
            content, reasoning, stats = await _stream_plain(prepared.messages)
            return _finalize(
                AgentTurnResult(
                    prepared=prepared,
                    content=content,
                    reasoning=reasoning,
                    stats=stats,
                    web_results=list(prepared.web_results),
                )
            )

        registry = ToolRegistry(self)
        all_tools = await registry.openai_tools_with_mcp(
            ttl_seconds=float(agent_cfg.mcp_discovery_ttl_seconds)
        )
        if not is_admin:
            admin_only_tools = {"get_system_metrics", "ingest_web_resources"}
            all_tools = [
                t
                for t in all_tools
                if str((t.get("function") or {}).get("name", "")) not in admin_only_tools
            ]

        if agent_cfg.dynamic_tool_selection:
            user_query = _extract_last_user_text(prepared.messages)
            prev_query = _extract_previous_user_text(prepared.messages)
            try:
                rag_tag_names = [
                    str(t["tag"])
                    for t in list_tags(self.settings.rag_db_path)
                    if t.get("tag")
                ]
            except Exception:
                rag_tag_names = []
            rss_feed_names = [
                str(fd.get("name", ""))
                for fd in self.rss.list_feeds()
                if fd.get("name")
            ]
            selection = await asyncio.to_thread(
                self.tool_router.select_tools,
                user_query,
                all_tools,
                agent_cfg.max_tools_per_turn,
                prev_query,
                rag_tag_names,
                rss_feed_names,
            )
            openai_tools = selection.tools
            if (
                force_mode == "auto"
                and prepared.decision.mode == "fast"
                and len(selection.matched_domains) >= 2
            ):
                prepared.decision = RouteDecision(
                    mode="think",
                    temperature=self.settings.yaml_config.router.think_temperature,
                    enable_thinking=True,
                    reason=f"multi_tool:{'+'.join(selection.matched_domains[:3])}",
                )
        else:
            openai_tools = all_tools

        working_messages = list(prepared.messages)
        tool_events: list[ToolEvent] = []
        web_results = list(prepared.web_results)
        seen_calls: set[str] = set()
        slot_ctx = max(
            2048,
            self.settings.llama_ctx_size // max(1, self.settings.llama_parallel),
        )
        last_stats = StreamStats(
            ttft_ms=None, total_ms=0.0, completion_tokens=0, tokens_per_second=0.0
        )

        for _ in range(max(1, agent_cfg.max_tool_rounds)):
            if on_status is not None:
                on_status("NEURAL CORE :: evaluating tools...")
            c_parts: list[str] = []
            r_parts: list[str] = []
            assembled_tool_calls: list[dict[str, Any]] = []
            saw_r = False
            saw_c = False
            try:
                async for ch in self.llm.stream_chat(
                    messages=working_messages,
                    decision=prepared.decision,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=openai_tools,
                ):
                    if ch.reasoning:
                        if not saw_r and on_status is not None:
                            on_status("DEEP REASONING :: active...")
                            saw_r = True
                        r_parts.append(ch.reasoning)
                        if on_reasoning_delta is not None:
                            on_reasoning_delta(ch.reasoning)
                    if ch.content:
                        if not saw_c and on_status is not None:
                            on_status("STREAMING OUTPUT...")
                            saw_c = True
                        c_parts.append(ch.content)
                        if on_content_delta is not None:
                            on_content_delta(ch.content)
                    if ch.tool_calls:
                        assembled_tool_calls = ch.tool_calls
                    if ch.stats is not None:
                        last_stats = ch.stats
            except LLMServerUnavailableError as exc:
                err_txt = str(exc)
                if "exceeds the available context size" in err_txt:
                    trimmed_messages: list[dict[str, Any]] = []
                    for msg in working_messages:
                        if msg.get("role") == "tool":
                            trimmed_messages.append(
                                {
                                    **msg,
                                    "content": str(msg.get("content") or "")[:2000]
                                    + "\n...[trimmed to fit context]",
                                }
                            )
                        else:
                            trimmed_messages.append(msg)
                    content, reasoning, stats = await _stream_plain(trimmed_messages)
                    return _finalize(
                        AgentTurnResult(
                            prepared=prepared,
                            content=content,
                            reasoning=reasoning,
                            stats=stats,
                            tool_events=tool_events,
                            web_results=web_results,
                        )
                    )
                if "HTTP 400" in err_txt or "HTTP 501" in err_txt:
                    content, reasoning, stats = await _stream_plain(prepared.messages)
                    return _finalize(
                        AgentTurnResult(
                            prepared=prepared,
                            content=content,
                            reasoning=reasoning,
                            stats=stats,
                            web_results=web_results,
                        )
                    )
                raise

            if not assembled_tool_calls:
                return _finalize(
                    AgentTurnResult(
                        prepared=prepared,
                        content="".join(c_parts),
                        reasoning="".join(r_parts),
                        stats=last_stats,
                        tool_events=tool_events,
                        web_results=web_results,
                    )
                )

            working_messages.append(
                {
                    "role": "assistant",
                    "content": "".join(c_parts) or None,
                    "tool_calls": assembled_tool_calls,
                }
            )
            parsed_calls: list[tuple[dict[str, Any], str, dict[str, Any], str, bool]] = []
            for tc in assembled_tool_calls:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name", ""))
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                except json.JSONDecodeError:
                    parsed_args = {}
                call_key = f"{fn_name}:{json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)}"
                is_dup = call_key in seen_calls
                seen_calls.add(call_key)
                parsed_calls.append((tc, fn_name, parsed_args, call_key, is_dup))

            async def _run_one(
                fn_name: str, parsed_args: dict[str, Any], is_dup: bool
            ) -> str:
                if is_dup:
                    return json.dumps(
                        {
                            "ok": False,
                            "duplicate_call": True,
                            "hint": (
                                "Already called with identical arguments in this turn. "
                                "Use the previous result or try a different query/fallback tool."
                            ),
                        }
                    )
                try:
                    return await asyncio.wait_for(
                        registry.execute(fn_name, parsed_args),
                        timeout=float(agent_cfg.tool_timeout_seconds),
                    )
                except TimeoutError:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": f"Tool '{fn_name}' timed out after {agent_cfg.tool_timeout_seconds}s",
                            "hint": "Try web_search or answer with available information.",
                        }
                    )

            non_dup_names = [fn_name for _, fn_name, _, _, is_dup in parsed_calls if not is_dup]
            if on_status is not None and non_dup_names:
                on_status(f"EXEC MODULE :: {', '.join(non_dup_names)}...")

            results_list = await asyncio.gather(
                *[
                    _run_one(fn_name, parsed_args, is_dup)
                    for _, fn_name, parsed_args, _, is_dup in parsed_calls
                ]
            )

            for (tc, fn_name, parsed_args, _, _), result_str in zip(
                parsed_calls, results_list
            ):
                ext_web, ext_rag = _extract_tool_sources(fn_name, result_str)
                seen_urls = {w.url for w in web_results if w.url}
                for w in ext_web:
                    if w.url and w.url not in seen_urls:
                        seen_urls.add(w.url)
                        web_results.append(w)
                seen_rag = {(c.url or c.source_path) for c in prepared.rag_chunks}
                for c in ext_rag:
                    key = c.url or c.source_path
                    if key and key not in seen_rag:
                        seen_rag.add(key)
                        prepared.rag_chunks.append(c)

                evt = ToolEvent(
                    name=fn_name,
                    arguments=parsed_args,
                    result_preview=result_str[:160],
                )
                tool_events.append(evt)
                if on_tool_event is not None:
                    on_tool_event(evt)

                used_est = (
                    sum(len(str(m.get("content") or "")) for m in working_messages) // 3
                    + 1400
                )
                max_tool_chars = max(1500, min(12_000, (slot_ctx - used_est) * 3))
                if len(result_str) > max_tool_chars:
                    result_str = (
                        result_str[:max_tool_chars]
                        + "\n...[truncated to fit context window]"
                    )

                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id", fn_name)),
                        "name": fn_name,
                        "content": result_str,
                    }
                )

        if on_status is not None:
            on_status("SYNTHESIZING OUTPUT...")
        content, reasoning, last_stats = await _stream_plain(working_messages)
        return _finalize(
            AgentTurnResult(
                prepared=prepared,
                content=content,
                reasoning=reasoning,
                stats=last_stats,
                tool_events=tool_events,
                web_results=web_results,
            )
        )
