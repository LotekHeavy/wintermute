"""Shared Wintermute core orchestrator used by CLI, VS Code Proxy, and API/MCP server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wintermute.client import ChatChunk, StreamStats, WintermuteLLMClient
from wintermute.config import Settings, get_settings
from wintermute.mcp_ext_client import ExternalMCPManager
from wintermute.rag.db import get_db_stats
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.indexer import DocumentIndexer, IngestReport
from wintermute.rag.retriever import HybridRetriever, RetrievedChunk, format_rag_context
from wintermute.rag.web_ingest import WebIngestor, WebIngestResult
from wintermute.router import ForceMode, HeuristicRouter, RouteDecision, WebMode, should_use_web
from wintermute.sanitizer import sanitize_messages
from wintermute.tools.web_search import WebSearchResult, search_web


@dataclass(slots=True)
class PreparedTurn:
    """Prepared messages, routing decision, and retrieved context for a turn."""

    messages: list[dict[str, Any]]
    decision: RouteDecision
    rag_chunks: list[RetrievedChunk]
    web_results: list[WebSearchResult]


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


def _format_web_context(results: list[WebSearchResult]) -> str:
    if not results:
        return ""
    lines = ["[Web Search Results]"]
    for idx, res in enumerate(results, start=1):
        lines.append(f"({idx}) {res.title} ({res.url}):\n{res.snippet}")
    return "\n\n".join(lines)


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
        self.indexer = DocumentIndexer(self.settings, self.embedder)
        self.web_ingestor = WebIngestor(self.settings, self.embedder)
        self.mcp_manager = ExternalMCPManager(self.settings.yaml_config.mcp_servers)

    async def prepare_turn(
        self,
        messages: list[dict[str, Any]],
        force_mode: ForceMode = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: WebMode | None = None,
        rag_top_k: int | None = None,
    ) -> PreparedTurn:
        """Sanitize history, route fast/think, and optionally inject RAG/Web context."""
        sanitized = sanitize_messages(messages)
        user_query = _extract_last_user_text(sanitized)
        decision = self.router.route(
            prompt=user_query, messages=sanitized, force_mode=force_mode
        )

        rag_chunks: list[RetrievedChunk] = []
        web_results: list[WebSearchResult] = []
        context_blocks: list[str] = []

        if use_rag and user_query:
            rag_chunks = await asyncio.to_thread(
                self.retriever.search, user_query, rag_top_k
            )
            rag_block = format_rag_context(rag_chunks)
            if rag_block:
                context_blocks.append(rag_block)

        resolved_web_mode: WebMode = web_mode if web_mode is not None else ("on" if use_web else "off")
        do_web = resolved_web_mode == "on" or (
            resolved_web_mode == "auto" and should_use_web(user_query)
        )
        if do_web and user_query:
            web_results = await search_web(
                user_query, config=self.settings.yaml_config.web
            )
            web_block = _format_web_context(web_results)
            if web_block:
                context_blocks.append(web_block)

        sys_parts: list[str] = []
        base_prompt = self.settings.effective_system_prompt
        if base_prompt:
            sys_parts.append(base_prompt)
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
    ) -> tuple[PreparedTurn, AsyncIterator[ChatChunk]]:
        """Prepare turn and return (PreparedTurn, async chunk stream)."""
        prepared = await self.prepare_turn(
            messages=messages,
            force_mode=force_mode,
            use_rag=use_rag,
            use_web=use_web,
            web_mode=web_mode,
            rag_top_k=rag_top_k,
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
    ) -> tuple[PreparedTurn, str, str, StreamStats]:
        """Run a complete non-streaming chat turn."""
        prepared = await self.prepare_turn(
            messages=messages,
            force_mode=force_mode,
            use_rag=use_rag,
            use_web=use_web,
            web_mode=web_mode,
            rag_top_k=rag_top_k,
        )
        content, reasoning, stats = await self.llm.chat(
            messages=prepared.messages,
            decision=prepared.decision,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return prepared, content, reasoning, stats

    def query_rag(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Query the local Hybrid RAG database."""
        return self.retriever.search(query=query, top_k=top_k)

    def ingest_docs(
        self, use_gpu: bool = False, docs_dir: Path | None = None
    ) -> IngestReport:
        """Index documents from D:\\Wintermute\\docs."""
        return self.indexer.ingest(use_gpu=use_gpu, docs_dir=docs_dir)

    async def store_web(
        self, url: str, title: str | None = None, content: str | None = None
    ) -> WebIngestResult:
        """Fetch/store a web page into local RAG."""
        return await self.web_ingestor.store_url(url=url, title=title, content=content)

    async def health_status(self) -> dict[str, Any]:
        """Return aggregated health status for llama-server, RAG DB, and external MCP."""
        llm_health, mcp_health = await asyncio.gather(
            self.llm.health(),
            self.mcp_manager.check_health(),
        )
        rag_stats = get_db_stats(self.settings.rag_db_path)
        return {
            "llm": llm_health,
            "rag": rag_stats,
            "mcp": mcp_health,
        }
